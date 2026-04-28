"""
confidence.py
-------------
Implements two calibrated confidence estimation methods:

1. Temperature Scaling  — post-hoc calibration using a scalar T on logits
2. MC Dropout           — epistemic uncertainty via K stochastic forward passes
                          (simulated on sklearn models via bootstrap sampling)

Both methods address the core problem: standard classifiers are overconfident,
producing high-posterior probabilities even for uncertain / OOD inputs.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import binom
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────
# Expected Calibration Error (ECE) & MCE
# ─────────────────────────────────────────────

def compute_ece(y_true: np.ndarray, y_prob: np.ndarray,
                n_bins: int = 15) -> float:
    """
    Expected Calibration Error — 15-bin equal-width (as per paper §VII).
    ECE = Σ (|B_m| / n) * |acc(B_m) - conf(B_m)|
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        acc  = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def compute_mce(y_true: np.ndarray, y_prob: np.ndarray,
                n_bins: int = 15) -> float:
    """Maximum Calibration Error — worst-case bin."""
    bins = np.linspace(0, 1, n_bins + 1)
    mce = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        acc  = y_true[mask].mean()
        conf = y_prob[mask].mean()
        mce  = max(mce, abs(acc - conf))
    return float(mce)


def compute_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier Score = mean squared probability error."""
    return float(np.mean((y_prob - y_true) ** 2))


# ─────────────────────────────────────────────
# Temperature Scaling
# ─────────────────────────────────────────────

class TemperatureScaler:
    """
    Post-hoc calibration via temperature scaling.

    Applies a scalar T to logits before softmax:
        p_calibrated = sigmoid(logit / T)

    T is optimised on a held-out calibration set to minimise NLL.
    T > 1 → softens predictions (reduces overconfidence).
    T < 1 → sharpens predictions.
    """

    def __init__(self):
        self.T: float = 1.0
        self._fitted: bool = False

    def _logits_from_probs(self, probs: np.ndarray) -> np.ndarray:
        """Convert predicted probabilities back to logits."""
        probs = np.clip(probs, 1e-7, 1 - 1e-7)
        return np.log(probs / (1 - probs))

    def _nll(self, T_val: float, logits: np.ndarray, y_true: np.ndarray) -> float:
        """Negative log-likelihood for optimisation."""
        T = max(T_val[0], 0.05)
        calibrated = 1 / (1 + np.exp(-logits / T))
        calibrated = np.clip(calibrated, 1e-7, 1 - 1e-7)
        return -np.mean(y_true * np.log(calibrated) +
                        (1 - y_true) * np.log(1 - calibrated))

    def fit(self, y_val: np.ndarray, probs_val: np.ndarray) -> 'TemperatureScaler':
        """
        Fit temperature T using L-BFGS on validation set.
        """
        logits = self._logits_from_probs(probs_val)
        result = minimize(
            self._nll,
            x0=[1.0],
            args=(logits, y_val),
            method='L-BFGS-B',
            bounds=[(0.05, 10.0)],
        )
        self.T = float(result.x[0])
        self._fitted = True
        print(f"[TemperatureScaler] Fitted T = {self.T:.4f}")
        return self

    def calibrate(self, probs: np.ndarray) -> np.ndarray:
        """Apply temperature scaling to raw probabilities."""
        if not self._fitted:
            raise RuntimeError("Must call fit() before calibrate().")
        logits = self._logits_from_probs(probs)
        return 1 / (1 + np.exp(-logits / self.T))

    def evaluate(self, y_true: np.ndarray, probs_raw: np.ndarray) -> dict:
        """Return calibration metrics before and after scaling."""
        probs_cal = self.calibrate(probs_raw)
        return {
            'ECE_before': compute_ece(y_true, probs_raw),
            'ECE_after':  compute_ece(y_true, probs_cal),
            'MCE_before': compute_mce(y_true, probs_raw),
            'MCE_after':  compute_mce(y_true, probs_cal),
            'Brier_before': compute_brier(y_true, probs_raw),
            'Brier_after':  compute_brier(y_true, probs_cal),
            'Temperature': self.T,
            'probs_calibrated': probs_cal,
        }


# ─────────────────────────────────────────────
# MC Dropout (simulated via bootstrap)
# ─────────────────────────────────────────────

@dataclass
class MCDropoutEstimator:
    """
    Monte Carlo Dropout for epistemic uncertainty estimation.

    In neural networks, this keeps dropout active at inference time
    and runs K forward passes. Here we simulate the same concept for
    sklearn models using bootstrap resampling — each 'pass' trains on
    a bootstrapped subset, yielding variance across predictions.

    Attributes:
        K (int): Number of MC passes (paper recommends K=30).
        conf_threshold (float): τ_conf below which prediction is flagged.
        model_class: sklearn-compatible classifier class.
        model_kwargs: keyword args for the model.
    """
    K: int = 30
    conf_threshold: float = 0.65
    model_class: object = None
    model_kwargs: dict = field(default_factory=dict)

    _models: list = field(default_factory=list, init=False, repr=False)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'MCDropoutEstimator':
        """Train K bootstrap models."""
        from sklearn.ensemble import GradientBoostingClassifier
        rng = np.random.RandomState(0)
        cls = self.model_class if self.model_class else GradientBoostingClassifier
        self._models = []
        n = len(X_train)
        print(f"[MCDropout] Training {self.K} bootstrap models...")
        for k in range(self.K):
            idx = rng.choice(n, n, replace=True)
            m = cls(**self.model_kwargs)
            m.fit(X_train[idx], y_train[idx])
            self._models.append(m)
        print(f"[MCDropout] Done.")
        return self

    def predict_with_uncertainty(self, X: np.ndarray) -> dict:
        """
        Run K forward passes, return:
          - mean_prob:   average predicted probability (mortality risk)
          - std_prob:    standard deviation across passes (epistemic uncertainty)
          - flagged:     bool array — True if uncertain or low-confidence
        """
        if not self._models:
            raise RuntimeError("Must call fit() first.")
        preds = np.array([m.predict_proba(X)[:, 1] for m in self._models])
        mean_prob = preds.mean(axis=0)
        std_prob  = preds.std(axis=0)

        # Flag if: mean confidence below threshold OR high variance
        # For risk prediction: uncertainty peaks near the decision boundary (p≈0.5)
        # Flag predictions that are: (a) near boundary [0.3–0.7], OR (b) high MC variance
        near_boundary = (mean_prob >= 0.30) & (mean_prob <= 0.70)
        high_var      = std_prob > np.percentile(std_prob, 75)  # top 25% uncertainty
        flagged       = near_boundary | high_var

        return {
            'mean_prob':  mean_prob,
            'std_prob':   std_prob,
            'flagged':    flagged,
            'n_flagged':  flagged.sum(),
            'flag_rate':  flagged.mean(),
        }

    def evaluate_flagging(self, X: np.ndarray, y_true: np.ndarray) -> dict:
        """
        Evaluate whether flagging isolates lower-accuracy predictions.
        Expected: flagged predictions have lower accuracy (20-30 pp below unflagged).
        """
        from sklearn.metrics import accuracy_score
        result = self.predict_with_uncertainty(X)
        flagged = result['flagged']

        if flagged.sum() == 0 or (~flagged).sum() == 0:
            return {**result, 'acc_flagged': np.nan, 'acc_unflagged': np.nan, 'acc_gap': np.nan}

        y_pred = (result['mean_prob'] > 0.5).astype(int)
        acc_flagged   = accuracy_score(y_true[flagged],  y_pred[flagged])
        acc_unflagged = accuracy_score(y_true[~flagged], y_pred[~flagged])

        return {
            **result,
            'acc_flagged':   acc_flagged,
            'acc_unflagged': acc_unflagged,
            'acc_gap':       acc_unflagged - acc_flagged,
        }
