"""
pipeline.py
-----------
End-to-end Reliability Assurance Pipeline.

Orchestrates all 4 framework components as described in §VI of the paper:

  1. Train base classifier
  2. Fit confidence estimators (temperature scaler + MC dropout)
  3. Build explainability tools (SHAP + LIME)
  4. Set up distribution monitors (KS + PSI + subgroup)
  5. Run predictions with full reliability assessment
  6. Route flagged predictions to HITL oversight

Architecture (§VI - Framework Integration Summary):
  "The four components function as a single unit. Confidence estimation
   forms the major triage signal. Explainability handles flagged analysis.
   Continuous monitoring captures emerging reliability issues. Human oversight
   ensures no flagged prediction reaches clinical use without expert assessment."
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

from .confidence      import TemperatureScaler, MCDropoutEstimator, compute_ece, compute_mce
from .explainability  import SHAPExplainer, LIMEExplainer
from .monitoring      import DistributionMonitor
from .hitl            import HumanInTheLoopOversight


class ReliabilityPipeline:
    """
    Model-neutral reliability assurance pipeline.
    Wraps any sklearn-compatible classifier.
    """

    def __init__(self, conf_threshold: float = 0.35, mc_k: int = 30):
        """
        Args:
            conf_threshold: τ_conf — flag predictions below this confidence
            mc_k:           number of MC Dropout passes
        """
        self.conf_threshold = conf_threshold
        self.mc_k = mc_k

        # Components
        self.base_model        = None
        self.temp_scaler       = TemperatureScaler()
        self.mc_dropout        = None
        self.shap_explainer    = None
        self.lime_explainer    = None
        self.monitor           = None
        self.hitl              = HumanInTheLoopOversight()

        self.feature_names: list = []
        self._fitted = False

    # ── Training ──────────────────────────────────────────────────────────

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: np.ndarray,   y_val: np.ndarray,
             feature_names: list) -> 'ReliabilityPipeline':
        """
        Train and calibrate all components.

        Steps:
          1. Train base GBT classifier
          2. Fit temperature scaler on calibration set
          3. Fit MC Dropout ensemble
          4. Build SHAP explainer
          5. Build LIME explainer
          6. Fit distribution monitors
        """
        self.feature_names = feature_names
        print("\n" + "="*60)
        print("  RELIABILITY ASSURANCE FRAMEWORK — FIT")
        print("="*60)

        # 1. Base classifier
        print("\n[1/6] Training base GradientBoosting classifier...")
        self.base_model = GradientBoostingClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42
        )
        self.base_model.fit(X_train, y_train)
        val_probs = self.base_model.predict_proba(X_val)[:, 1]
        val_auroc = roc_auc_score(y_val, val_probs)
        print(f"    Base model val AUROC: {val_auroc:.4f}")

        # 2. Temperature scaling
        print("\n[2/6] Fitting Temperature Scaler...")
        self.temp_scaler.fit(y_val, val_probs)

        # 3. MC Dropout ensemble
        print("\n[3/6] Fitting MC Dropout ensemble...")
        self.mc_dropout = MCDropoutEstimator(
            K=self.mc_k,
            conf_threshold=self.conf_threshold,
            model_class=GradientBoostingClassifier,
            model_kwargs={'n_estimators': 50, 'max_depth': 3,
                          'learning_rate': 0.05, 'random_state': 0},
        )
        self.mc_dropout.fit(X_train, y_train)

        # 4. SHAP
        print("\n[4/6] Building SHAP explainer...")
        self.shap_explainer = SHAPExplainer(self.base_model, feature_names)
        self.shap_explainer.fit(X_train)

        # 5. LIME
        print("\n[5/6] Building LIME explainer...")
        self.lime_explainer = LIMEExplainer(self.base_model, feature_names)
        self.lime_explainer.fit(X_train)

        # 6. Monitors
        print("\n[6/6] Fitting distribution monitors...")
        train_probs = self.base_model.predict_proba(X_train)[:, 1]
        self.monitor = DistributionMonitor(feature_names)
        self.monitor.fit(X_train, train_probs)

        self._fitted = True
        print("\n[Pipeline] All components fitted successfully.\n")
        return self

    # ── Prediction ────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray, df_meta: pd.DataFrame = None,
                 y_true: np.ndarray = None) -> dict:
        """
        Run full reliability-assessed prediction.

        Returns:
            dict with predictions, calibrated confidences, uncertainty flags,
            monitoring alerts, and HITL queue summary.
        """
        if not self._fitted:
            raise RuntimeError("Must call fit() first.")

        # Raw + calibrated probabilities
        raw_probs = self.base_model.predict_proba(X)[:, 1]
        cal_probs = self.temp_scaler.calibrate(raw_probs)

        # MC Dropout uncertainty
        mc_result = self.mc_dropout.predict_with_uncertainty(X)
        flagged   = mc_result['flagged']

        y_pred = (cal_probs > 0.5).astype(int)

        # SHAP global explanations
        shap_result = self.shap_explainer.explain_global(X)

        # Monitoring
        monitoring_result = None
        if df_meta is not None and y_true is not None:
            monitoring_result = self.monitor.check_all(
                X, cal_probs, y_true, df_meta
            )

        # HITL submission
        self.hitl.submit_batch(
            X, y_pred, cal_probs, mc_result['std_prob'],
            flagged, self.feature_names, shap_result['shap_values']
        )

        return {
            'y_pred':          y_pred,
            'raw_probs':       raw_probs,
            'cal_probs':       cal_probs,
            'mc_mean':         mc_result['mean_prob'],
            'mc_std':          mc_result['std_prob'],
            'flagged':         flagged,
            'flag_rate':       flagged.mean(),
            'shap':            shap_result,
            'monitoring':      monitoring_result,
            'hitl_queue':      self.hitl.get_queue_summary(),
        }

    # ── Evaluation ────────────────────────────────────────────────────────

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                  df_meta: pd.DataFrame = None) -> dict:
        """
        Full evaluation of the framework on test data.
        Returns all metrics described in Table 1 of the paper.
        """
        result = self.predict(X_test, df_meta, y_test)

        # Calibration metrics
        ece_before = compute_ece(y_test, result['raw_probs'])
        ece_after  = compute_ece(y_test, result['cal_probs'])
        mce_before = compute_mce(y_test, result['raw_probs'])
        mce_after  = compute_mce(y_test, result['cal_probs'])

        # Flagging evaluation
        flag_eval = self.mc_dropout.evaluate_flagging(X_test, y_test)

        # AUROC
        auroc_raw = roc_auc_score(y_test, result['raw_probs'])
        auroc_cal = roc_auc_score(y_test, result['cal_probs'])

        # Subgroup analysis
        subgroup_df = None
        if df_meta is not None:
            subgroup_df = self.monitor.subgroup.evaluate(
                y_test, result['cal_probs'], df_meta
            )

        metrics = {
            'AUROC':             round(auroc_cal, 4),
            'ECE_before':        round(ece_before, 4),
            'ECE_after':         round(ece_after, 4),
            'ECE_reduction_%':   round((1 - ece_after / ece_before) * 100, 1),
            'MCE_before':        round(mce_before, 4),
            'MCE_after':         round(mce_after, 4),
            'Temperature_T':     round(self.temp_scaler.T, 4),
            'Flag_rate':         round(result['flag_rate'], 4),
            'Acc_flagged':       round(flag_eval.get('acc_flagged', np.nan), 4),
            'Acc_unflagged':     round(flag_eval.get('acc_unflagged', np.nan), 4),
            'Acc_gap_pp':        round(flag_eval.get('acc_gap', np.nan) * 100, 1),
            'subgroup_df':       subgroup_df,
        }

        print("\n" + "="*60)
        print("  EVALUATION RESULTS")
        print("="*60)
        for k, v in metrics.items():
            if k == 'subgroup_df':
                continue
            print(f"  {k:25s}: {v}")

        if subgroup_df is not None:
            print("\n  SUBGROUP PERFORMANCE:")
            print(subgroup_df.to_string(index=False))

        return metrics
