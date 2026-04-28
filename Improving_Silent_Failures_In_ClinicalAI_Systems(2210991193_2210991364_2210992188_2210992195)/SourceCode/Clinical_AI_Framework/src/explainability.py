"""
explainability.py
-----------------
Post-hoc explainability for clinical AI predictions.

Implements two complementary techniques:

1. SHAP (SHapley Additive exPlanations) — globally consistent feature attribution
   based on cooperative game theory Shapley values.
   φ_i = Σ [|S|!(|F|-|S|-1)!/|F|!] * [v(S∪{i}) - v(S)]

2. LIME (Local Interpretable Model-Agnostic Explanations) — locally linear
   approximation to decision boundary near a specific input.

Clinical functions served (§VI-B of paper):
  (a) Trust calibration    — clinician weighs prediction by plausibility of reasoning
  (b) Spurious correlation detection — flags non-clinical features
  (c) Longitudinal audit   — patterns across time reveal retraining need
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


class SHAPExplainer:
    """
    SHAP feature attribution for a fitted sklearn classifier.

    Uses TreeExplainer (for tree-based models) or KernelExplainer as fallback.
    """

    def __init__(self, model, feature_names: list, background_samples: int = 100):
        self.model = model
        self.feature_names = feature_names
        self.background_samples = background_samples
        self._explainer = None

    def fit(self, X_train: np.ndarray) -> 'SHAPExplainer':
        """Build the SHAP explainer on training data background."""
        import shap
        try:
            self._explainer = shap.TreeExplainer(self.model)
            print("[SHAP] Using TreeExplainer (fast, exact)")
        except Exception:
            background = shap.sample(X_train, min(self.background_samples, len(X_train)))
            self._explainer = shap.KernelExplainer(
                lambda x: self.model.predict_proba(x)[:, 1], background
            )
            print("[SHAP] Using KernelExplainer (model-agnostic)")
        return self

    def explain_global(self, X: np.ndarray, max_samples: int = 500) -> dict:
        """
        Compute global SHAP importance (mean |SHAP value| per feature).
        Returns sorted feature importances.
        """
        import shap
        if self._explainer is None:
            raise RuntimeError("Must call fit() first.")
        X_sub = X[:max_samples]
        shap_values = self._explainer.shap_values(X_sub)
        # For binary classification, some explainers return list
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_abs = np.abs(shap_values).mean(axis=0)
        importance = dict(sorted(zip(self.feature_names, mean_abs),
                                 key=lambda x: x[1], reverse=True))
        return {
            'shap_values': shap_values,
            'mean_abs_shap': mean_abs,
            'feature_importance': importance,
        }

    def explain_instance(self, x: np.ndarray) -> dict:
        """Explain a single prediction with feature contributions."""
        import shap
        if self._explainer is None:
            raise RuntimeError("Must call fit() first.")
        x_2d = x.reshape(1, -1)
        sv = self._explainer.shap_values(x_2d)
        if isinstance(sv, list):
            sv = sv[1]
        sv = sv.flatten()
        contributions = dict(zip(self.feature_names, sv))
        # Sort by absolute contribution
        ranked = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
        return {
            'shap_contributions': contributions,
            'ranked_features': ranked,
            'top_positive': [(k, v) for k, v in ranked if v > 0][:3],
            'top_negative': [(k, v) for k, v in ranked if v < 0][:3],
        }

    def detect_spurious_correlations(self, X: np.ndarray,
                                      clinical_features: list) -> dict:
        """
        Check whether non-clinical features dominate top SHAP contributors.
        This validates Case Study 1 in the paper (scanner artefacts outranking pathology).
        """
        result = self.explain_global(X)
        importance = result['feature_importance']
        top_5 = list(importance.keys())[:5]
        non_clinical_in_top = [f for f in top_5 if f not in clinical_features]
        return {
            'top_5_features': top_5,
            'non_clinical_in_top5': non_clinical_in_top,
            'spurious_risk': 'HIGH' if len(non_clinical_in_top) >= 2 else
                             'MEDIUM' if len(non_clinical_in_top) == 1 else 'LOW',
            'feature_importance': importance,
        }


class LIMEExplainer:
    """
    LIME local explanation for individual predictions.
    Fits a locally linear model around a specific input instance.
    """

    def __init__(self, model, feature_names: list, mode: str = 'classification'):
        self.model = model
        self.feature_names = feature_names
        self.mode = mode
        self._explainer = None

    def fit(self, X_train: np.ndarray) -> 'LIMEExplainer':
        """Initialize the LIME explainer with training distribution statistics."""
        from lime.lime_tabular import LimeTabularExplainer
        self._explainer = LimeTabularExplainer(
            training_data=X_train,
            feature_names=self.feature_names,
            mode=self.mode,
            discretize_continuous=True,
            random_state=42,
        )
        print("[LIME] Explainer initialized")
        return self

    def explain_instance(self, x: np.ndarray, num_features: int = 8) -> dict:
        """
        Generate LIME explanation for one instance.
        Returns ranked feature contributions with direction.
        """
        if self._explainer is None:
            raise RuntimeError("Must call fit() first.")
        exp = self._explainer.explain_instance(
            data_row=x,
            predict_fn=self.model.predict_proba,
            num_features=num_features,
            top_labels=1,
        )
        label = 1  # mortality class
        feature_weights = dict(exp.as_list(label=label))
        ranked = sorted(feature_weights.items(), key=lambda x: abs(x[1]), reverse=True)
        return {
            'lime_weights': feature_weights,
            'ranked_features': ranked,
            'intercept': exp.intercept[label],
            'score': exp.score,
            'local_pred': exp.local_pred[label],
        }

    def batch_explain(self, X: np.ndarray, n_instances: int = 10) -> list:
        """Explain multiple instances for audit purposes."""
        results = []
        for i in range(min(n_instances, len(X))):
            try:
                r = self.explain_instance(X[i])
                results.append({'instance': i, **r})
            except Exception as e:
                results.append({'instance': i, 'error': str(e)})
        return results
