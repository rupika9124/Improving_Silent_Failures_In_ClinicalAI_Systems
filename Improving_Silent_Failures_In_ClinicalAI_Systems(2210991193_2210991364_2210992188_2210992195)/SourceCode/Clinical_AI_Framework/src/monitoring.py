"""
monitoring.py
-------------
Continuous performance monitoring for deployed clinical AI systems.

Implements three complementary drift detection methods (§VI-C of paper):

1. Kolmogorov-Smirnov (KS) Feature Monitoring
   — detects shifts in individual feature distributions
   — alert when D_j > context-calibrated threshold

2. Population Stability Index (PSI) on predictions
   — PSI = Σ (A_i - E_i) * ln(A_i / E_i)
   — PSI < 0.1: stable; 0.1–0.2: minor shift; > 0.2: significant shift

3. Subgroup-Stratified Performance Tracking
   — AUROC, accuracy, calibration per demographic subgroup
   — detects disparities hidden in aggregate metrics
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency
from sklearn.metrics import roc_auc_score, accuracy_score
from dataclasses import dataclass
from typing import Optional


# ─────────────────────────────────────────────
# KS Feature Drift Monitor
# ─────────────────────────────────────────────

class KSFeatureMonitor:
    """
    Per-feature KS test to detect distribution drift.
    Baseline = training feature distributions.
    Alert threshold calibrated with Bonferroni correction for multiple comparisons.
    """

    def __init__(self, feature_names: list, alpha: float = 0.001):
        """
        Args:
            feature_names: list of feature names
            alpha:         significance level (paper uses α=0.001 with Bonferroni correction)
        """
        self.feature_names = feature_names
        self.alpha = alpha
        self._reference_data: Optional[np.ndarray] = None
        self._history: list = []

    def fit(self, X_train: np.ndarray) -> 'KSFeatureMonitor':
        """Store reference (training) distribution."""
        self._reference_data = X_train.copy()
        print(f"[KSMonitor] Reference distribution stored ({X_train.shape[0]} samples)")
        return self

    def check(self, X_deploy: np.ndarray, timestep: int = 0) -> dict:
        """
        Run KS test on each feature between reference and deployment data.
        Returns per-feature KS statistics and alert flags.
        """
        if self._reference_data is None:
            raise RuntimeError("Must call fit() first.")

        results = {}
        alerts = []
        # Bonferroni-corrected threshold
        n_features = len(self.feature_names)
        adjusted_alpha = self.alpha / n_features

        for j, fname in enumerate(self.feature_names):
            stat, p_val = ks_2samp(self._reference_data[:, j], X_deploy[:, j])
            alerted = p_val < adjusted_alpha
            results[fname] = {'ks_stat': stat, 'p_value': p_val, 'alert': alerted}
            if alerted:
                alerts.append(fname)

        record = {
            'timestep': timestep,
            'n_alerts': len(alerts),
            'alerted_features': alerts,
            'per_feature': results,
            'overall_alert': len(alerts) > 0,
        }
        self._history.append(record)
        return record

    def simulate_shift_detection(self, X_base: np.ndarray, 
                                  shift_fractions: list,
                                  shift_fn) -> pd.DataFrame:
        """
        Simulate gradual distribution shift and record time-to-first-alert.
        Compares KS monitor vs naive accuracy-threshold monitoring.

        Args:
            X_base:          baseline test data
            shift_fractions: list of fractions [0.0, 0.05, 0.10, ...]
            shift_fn:        function(X, fraction) → shifted X
        """
        records = []
        for frac in shift_fractions:
            X_shifted = shift_fn(X_base, frac)
            check = self.check(X_shifted, timestep=frac)
            records.append({
                'shift_fraction': frac,
                'n_alerted_features': check['n_alerts'],
                'ks_alert_triggered': check['overall_alert'],
            })
        return pd.DataFrame(records)


# ─────────────────────────────────────────────
# PSI Prediction Monitor
# ─────────────────────────────────────────────

class PSIMonitor:
    """
    Population Stability Index monitoring on model output distributions.

    PSI > 0.2 → significant shift requiring investigation.
    0.1 < PSI ≤ 0.2 → minor shift, monitoring advised.
    PSI ≤ 0.1 → stable.
    """

    PSI_STABLE    = 0.10
    PSI_MINOR     = 0.20

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
        self._reference_dist: Optional[np.ndarray] = None
        self._bin_edges: Optional[np.ndarray] = None

    def fit(self, probs_reference: np.ndarray) -> 'PSIMonitor':
        """Store reference (training/validation) prediction distribution."""
        self._bin_edges = np.linspace(0, 1, self.n_bins + 1)
        counts, _ = np.histogram(probs_reference, bins=self._bin_edges)
        self._reference_dist = counts / counts.sum()
        # Avoid zero bins (Laplace smoothing)
        self._reference_dist = np.maximum(self._reference_dist, 1e-4)
        self._reference_dist /= self._reference_dist.sum()
        print("[PSIMonitor] Reference prediction distribution stored")
        return self

    def compute_psi(self, probs_deploy: np.ndarray) -> dict:
        """Compute PSI between reference and deployment prediction distributions."""
        if self._reference_dist is None:
            raise RuntimeError("Must call fit() first.")
        counts, _ = np.histogram(probs_deploy, bins=self._bin_edges)
        actual_dist = counts / counts.sum()
        actual_dist = np.maximum(actual_dist, 1e-4)
        actual_dist /= actual_dist.sum()

        psi = np.sum((actual_dist - self._reference_dist) *
                     np.log(actual_dist / self._reference_dist))

        if psi <= self.PSI_STABLE:
            status = 'STABLE'
        elif psi <= self.PSI_MINOR:
            status = 'MINOR_SHIFT'
        else:
            status = 'SIGNIFICANT_SHIFT'

        return {
            'psi': float(psi),
            'status': status,
            'alert': psi > self.PSI_MINOR,
            'reference_dist': self._reference_dist,
            'actual_dist': actual_dist,
        }


# ─────────────────────────────────────────────
# Subgroup Performance Tracker
# ─────────────────────────────────────────────

class SubgroupPerformanceTracker:
    """
    Tracks model performance stratified by demographic subgroups.
    Detects disparities hidden in aggregate metrics.

    Subgroups tracked (as per paper §VI-C):
    - Age group: <50, 50-70, >70
    - Sex: Female (0), Male (1)
    - Ethnicity: 0=White, 1=Black, 2=Hispanic, 3=Asian, 4=Other
    """

    ETHNICITY_MAP = {0: 'White', 1: 'Black', 2: 'Hispanic', 3: 'Asian', 4: 'Other'}

    def evaluate(self, y_true: np.ndarray, y_prob: np.ndarray,
                  df_meta: pd.DataFrame) -> pd.DataFrame:
        """
        Compute AUROC, accuracy, and positive rate for each subgroup.

        Args:
            y_true:   true labels
            y_prob:   predicted probabilities
            df_meta:  DataFrame with 'age_group', 'sex', 'ethnicity' columns

        Returns:
            DataFrame with per-subgroup metrics
        """
        y_pred = (y_prob > 0.5).astype(int)
        records = []

        def _metrics(mask, group_name, group_val):
            if mask.sum() < 10:
                return
            yt = y_true[mask]
            yp = y_prob[mask]
            yc = y_pred[mask]
            try:
                auroc = roc_auc_score(yt, yp)
            except Exception:
                auroc = np.nan
            records.append({
                'Subgroup': group_name,
                'Value': group_val,
                'N': int(mask.sum()),
                'Prevalence (%)': round(yt.mean() * 100, 1),
                'AUROC': round(auroc, 3),
                'Accuracy': round(accuracy_score(yt, yc), 3),
                'Mean Pred Prob': round(yp.mean(), 3),
            })

        # Age groups
        for ag in ['<50', '50-70', '>70']:
            mask = np.array(df_meta['age_group'] == ag)
            _metrics(mask, 'Age Group', ag)

        # Sex
        for s_val, s_name in [(0, 'Female'), (1, 'Male')]:
            mask = np.array(df_meta['sex'] == s_val)
            _metrics(mask, 'Sex', s_name)

        # Ethnicity
        for e_val, e_name in self.ETHNICITY_MAP.items():
            mask = np.array(df_meta['ethnicity'] == e_val)
            _metrics(mask, 'Ethnicity', e_name)

        return pd.DataFrame(records)


# ─────────────────────────────────────────────
# Combined Monitor
# ─────────────────────────────────────────────

class DistributionMonitor:
    """
    Unified monitoring system combining KS, PSI, and subgroup tracking.
    """

    def __init__(self, feature_names: list):
        self.ks  = KSFeatureMonitor(feature_names)
        self.psi = PSIMonitor()
        self.subgroup = SubgroupPerformanceTracker()
        self.feature_names = feature_names

    def fit(self, X_train: np.ndarray, probs_train: np.ndarray) -> 'DistributionMonitor':
        self.ks.fit(X_train)
        self.psi.fit(probs_train)
        return self

    def check_all(self, X_deploy: np.ndarray, probs_deploy: np.ndarray,
                   y_true: np.ndarray, df_meta: pd.DataFrame) -> dict:
        """Run all monitoring checks and return unified alert report."""
        ks_result  = self.ks.check(X_deploy)
        psi_result = self.psi.compute_psi(probs_deploy)
        subgroup_df = self.subgroup.evaluate(y_true, probs_deploy, df_meta)

        overall_alert = ks_result['overall_alert'] or psi_result['alert']

        return {
            'ks':       ks_result,
            'psi':      psi_result,
            'subgroup': subgroup_df,
            'overall_alert': overall_alert,
            'alert_level': 'HIGH'   if overall_alert else 'NOMINAL',
        }
