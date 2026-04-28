"""
hitl.py
-------
Human-in-the-Loop (HITL) Oversight Module.

The clinician is the ultimate decision-maker. This module:
  1. Manages a flagging queue — predictions requiring clinician review
  2. Logs clinician overrides — for model improvement feedback
  3. Generates a structured clinical decision report for each flagged prediction
  4. Computes aggregate override statistics for model improvement signals

Design philosophy (§VI-D of paper):
  "AI outputs act as tools to facilitate decisions — not to make them.
   High-stakes clinical decisions remain within the purview of professionals."
"""

import numpy as np
import pandas as pd
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List
import json


@dataclass
class ClinicalDecisionRecord:
    """Represents one AI prediction with associated human oversight info."""
    patient_id:       str
    timestamp:        str
    prediction:       int             # AI binary prediction
    confidence:       float           # Calibrated confidence
    uncertainty:      float           # MC Dropout std dev
    flagged:          bool            # Whether flagged for review
    flag_reason:      str             # Why it was flagged
    top_features:     list            # SHAP/LIME top contributors
    clinician_id:     Optional[str]   # Who reviewed
    clinician_decision: Optional[int] # 0 or 1 (override or confirm)
    outcome:          Optional[int]   # True label (known after follow-up)
    notes:            str = ''


class HumanInTheLoopOversight:
    """
    Manages the full human-AI collaboration loop for clinical predictions.
    """

    OVERRIDE_THRESHOLD = 0.10   # flag model improvement if override rate > 10%

    def __init__(self):
        self._queue: List[ClinicalDecisionRecord] = []   # pending review
        self._reviewed: List[ClinicalDecisionRecord] = []
        self._log: list = []

    # ── Prediction submission ──────────────────────────────────────────────

    def submit_prediction(self,
                           patient_id:   str,
                           prediction:   int,
                           confidence:   float,
                           uncertainty:  float,
                           flagged:      bool,
                           flag_reason:  str = '',
                           top_features: list = None) -> ClinicalDecisionRecord:
        """
        Submit an AI prediction. If flagged, add to review queue.
        All high-stakes predictions should be submitted.
        """
        record = ClinicalDecisionRecord(
            patient_id=patient_id,
            timestamp=datetime.now().isoformat(),
            prediction=prediction,
            confidence=round(confidence, 4),
            uncertainty=round(uncertainty, 4),
            flagged=flagged,
            flag_reason=flag_reason,
            top_features=top_features or [],
            clinician_id=None,
            clinician_decision=None,
            outcome=None,
        )
        if flagged:
            self._queue.append(record)
        self._log.append(record)
        return record

    def submit_batch(self, X: np.ndarray, y_pred: np.ndarray,
                      confidences: np.ndarray, uncertainties: np.ndarray,
                      flagged_arr: np.ndarray,
                      feature_names: list = None,
                      shap_values: np.ndarray = None) -> list:
        """Submit a batch of predictions from the pipeline."""
        records = []
        for i in range(len(X)):
            top_feats = []
            if shap_values is not None and feature_names:
                sv = shap_values[i]
                ranked = sorted(zip(feature_names, sv), key=lambda x: abs(x[1]), reverse=True)
                top_feats = [(k, round(float(v), 4)) for k, v in ranked[:5]]

            reason = ''
            if flagged_arr[i]:
                if confidences[i] < 0.65:
                    reason = f'Low confidence ({confidences[i]:.2f})'
                else:
                    reason = f'High uncertainty (σ={uncertainties[i]:.3f})'

            rec = self.submit_prediction(
                patient_id=f'PAT_{i:04d}',
                prediction=int(y_pred[i]),
                confidence=float(confidences[i]),
                uncertainty=float(uncertainties[i]),
                flagged=bool(flagged_arr[i]),
                flag_reason=reason,
                top_features=top_feats,
            )
            records.append(rec)
        return records

    # ── Clinician review ───────────────────────────────────────────────────

    def clinician_review(self, patient_id: str, clinician_id: str,
                          decision: int, outcome: int = None,
                          notes: str = '') -> Optional[ClinicalDecisionRecord]:
        """
        Log a clinician's decision on a flagged prediction.

        Args:
            patient_id:   which patient record
            clinician_id: clinician identifier
            decision:     0 or 1 (override changes prediction, confirm keeps it)
            outcome:      true label if known
        """
        for rec in self._queue:
            if rec.patient_id == patient_id:
                rec.clinician_id     = clinician_id
                rec.clinician_decision = decision
                rec.outcome          = outcome
                rec.notes            = notes
                self._reviewed.append(rec)
                self._queue.remove(rec)
                return rec
        return None

    # ── Analytics ─────────────────────────────────────────────────────────

    def get_queue_summary(self) -> dict:
        """Summary of pending review queue."""
        if not self._queue:
            return {'n_pending': 0, 'avg_confidence': None, 'avg_uncertainty': None}
        confs = [r.confidence for r in self._queue]
        uncerts = [r.uncertainty for r in self._queue]
        return {
            'n_pending':        len(self._queue),
            'avg_confidence':   round(np.mean(confs), 4),
            'avg_uncertainty':  round(np.mean(uncerts), 4),
            'reasons':          [r.flag_reason for r in self._queue[:5]],
        }

    def get_override_analytics(self) -> dict:
        """
        Analyse clinician overrides to generate model improvement signals.
        High override rate → model retraining signal.
        """
        reviewed = [r for r in self._reviewed if r.clinician_decision is not None]
        if not reviewed:
            return {'n_reviewed': 0, 'override_rate': None, 'signal': 'INSUFFICIENT_DATA'}

        n_overridden = sum(1 for r in reviewed
                           if r.clinician_decision != r.prediction)
        override_rate = n_overridden / len(reviewed)

        signal = ('RETRAIN_RECOMMENDED' if override_rate > self.OVERRIDE_THRESHOLD
                  else 'MODEL_PERFORMING_ADEQUATELY')

        return {
            'n_reviewed':     len(reviewed),
            'n_overridden':   n_overridden,
            'override_rate':  round(override_rate, 4),
            'signal':         signal,
        }

    def get_full_log_df(self) -> pd.DataFrame:
        """Return all prediction records as a DataFrame."""
        rows = []
        for r in self._log:
            rows.append({
                'patient_id':         r.patient_id,
                'timestamp':          r.timestamp,
                'ai_prediction':      r.prediction,
                'confidence':         r.confidence,
                'uncertainty':        r.uncertainty,
                'flagged':            r.flagged,
                'flag_reason':        r.flag_reason,
                'clinician_decision': r.clinician_decision,
                'outcome':            r.outcome,
                'notes':              r.notes,
            })
        return pd.DataFrame(rows)

    def generate_clinical_report(self, record: ClinicalDecisionRecord) -> str:
        """
        Generate a structured clinical decision report for a flagged prediction.
        Format optimised for clinician plausibility evaluation.
        """
        lines = [
            "=" * 60,
            "    CLINICAL AI RELIABILITY REPORT",
            "=" * 60,
            f"  Patient ID    : {record.patient_id}",
            f"  Timestamp     : {record.timestamp}",
            f"  AI Prediction : {'HIGH RISK (mortality)' if record.prediction == 1 else 'LOW RISK'}",
            f"  Confidence    : {record.confidence:.1%}  "
            f"{'⚠ LOW' if record.confidence < 0.65 else '✓ OK'}",
            f"  Uncertainty   : σ = {record.uncertainty:.4f}  "
            f"{'⚠ HIGH' if record.uncertainty > 0.15 else '✓ OK'}",
            f"  Flagged       : {'YES — requires review' if record.flagged else 'No'}",
            f"  Flag Reason   : {record.flag_reason or 'N/A'}",
            "",
            "  TOP CONTRIBUTING FEATURES (SHAP):",
        ]
        if record.top_features:
            for fname, val in record.top_features[:5]:
                direction = "↑ increases" if val > 0 else "↓ decreases"
                lines.append(f"    • {fname:20s}: {direction} risk  (Δ = {val:+.4f})")
        else:
            lines.append("    (Explainability not available for this prediction)")

        lines += [
            "",
            "  ─ CLINICIAN DECISION REQUIRED ─",
            "  Confirm or override AI recommendation before proceeding.",
            "=" * 60,
        ]
        return "\n".join(lines)
