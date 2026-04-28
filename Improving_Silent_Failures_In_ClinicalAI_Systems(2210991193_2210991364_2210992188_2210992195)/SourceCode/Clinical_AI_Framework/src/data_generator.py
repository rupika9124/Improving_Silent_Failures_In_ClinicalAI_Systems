"""
data_generator.py
-----------------
Generates synthetic clinical data resembling MIMIC-III structure.
Features: vital signs, lab results, demographics.
Task: 30-day ICU mortality prediction.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def generate_clinical_dataset(n_samples: int = 3000, random_state: int = 42) -> dict:
    """
    Generate a synthetic ICU patient dataset for 30-day mortality prediction.

    Features match MIMIC-III style:
    - Demographics: age, sex
    - Vitals: heart_rate, systolic_bp, temperature, respiratory_rate, spo2
    - Labs: wbc, hemoglobin, creatinine, lactate, glucose
    - Clinical: gcs_score, sofa_score, vent_flag

    Returns:
        dict with keys: X_train, X_val, X_test, y_train, y_val, y_test,
                        feature_names, df_full (with subgroup info)
    """
    rng = np.random.RandomState(random_state)
    n = n_samples

    # --- Demographics ---
    age = rng.normal(62, 16, n).clip(18, 95)
    sex = rng.choice([0, 1], n, p=[0.45, 0.55])   # 0=Female, 1=Male
    # Ethnicity encoded: 0=White, 1=Black, 2=Hispanic, 3=Asian, 4=Other
    ethnicity = rng.choice([0, 1, 2, 3, 4], n, p=[0.55, 0.20, 0.12, 0.08, 0.05])

    # --- Vital Signs (first 24h ICU) ---
    heart_rate = rng.normal(88, 18, n).clip(40, 180)
    systolic_bp = rng.normal(118, 22, n).clip(60, 200)
    temperature = rng.normal(37.1, 0.8, n).clip(34, 41)
    resp_rate = rng.normal(18, 5, n).clip(8, 40)
    spo2 = rng.normal(96, 3, n).clip(70, 100)

    # --- Lab Values ---
    wbc = rng.normal(10.5, 5, n).clip(1, 40)
    hemoglobin = rng.normal(10.5, 2.5, n).clip(4, 18)
    creatinine = rng.exponential(1.5, n).clip(0.3, 15)
    lactate = rng.exponential(2, n).clip(0.5, 20)
    glucose = rng.normal(140, 60, n).clip(40, 600)

    # --- Clinical Scores ---
    gcs_score = rng.choice(range(3, 16), n)
    sofa_score = rng.poisson(6, n).clip(0, 24)
    vent_flag = (rng.random(n) < 0.40).astype(int)

    # --- Construct true mortality probability (clinically motivated) ---
    logit = (
        -2.0
        + 0.03 * (age - 60)
        + 0.5  * vent_flag
        + 0.15 * sofa_score
        - 0.10 * (gcs_score - 8)
        + 0.20 * np.maximum(lactate - 2, 0)
        + 0.10 * np.maximum(creatinine - 1.5, 0)
        - 0.02 * (systolic_bp - 90).clip(0)
        + 0.01 * np.maximum(resp_rate - 25, 0)
        + rng.normal(0, 0.5, n)           # individual noise
    )
    # Introduce bias: Black patients (ethnicity==1) have slightly underestimated risk
    # to simulate historical access disparities (as per Case Study 2 in paper)
    logit[ethnicity == 1] -= 0.3

    prob_mortality = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < prob_mortality).astype(int)

    # --- Assemble DataFrame ---
    feature_names = [
        'age', 'sex', 'heart_rate', 'systolic_bp', 'temperature',
        'resp_rate', 'spo2', 'wbc', 'hemoglobin', 'creatinine',
        'lactate', 'glucose', 'gcs_score', 'sofa_score', 'vent_flag'
    ]

    X = np.column_stack([
        age, sex, heart_rate, systolic_bp, temperature,
        resp_rate, spo2, wbc, hemoglobin, creatinine,
        lactate, glucose, gcs_score, sofa_score, vent_flag
    ])

    df = pd.DataFrame(X, columns=feature_names)
    df['ethnicity'] = ethnicity
    df['age_group'] = pd.cut(age, bins=[0, 50, 70, 100], labels=['<50', '50-70', '>70'])
    df['mortality'] = y
    df['true_prob'] = prob_mortality

    # 70/15/15 split (train / calibration / test)
    idx = np.arange(n)
    idx_trainval, idx_test = train_test_split(idx, test_size=0.15, random_state=random_state, stratify=y)
    idx_train, idx_val   = train_test_split(idx_trainval, test_size=0.15/0.85,
                                             random_state=random_state, stratify=y[idx_trainval])

    return {
        'X_train': X[idx_train],
        'X_val':   X[idx_val],
        'X_test':  X[idx_test],
        'y_train': y[idx_train],
        'y_val':   y[idx_val],
        'y_test':  y[idx_test],
        'feature_names': feature_names,
        'df_full': df,
        'idx_train': idx_train,
        'idx_val':   idx_val,
        'idx_test':  idx_test,
    }


def simulate_distribution_shift(X_base: np.ndarray,
                                  feature_names: list,
                                  shift_fraction: float = 0.0,
                                  random_state: int = 99) -> np.ndarray:
    """
    Simulate temporal distribution shift by mixing in a 'drifted' population.
    Drifted population represents older, sicker patients (e.g., pandemic surge).

    Args:
        X_base:          Original test data
        shift_fraction:  Fraction of data to replace with drifted samples (0–1)
        random_state:    RNG seed

    Returns:
        Mixed dataset with shift_fraction drifted samples
    """
    rng = np.random.RandomState(random_state)
    n = len(X_base)
    n_drift = int(n * shift_fraction)

    if n_drift == 0:
        return X_base.copy()

    # Generate drifted samples: older, higher SOFA, lower SpO2
    drifted = X_base[:n_drift].copy()
    age_idx       = feature_names.index('age')
    sofa_idx      = feature_names.index('sofa_score')
    spo2_idx      = feature_names.index('spo2')
    lactate_idx   = feature_names.index('lactate')

    drifted[:, age_idx]     = rng.normal(72, 10, n_drift).clip(50, 95)   # older
    drifted[:, sofa_idx]    = (drifted[:, sofa_idx] + rng.poisson(4, n_drift)).clip(0, 24)
    drifted[:, spo2_idx]    = rng.normal(91, 4, n_drift).clip(70, 100)   # lower SpO2
    drifted[:, lactate_idx] = rng.exponential(4, n_drift).clip(0.5, 20)  # higher lactate

    mixed = X_base.copy()
    mixed[:n_drift] = drifted
    return mixed
