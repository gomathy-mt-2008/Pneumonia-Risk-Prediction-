"""Synthetic clinical dataset generator for pneumonia risk prediction."""

from __future__ import annotations
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "age",
    "spo2",
    "temp_c",
    "resp_rate",
    "heart_rate",
    "wbc_count",
    "crp_mg_l",
    "smoking_history",
    "copd_or_asthma",
    "immunocompromised",
    "diabetes",
    "recent_viral_uri",
]
TARGET_COLUMN = "pneumonia_risk"


def generate_synthetic_cohort(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic patient cohort with pneumonia risk labels."""
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(54, 20, n_samples).round(0), 1, 95).astype(int)
    spo2 = np.clip(rng.normal(96.0, 3.2, n_samples).round(1), 78.0, 100.0)
    temp_c = np.clip(rng.normal(37.4, 1.0, n_samples).round(1), 35.5, 40.8)
    resp_rate = np.clip(rng.normal(20, 6.5, n_samples).round(0), 10, 44).astype(int)
    heart_rate = np.clip(rng.normal(88, 18, n_samples).round(0), 48, 155).astype(int)
    wbc_count = np.clip(rng.gamma(shape=4.2, scale=2.4, size=n_samples).round(1), 2.5, 32.0)
    crp_mg_l = np.clip(rng.exponential(scale=38.0, size=n_samples).round(1), 0.5, 280.0)

    smoking_history = rng.choice([0, 1], size=n_samples, p=[0.68, 0.32])
    copd_or_asthma = rng.choice([0, 1], size=n_samples, p=[0.78, 0.22])
    immunocompromised = rng.choice([0, 1], size=n_samples, p=[0.88, 0.12])
    diabetes = rng.choice([0, 1], size=n_samples, p=[0.80, 0.20])
    recent_viral_uri = rng.choice([0, 1], size=n_samples, p=[0.62, 0.38])

    logit = (
        -5.8
        + 0.032 * np.maximum(age - 45, 0)
        + 0.38 * np.maximum(94.0 - spo2, 0)
        + 0.95 * np.maximum(temp_c - 37.8, 0)
        + 0.14 * np.maximum(resp_rate - 20, 0)
        + 0.018 * np.maximum(heart_rate - 95, 0)
        + 0.11 * np.maximum(wbc_count - 10.5, 0)
        + 0.012 * crp_mg_l
        + 0.65 * smoking_history
        + 0.95 * copd_or_asthma
        + 1.15 * immunocompromised
        + 0.45 * diabetes
        + 0.72 * recent_viral_uri
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    pneumonia_risk = rng.binomial(1, prob)

    return pd.DataFrame({
        "patient_id": [f"PT-{i:04d}" for i in range(1, n_samples + 1)],
        "age": age,
        "spo2": spo2,
        "temp_c": temp_c,
        "resp_rate": resp_rate,
        "heart_rate": heart_rate,
        "wbc_count": wbc_count,
        "crp_mg_l": crp_mg_l,
        "smoking_history": smoking_history,
        "copd_or_asthma": copd_or_asthma,
        "immunocompromised": immunocompromised,
        "diabetes": diabetes,
        "recent_viral_uri": recent_viral_uri,
        TARGET_COLUMN: pneumonia_risk,
    })
