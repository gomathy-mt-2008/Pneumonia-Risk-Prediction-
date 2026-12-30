"""Model training, evaluation, and explainability utilities for pneumonia risk prediction."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_generator import FEATURE_COLUMNS, TARGET_COLUMN

NUMERIC_FEATURES = [
    "age",
    "spo2",
    "temp_c",
    "resp_rate",
    "heart_rate",
    "wbc_count",
    "crp_mg_l",
]
BINARY_FEATURES = [
    "smoking_history",
    "copd_or_asthma",
    "immunocompromised",
    "diabetes",
    "recent_viral_uri",
]


@dataclass
class TrainingResult:
    model_name: str
    pipeline: Pipeline
    metrics: dict[str, float]
    roc_data: tuple[np.ndarray, np.ndarray]
    feature_importance: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.Series


def _build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    binary_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("bin", binary_pipe, BINARY_FEATURES),
    ])


def _get_estimator(model_name: str):
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=250, max_depth=9, class_weight="balanced", random_state=42
        )
    if model_name == "Gradient Boosting":
        return GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.05, max_depth=3, random_state=42
        )
    raise ValueError(f"Unsupported model: {model_name}")


def train_and_evaluate(df: pd.DataFrame, model_name: str = "Gradient Boosting") -> TrainingResult:
    """Train a scikit-learn pipeline and compute classification + ROC metrics."""
    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.22, stratify=y, random_state=42
    )

    preprocessor = _build_preprocessor()
    estimator = _get_estimator(model_name)
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", estimator),
    ])
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }

    fpr, tpr, _ = roc_curve(y_test, y_prob)

    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        importances = np.zeros(len(FEATURE_COLUMNS))

    fi_df = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return TrainingResult(
        model_name=model_name,
        pipeline=pipeline,
        metrics=metrics,
        roc_data=(fpr, tpr),
        feature_importance=fi_df,
        X_test=X_test,
        y_test=y_test,
    )


def risk_tier(probability: float) -> tuple[str, str]:
    """Map predicted probability to a triage tier and guidance label."""
    if probability >= 0.70:
        return "High Risk", "Urgent physician evaluation & chest imaging recommended."
    if probability >= 0.35:
        return "Moderate Risk", "Closer clinical monitoring, labs, and follow-up advised."
    return "Low Risk", "Routine outpatient follow-up; reassess if symptoms worsen."
