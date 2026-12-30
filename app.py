"""
Pneumonia Risk Prediction — Interactive Streamlit Application.

Trains open-source scikit-learn classifiers on a synthetic or uploaded clinical
cohort, displays ROC/classification metrics and feature importance, and provides
single-patient and batch CSV triage risk scoring.
"""

from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data_generator import FEATURE_COLUMNS, TARGET_COLUMN, generate_synthetic_cohort
from src.model import risk_tier, train_and_evaluate

DATA_PATH = Path(__file__).parent / "data" / "sample_pneumonia_cohort.csv"

st.set_page_config(
    page_title="Pneumonia Risk Prediction",
    page_icon="🩺",
    layout="wide",
)


@st.cache_data
def load_default_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return generate_synthetic_cohort(n_samples=1200, seed=42)


def main() -> None:
    st.title("🩺 Pneumonia Risk Prediction")
    st.caption(
        "Educational ML triage workbench using synthetic/uploaded clinical vitals & labs. "
        "Not a substitute for medical diagnosis."
    )

    with st.sidebar:
        st.header("Configuration")
        model_name = st.selectbox(
            "Classifier",
            ["Gradient Boosting", "Random Forest", "Logistic Regression"],
            index=0,
        )
        uploaded_file = st.file_uploader("Upload Cohort CSV (optional)", type=["csv"])
        regen_clicked = st.button("Regenerate Synthetic Cohort")

        if regen_clicked:
            st.session_state["custom_df"] = generate_synthetic_cohort(
                n_samples=1200, seed=int(pd.Timestamp.now().timestamp()) % 10000
            )
            st.success("Generated fresh synthetic cohort.")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.info(f"Using uploaded dataset: {uploaded_file.name} ({len(df)} rows)")
    elif "custom_df" in st.session_state:
        df = st.session_state["custom_df"]
    else:
        df = load_default_data()

    try:
        result = train_and_evaluate(df, model_name=model_name)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    tab_triage, tab_perf, tab_batch = st.tabs(
        ["Single-Patient Triage", "Model Performance & EDA", "Batch CSV Scoring"]
    )

    with tab_triage:
        st.subheader("Enter Patient Vitals & Risk Factors")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.slider("Age (years)", 1, 95, 62)
            spo2 = st.slider("SpO2 (%)", 78.0, 100.0, 92.5, step=0.5)
            temp_c = st.slider("Temperature (°C)", 35.5, 40.8, 38.6, step=0.1)
            resp_rate = st.slider("Respiratory Rate (breaths/min)", 10, 44, 26)

        with col2:
            heart_rate = st.slider("Heart Rate (bpm)", 48, 155, 104)
            wbc_count = st.slider("WBC Count (10⁹/L)", 2.5, 32.0, 14.8, step=0.5)
            crp_mg_l = st.slider("CRP (mg/L)", 0.5, 280.0, 85.0, step=1.0)

        with col3:
            smoking_history = int(st.checkbox("Smoking History", value=True))
            copd_or_asthma = int(st.checkbox("COPD or Asthma", value=True))
            immunocompromised = int(st.checkbox("Immunocompromised", value=False))
            diabetes = int(st.checkbox("Diabetes", value=False))
            recent_viral_uri = int(st.checkbox("Recent Viral URI", value=True))

        patient_df = pd.DataFrame([{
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
        }])

        prob = float(result.pipeline.predict_proba(patient_df)[0, 1])
        tier, guidance = risk_tier(prob)

        st.divider()
        m1, m2 = st.columns([1, 2])
        m1.metric("Predicted Pneumonia Risk", f"{prob * 100:.1f}%", delta=tier)
        m2.info(f"**{tier}:** {guidance}")

    with tab_perf:
        m_cols = st.columns(5)
        m_cols[0].metric("ROC-AUC", f"{result.metrics['roc_auc']:.3f}")
        m_cols[1].metric("Accuracy", f"{result.metrics['accuracy']:.3f}")
        m_cols[2].metric("Precision", f"{result.metrics['precision']:.3f}")
        m_cols[3].metric("Recall", f"{result.metrics['recall']:.3f}")
        m_cols[4].metric("F1-Score", f"{result.metrics['f1']:.3f}")

        c1, c2 = st.columns(2)
        with c1:
            fpr, tpr = result.roc_data
            fig, ax = plt.subplots(figsize=(5.5, 4))
            ax.plot(fpr, tpr, label=f"{model_name} (AUC={result.metrics['roc_auc']:.3f})")
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curve")
            ax.legend(loc="lower right")
            st.pyplot(fig)
            plt.close(fig)

        with c2:
            top_fi = result.feature_importance.head(10).iloc[::-1]
            fig, ax = plt.subplots(figsize=(5.5, 4))
            ax.barh(top_fi["feature"], top_fi["importance"])
            ax.set_xlabel("Importance")
            ax.set_title("Top Features")
            st.pyplot(fig)
            plt.close(fig)

        st.dataframe(df.head(25), use_container_width=True)

    with tab_batch:
        st.subheader("Batch Risk Scoring")
        batch_file = st.file_uploader(
            "Upload CSV with feature columns for scoring",
            type=["csv"],
            key="batch_uploader",
        )
        source_df = pd.read_csv(batch_file) if batch_file else df[FEATURE_COLUMNS].head(50).copy()
        missing = [c for c in FEATURE_COLUMNS if c not in source_df.columns]
        if missing:
            st.warning(f"Missing required columns: {missing}")
        else:
            probs = result.pipeline.predict_proba(source_df[FEATURE_COLUMNS])[:, 1]
            scored = source_df.copy()
            scored["predicted_risk_prob"] = probs.round(4)
            scored["risk_tier"] = [risk_tier(p)[0] for p in probs]
            st.dataframe(scored.head(50), use_container_width=True)
            st.download_button(
                "Download Scored CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="pneumonia_risk_scored.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
