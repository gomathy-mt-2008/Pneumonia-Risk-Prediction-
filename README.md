# Pneumonia Risk Prediction

An interactive, open-source machine learning web application for estimating pneumonia triage risk from clinical vitals, laboratory markers, and comorbidity flags.

## Overview
This project builds an end-to-end **scikit-learn** and **Streamlit** workflow that runs 100% locally with no paid APIs or external services. It includes a synthetic clinical cohort out of the box and supports uploading custom CSV datasets for retraining and batch risk scoring.

## Features
- **Single-Patient Triage UI:** Interactive sliders and checkboxes for SpO2, temperature, respiratory rate, heart rate, WBC, CRP, age, and comorbidities with instant risk probability and triage tier guidance.
- **Model Comparison & Diagnostics:** Switch between **Gradient Boosting**, **Random Forest**, and **Logistic Regression**, and inspect ROC-AUC, accuracy, precision, recall, F1-score, ROC curves, and feature importance.
- **Batch CSV Scoring:** Score cohorts in bulk and export results as a downloadable CSV.
- **Synthetic Data Generator:** Regenerate realistic synthetic patient cohorts on demand.

## Tech Stack
- **Python 3.10+**
- **Streamlit** (interactive UI)
- **pandas & NumPy** (data manipulation & synthetic generation)
- **scikit-learn** (preprocessing pipelines, classifiers, evaluation metrics)
- **matplotlib** (ROC and feature importance charts)

## Project Structure
```text
pneumonia-risk-prediction/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── sample_pneumonia_cohort.csv
│   └── feature_schema.json
└── src/
    ├── __init__.py
    ├── data_generator.py
    └── model.py
```

## Setup & Run
```bash
cd pneumonia-risk-prediction
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

> **Disclaimer:** Synthetic data and predictions are for educational and portfolio demonstration only, not clinical decision-making.
