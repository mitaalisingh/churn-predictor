# Customer Churn Predictor

Predicts which telecom customers are likely to cancel their service, and explains why.

A retention team can use the output to decide whom to contact and what to offer before the customer leaves.

## Status

Work in progress. Project structure and environment are set up; data loading, modelling and the app are being added step by step.

## Planned approach

- Binary classification on the Telco Customer Churn dataset (about 7,000 customers, roughly 27% churn)
- Baselines first (majority class, logistic regression), then tree models (decision tree, random forest, LightGBM)
- Evaluation with precision, recall, F1, PR-AUC and a confusion matrix, since accuracy is misleading on imbalanced data
- Careful train / validation / test splits and a check for data leakage
- Per-customer explanations with SHAP
- A small Streamlit app to try the model

## Project structure

```
churn-predictor/
├── data/            raw dataset (telco_churn.csv)
├── notebooks/       exploration notebooks
├── src/             reusable code
├── tests/           automated tests
├── models/          saved trained model
├── app.py           Streamlit app
├── requirements.txt pinned dependencies
└── README.md
```

## Setup

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the Telco Customer Churn dataset from Kaggle and save it as `data/telco_churn.csv`.

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, SHAP, matplotlib, seaborn, Streamlit, joblib, pytest
