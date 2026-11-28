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

The playbook search needs extra libraries (PyTorch comes with them, so the download is large). They are kept separate so the base install stays light:

```
pip install -r requirements-embeddings.txt
```

## Playbook search

The assistant answers from a small set of retention-playbook documents. This part compares three ways of finding the right document for a question:

- **Keyword (TF-IDF):** word counts, no neural model. Used as the baseline.
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, run locally, with normalized vectors.
- **Embeddings + reranker:** the embedding search finds candidate chunks, then the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` reorders them.

**Data (all synthetic).** The playbook has 24 documents of about 120 to 150 words each. They are synthetic: invented for this project, not taken from a real company. There are 48 evaluation questions, 2 per document, split into 24 dev and 24 test (one question per document in each). The documents and the questions were written by the same author, and some questions deliberately avoid the document's wording. A further 10 clearly off-topic questions are kept separately for testing the guardrail.

**Method.** Results are reduced to one entry per document (its best chunk) before recall@k is computed. Chunk size (300, 500 or 800 characters) and the reranker's candidate pool (10, 20 or 40 chunks) were chosen on the dev questions only. The test questions were then scored once with those settings.

**Test results** (24 questions, 24 documents; recall@k is the share of questions whose correct document is in the top k):

| Method | Chunk size | recall@1 | recall@3 | recall@5 |
|---|---|---|---|---|
| Keyword (TF-IDF) | 800 | 0.375 (9/24) | 0.792 (19/24) | 0.833 (20/24) |
| Embeddings | 500 | 0.708 (17/24) | 0.833 (20/24) | 0.917 (22/24) |
| Embeddings + reranker (pool 10) | 800 | 0.750 (18/24) | 0.917 (22/24) | 1.000 (24/24) |
| Chance level (random order) | - | 0.042 (1/24) | 0.125 (3/24) | 0.208 (5/24) |

**How far to trust this.** With 24 test questions, one question is worth about 4 percentage points, so small gaps between methods are within noise. Because the same author wrote the documents and the questions, the numbers are likely better than they would be on real questions. Treat the results as indicative only. Also, at chunk size 800 every document fits in a single chunk, so the best reranker setting on dev involved no chunking at all.

To reproduce: `python -m src.evaluate_search` (dev only) or `python -m src.evaluate_search --test` (also scores the test questions).

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, SHAP, matplotlib, seaborn, Streamlit, joblib, pytest
