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

To run the assistant, also copy `.env.example` to `.env` and put your own Gemini API key in it (the `.env` file is git-ignored and must never be committed), then train and save the churn model:

```
cp .env.example .env             # then edit .env by hand
python -m src.train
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

## Assistant

A retention agent can ask a question, optionally with one customer record. The assistant is built on Gemini (model `gemini-3.8-flash`, free tier, through the `google-genai` SDK) and has two tools:

- `predict_churn`: returns a high or low risk level and the main factors raising the risk for one customer. The saved LightGBM model is trained on the training split only, and the risk threshold (0.34) was chosen on the validation split. The input is checked first: all 19 columns must be present, categories must be ones seen in training, and numbers must be inside the training range. A problem is sent back to the model as a tool error.
- `search_playbook`: the embedding search plus reranker described above. If the best match is not similar enough to the question (cosine score below 0.22), it returns nothing, and the assistant says it can only help with retention actions from the playbook. The 0.22 cutoff sits between the lowest on-topic dev question (0.265) and the highest off-topic question (0.171). It was tuned on the same small sets, so treat it as a rough setting.

**How a request works.** The tool-calling loop is written by hand (automatic function calling is off): the question goes to the model, the code runs the tool calls the model asks for through a dispatcher that rejects unknown tools and bad arguments, the results go back to the model, and this repeats for at most 4 model calls. The system prompt tells the model to use only tool results, to cite playbook documents in square brackets, never to tell a customer that a model predicted anything, and not to invent policies, amounts or discounts.

**Code checks after the answer.** Every cited document must have been returned by `search_playbook` in the same request. If that fails, the API errors, a rate limit (429) persists after 2 retries, the round limit is reached, or the answer is empty, the assistant falls back to an extractive answer that quotes the retrieved passages and is flagged as `fallback`. The fallback searches with the question text only, so for a request that is just "review this customer" the passages it quotes may not fit that customer. `use_llm=False` turns the model off for tests and for when no key is set. Each request logs its tokens and latency. The free tier costs nothing, so the logged cost is always 0.0.

**Tests.** The tests use a scripted fake client, so they need no network and no key: tool dispatch, unknown tools, validation errors passed back to the model, the citation check, fallback on API errors, retry on 429, the round limit, and the `use_llm=False` switch.

**Live cases.** `data/assistant_cases.json` has 10 cases: a high-risk and a low-risk customer (hand-made records, not rows from the dataset), three playbook questions, three off-topic questions, one invalid customer and one prompt-injection attempt. `python -m src.run_assistant_eval` runs them against Gemini with pauses between calls and writes the pass counts to `reports/assistant_eval.json`. It does nothing if `GEMINI_API_KEY` is not set. The pass checks are simple rules, and the saved report keeps every answer so you can read them.

**Live results (one run on 2026-11-29, `gemini-3.8-flash`, free tier).** 6 of 10 cases passed and 4 fell back to quoted passages. All 4 fallbacks were the same Google server error (503), on the high-risk customer, one playbook question, one off-topic question and the prompt-injection attempt, so Gemini's behaviour on those four was not tested and is unknown. Passed: low-risk customer, 2 of 3 playbook questions, 2 of 3 off-topic questions, the invalid customer. The run used 21,253 tokens in total at a cost of 0.0, and the average time per request was 54 seconds (individual requests ranged from about 3 seconds for the instant fallbacks to 164 seconds), which is slow for an interactive app. Only 429 errors are retried; a 503 goes straight to the fallback. After this run, the citation check was fixed to also read grouped citations such as `[a, b]`, which the saved run was judged without, so the passes above should be re-checked with a new run. Ten cases is a small sample, and one run is only a snapshot.

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, SHAP, matplotlib, seaborn, sentence-transformers, google-genai (Gemini), python-dotenv, Streamlit, joblib, pytest
