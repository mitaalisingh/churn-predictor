"""Compute the churn model results and save them.

    python -m src.make_report            # writes reports/metrics.json and the figures
    python -m src.make_report --readme   # rewrites the results tables in README.md from metrics.json

The split is a stratified random 60/20/20 split, because the data has no date
column. The test split is scored once per model here, after all choices
(tree depth, threshold, which model to use) were made on validation data.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data import PROJECT_ROOT, RANDOM_STATE, clean, load_raw, split_columns, split_data
from src.features import build_preprocessor
from src.metrics import best_f1_threshold, evaluate
from src.train import MODEL_SETTINGS

REPORTS = PROJECT_ROOT / "reports"
METRICS_PATH = REPORTS / "metrics.json"
FIGURES = REPORTS / "figures"
README_PATH = PROJECT_ROOT / "README.md"
CHOSEN_MODEL = "LightGBM"  # chosen before looking at the test set (see README)
LEAKAGE_WARNING_LINE = 0.8


def compute():
    import shap  # imported here because it is slow to load and only this function needs it

    df = clean(load_raw())
    numeric_columns, categorical_columns = split_columns(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    def pipeline(classifier):
        return make_pipeline(build_preprocessor(numeric_columns, categorical_columns), classifier)

    # --- decision tree depth: the overfitting picture, depth chosen on validation ---
    depths = list(range(1, 21))
    train_curve, val_curve = [], []
    for depth in depths:
        tree = pipeline(DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)).fit(X_train, y_train)
        train_curve.append(evaluate(y_train, tree.predict_proba(X_train)[:, 1])["pr_auc"])
        val_curve.append(evaluate(y_val, tree.predict_proba(X_val)[:, 1])["pr_auc"])
    best_depth = depths[val_curve.index(max(val_curve))]

    plt.figure(figsize=(6.5, 4.2))
    plt.plot(depths, train_curve, label="train")
    plt.plot(depths, val_curve, label="validation")
    plt.axvline(best_depth, color="grey", linestyle=":", label=f"best depth on validation ({best_depth})")
    plt.xlabel("Decision tree depth")
    plt.ylabel("PR-AUC")
    plt.title("Decision tree: train vs validation by depth")
    plt.legend()
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES / "overfitting.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- every model: validation PR-AUC and 5-fold cross-validation on the training data ---
    models = {
        "Majority class": pipeline(DummyClassifier(strategy="most_frequent")),
        "Logistic regression": pipeline(LogisticRegression(max_iter=1000)),
        f"Decision tree (depth {best_depth})": pipeline(DecisionTreeClassifier(max_depth=best_depth, random_state=RANDOM_STATE)),
        "Random forest": pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1)),
        "LightGBM": pipeline(LGBMClassifier(**MODEL_SETTINGS)),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison = {}
    for name, model in models.items():
        cv = cross_val_score(model, X_train, y_train, cv=folds, scoring="average_precision")
        model.fit(X_train, y_train)
        val_proba = model.predict_proba(X_val)[:, 1]
        comparison[name] = {
            "validation_pr_auc": evaluate(y_val, val_proba)["pr_auc"],
            "cv_pr_auc_mean": float(cv.mean()),
            "cv_pr_auc_std": float(cv.std()),
        }

    # --- test set: scored once for the chosen model and the two baselines ---
    test = {}
    for name in ("Majority class", "Logistic regression", CHOSEN_MODEL):
        model = models[name]
        threshold = best_f1_threshold(y_val, model.predict_proba(X_val)[:, 1]) if name != "Majority class" else 0.5
        proba = model.predict_proba(X_test)[:, 1]
        scores = evaluate(y_test, proba, threshold)
        tn, fp, fn, tp = confusion_matrix(y_test, (proba >= threshold).astype(int)).ravel()
        test[name] = {"threshold": round(threshold, 2), **{k: float(v) for k, v in scores.items()},
                      "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}

    # --- leakage check: how well does each single column predict churn on its own? ---
    single_column = {}
    for column in X_train.columns:
        num = [column] if column in numeric_columns else []
        cat = [column] if column in categorical_columns else []
        one = pipeline_for(num, cat, DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE))
        one.fit(X_train[[column]], y_train)
        single_column[column] = evaluate(y_val, one.predict_proba(X_val[[column]])[:, 1])["pr_auc"]
    single_column = dict(sorted(single_column.items(), key=lambda item: item[1], reverse=True))

    # --- SHAP summary figure (validation set, LightGBM) ---
    preprocessor = build_preprocessor(numeric_columns, categorical_columns)
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_val_t = X_val_t.toarray() if sparse.issparse(X_val_t) else X_val_t
    names = [n.split("__", 1)[1] for n in preprocessor.get_feature_names_out()]
    booster = LGBMClassifier(**MODEL_SETTINGS).fit(X_train_t, y_train)
    shap_values = shap.TreeExplainer(booster)(pd.DataFrame(X_val_t, columns=names))
    shap.plots.beeswarm(shap_values, max_display=12, show=False)
    plt.title("What pushes the churn score up or down (validation set)")
    plt.savefig(FIGURES / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    metrics = {
        "dataset": {
            "rows": len(df),
            "churn_rate": float(df["Churn"].mean()),
            "train_rows": len(X_train), "validation_rows": len(X_val), "test_rows": len(X_test),
            "split_method": "stratified random 60/20/20 (random_state=42); the data has no date column, so no time-based split was possible",
        },
        "models": comparison,
        "chosen_model": CHOSEN_MODEL,
        "test": test,
        "single_column_pr_auc": single_column,
        "leakage_warning_line": LEAKAGE_WARNING_LINE,
        "figures": ["reports/figures/overfitting.png", "reports/figures/shap_summary.png"],
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def pipeline_for(num, cat, classifier):
    return make_pipeline(build_preprocessor(num, cat), classifier)


def readme_tables(metrics):
    """Markdown tables built only from numbers in metrics.json."""
    d = metrics["dataset"]
    lines = [
        f"The split is a stratified random 60/20/20 split ({d['train_rows']} / {d['validation_rows']} / {d['test_rows']} rows), "
        "because the dataset has no date column, so a time-based split was not possible. "
        f"{d['churn_rate']:.1%} of customers churned.",
        "",
        "**Model comparison** (PR-AUC; cross-validation is 5-fold on the training split):",
        "",
        "| Model | Validation PR-AUC | Cross-validation PR-AUC (mean ± std) |",
        "|---|---|---|",
    ]
    for name, m in metrics["models"].items():
        lines.append(f"| {name} | {m['validation_pr_auc']:.3f} | {m['cv_pr_auc_mean']:.3f} ± {m['cv_pr_auc_std']:.3f} |")
    lines += [
        "",
        f"**Test set** (scored once; threshold chosen on validation for best F1; chosen model: {metrics['chosen_model']}):",
        "",
        "| Model | Threshold | Precision | Recall | F1 | PR-AUC | TN | FP | FN | TP |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, t in metrics["test"].items():
        c = t["confusion_matrix"]
        lines.append(
            f"| {name} | {t['threshold']} | {t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | "
            f"{t['pr_auc']:.3f} | {c['tn']} | {c['fp']} | {c['fn']} | {c['tp']} |"
        )
    lines += [
        "",
        "**Leakage check: each column on its own** (a depth-3 tree that sees one column only, PR-AUC on validation; "
        f"a value above {metrics['leakage_warning_line']} would be a warning sign, and a model with no skill scores about {d['churn_rate']:.2f}):",
        "",
        "| Column | PR-AUC alone | Column | PR-AUC alone |",
        "|---|---|---|---|",
    ]
    items = list(metrics["single_column_pr_auc"].items())
    half = (len(items) + 1) // 2
    for i in range(half):
        left = items[i]
        right = items[i + half] if i + half < len(items) else ("", None)
        right_value = "" if right[1] is None else f"{right[1]:.3f}"
        lines.append(f"| {left[0]} | {left[1]:.3f} | {right[0]} | {right_value} |")
    return "\n".join(lines)


def update_readme(metrics):
    text = README_PATH.read_text()
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    if start not in text or end not in text:
        raise SystemExit("README.md has no results markers")
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    README_PATH.write_text(before + start + "\n" + readme_tables(metrics) + "\n" + end + after)


if __name__ == "__main__":
    if "--readme" in sys.argv:
        update_readme(json.loads(METRICS_PATH.read_text()))
        print("README results tables updated from", METRICS_PATH.relative_to(PROJECT_ROOT))
    else:
        compute()
        print("saved", METRICS_PATH.relative_to(PROJECT_ROOT), "and figures in", FIGURES.relative_to(PROJECT_ROOT))
