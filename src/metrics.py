import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate(y_true, y_proba, threshold=0.5):
    """Score churn probabilities. A customer counts as "will churn" when
    the probability is at or above the threshold.

    PR-AUC does not depend on the threshold; the other numbers do.
    """
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_proba),
    }


def best_f1_threshold(y_true, y_proba):
    """Try thresholds from 0.05 to 0.95 and return the one with the best F1.

    Run this on the validation set, never on the test set.
    """
    thresholds = np.arange(0.05, 0.96, 0.01)
    f1_scores = [evaluate(y_true, y_proba, t)["f1"] for t in thresholds]
    return float(thresholds[int(np.argmax(f1_scores))])
