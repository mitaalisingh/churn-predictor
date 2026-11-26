import pandas as pd
import pytest

from src.metrics import evaluate


def test_evaluate_on_a_tiny_example():
    y_true = pd.Series([1, 1, 0, 0])
    y_proba = pd.Series([0.9, 0.4, 0.6, 0.1])
    scores = evaluate(y_true, y_proba, threshold=0.5)
    # Predictions at 0.5 are [1, 0, 1, 0]: one hit, one miss, one false alarm.
    assert scores["precision"] == pytest.approx(0.5)
    assert scores["recall"] == pytest.approx(0.5)
    assert scores["accuracy"] == pytest.approx(0.5)


def test_higher_threshold_gives_fewer_alerts():
    y_true = pd.Series([1, 1, 0, 0])
    y_proba = pd.Series([0.9, 0.4, 0.6, 0.1])
    assert evaluate(y_true, y_proba, threshold=0.95)["recall"] == 0.0
