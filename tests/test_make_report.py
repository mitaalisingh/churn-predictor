from src.make_report import readme_tables


def tiny_metrics():
    return {
        "dataset": {"rows": 100, "churn_rate": 0.3, "train_rows": 60, "validation_rows": 20, "test_rows": 20},
        "models": {"Model A": {"validation_pr_auc": 0.5, "cv_pr_auc_mean": 0.4, "cv_pr_auc_std": 0.05}},
        "chosen_model": "Model A",
        "test": {"Model A": {"threshold": 0.4, "precision": 0.6, "recall": 0.7, "f1": 0.65, "pr_auc": 0.55,
                             "confusion_matrix": {"tn": 10, "fp": 2, "fn": 3, "tp": 5}}},
        "single_column_pr_auc": {"tenure": 0.47, "gender": 0.26, "Contract": 0.42},
        "leakage_warning_line": 0.8,
    }


def test_tables_show_the_numbers_from_the_metrics_file():
    text = readme_tables(tiny_metrics())
    assert "| Model A | 0.500 | 0.400 ± 0.050 |" in text
    assert "| Model A | 0.4 | 0.600 | 0.700 | 0.650 | 0.550 | 10 | 2 | 3 | 5 |" in text
    assert "(60 / 20 / 20 rows)" in text


def test_the_split_statement_says_it_is_random_because_there_is_no_date_column():
    text = readme_tables(tiny_metrics())
    assert "random" in text and "no date column" in text


def test_the_single_column_table_lists_every_column():
    text = readme_tables(tiny_metrics())
    for column in ("tenure", "gender", "Contract"):
        assert column in text
