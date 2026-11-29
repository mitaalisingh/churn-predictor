from pathlib import Path

import pytest

import pandas as pd

from src.predict import (
    describe_factor, explain_batch, load_bundle, predict_churn, validate_customer, validate_dataframe,
)
from src.train import MODEL_PATH


def test_a_valid_customer_gets_a_probability_and_a_risk_level(bundle, customer):
    result = predict_churn(bundle, customer)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["risk_level"] in ("high", "low")
    assert len(result["top_factors_raising_risk"]) <= 3


def test_missing_columns_are_reported(bundle):
    problems = validate_customer(bundle, {"tenure": 5})
    assert any("missing columns" in p for p in problems)


def test_unknown_columns_are_reported(bundle, customer):
    problems = validate_customer(bundle, {**customer, "favourite_colour": "red"})
    assert any("unknown columns" in p for p in problems)


def test_unknown_category_is_reported(bundle, customer):
    problems = validate_customer(bundle, {**customer, "Contract": "Weekly"})
    assert any("Contract" in p and "not one of" in p for p in problems)


def test_number_outside_training_range_is_reported(bundle, customer):
    problems = validate_customer(bundle, {**customer, "tenure": -5})
    assert any("tenure" in p and "outside the range" in p for p in problems)


def test_text_and_booleans_are_not_accepted_as_numbers(bundle, customer):
    assert validate_customer(bundle, {**customer, "tenure": "5"})
    assert validate_customer(bundle, {**customer, "tenure": True})
    assert validate_customer(bundle, {**customer, "MonthlyCharges": float("nan")})


def test_predict_churn_raises_on_invalid_input(bundle, customer):
    with pytest.raises(ValueError):
        predict_churn(bundle, {**customer, "Contract": "Weekly"})


@pytest.mark.skipif(not Path(MODEL_PATH).exists(), reason="saved model not built (run python -m src.train)")
def test_the_saved_model_expects_all_19_columns():
    assert len(load_bundle()["feature_columns"]) == 19


def test_factor_descriptions_use_the_customers_real_values(bundle, customer):
    # The customer is on Month-to-month.
    assert describe_factor(bundle, customer, "Contract_Month-to-month") == "Contract is Month-to-month"
    assert describe_factor(bundle, customer, "Contract_Two year") == "Contract is not Two year"
    assert describe_factor(bundle, customer, "tenure") == "tenure = 5"


def test_predicted_factors_are_readable_sentences(bundle, customer):
    for factor in predict_churn(bundle, customer)["top_factors_raising_risk"]:
        assert factor.startswith(("tenure =", "MonthlyCharges =", "Contract is"))


def make_table(customer, n=3):
    return pd.DataFrame([customer] * n)


def test_a_good_table_has_no_problems_and_extra_columns_are_allowed(bundle, customer):
    table = make_table(customer)
    table["customerID"] = ["a", "b", "c"]
    table["Churn"] = ["Yes", "No", "No"]
    assert validate_dataframe(bundle, table) == []


def test_table_problems_are_summarised_per_column(bundle, customer):
    table = make_table(customer)
    table.loc[0, "Contract"] = "Weekly"
    table.loc[1, "tenure"] = -5
    table.loc[2, "MonthlyCharges"] = None
    problems = validate_dataframe(bundle, table)
    assert any(p.startswith("Contract: 1 rows") and "Weekly" in p for p in problems)
    assert any(p.startswith("tenure: 1 rows are outside the range") for p in problems)
    assert any(p.startswith("MonthlyCharges: 1 rows are blank") for p in problems)


def test_a_table_with_missing_columns_is_rejected_with_the_names(bundle):
    problems = validate_dataframe(bundle, pd.DataFrame({"tenure": [1]}))
    assert len(problems) == 1 and "missing columns" in problems[0] and "Contract" in problems[0]


def test_batch_explanations_match_the_single_customer_result(bundle, customer):
    other = {**customer, "tenure": 60, "Contract": "Two year"}
    table = pd.DataFrame([customer, other])
    probabilities, factors = explain_batch(bundle, table)
    for i, row in enumerate([customer, other]):
        single = predict_churn(bundle, row)
        assert round(float(probabilities[i]), 3) == single["churn_probability"]
        assert [describe_factor(bundle, row, name) for name, _ in factors[i]] == single["top_factors_raising_risk"]
    assert all(len(f) <= 3 for f in factors)
