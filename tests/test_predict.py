from pathlib import Path

import pytest

from src.predict import describe_factor, load_bundle, predict_churn, validate_customer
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
