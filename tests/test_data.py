import pandas as pd
import pytest

from src.data import clean, split_columns


@pytest.fixture
def raw_df():
    """A tiny hand-made table that looks like the raw Telco data."""
    return pd.DataFrame(
        {
            "customerID": ["0001-A", "0002-B", "0003-C", "0004-D"],
            "gender": ["Female", "Male", "Male", "Female"],
            "SeniorCitizen": [0, 1, 0, 0],
            "tenure": [1, 34, 0, 12],
            "MonthlyCharges": [29.85, 56.95, 52.55, 42.30],
            # The third value is blank, like the real customers with tenure 0.
            "TotalCharges": ["29.85", "1889.5", " ", "507.1"],
            "Churn": ["No", "Yes", "No", "Yes"],
        }
    )


def test_clean_drops_customer_id(raw_df):
    result = clean(raw_df)
    assert "customerID" not in result.columns


def test_clean_turns_target_into_0_and_1(raw_df):
    result = clean(raw_df)
    assert result["Churn"].tolist() == [0, 1, 0, 1]


def test_clean_fills_blank_total_charges_with_zero(raw_df):
    result = clean(raw_df)
    assert result["TotalCharges"].tolist() == [29.85, 1889.5, 0.0, 507.1]


def test_clean_does_not_change_the_input(raw_df):
    before = raw_df.copy()
    clean(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_split_columns_separates_numbers_from_text(raw_df):
    numeric, categorical = split_columns(clean(raw_df))
    assert numeric == ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    assert categorical == ["gender"]
    # The target must not appear in either list.
    assert "Churn" not in numeric + categorical
