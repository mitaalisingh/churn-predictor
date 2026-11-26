import pandas as pd
import pytest

from src.data import clean, split_columns, split_data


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


@pytest.fixture
def cleaned_df():
    """100 made-up customers, exactly 30 of them churned."""
    return pd.DataFrame(
        {
            "tenure": range(100),
            "MonthlyCharges": [20.0 + i for i in range(100)],
            "Churn": [1] * 30 + [0] * 70,
        }
    )


def test_split_data_sizes_are_60_20_20(cleaned_df):
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(cleaned_df)
    assert (len(X_train), len(X_val), len(X_test)) == (60, 20, 20)
    assert len(y_train) == 60 and len(y_val) == 20 and len(y_test) == 20


def test_split_data_has_no_overlap(cleaned_df):
    X_train, X_val, X_test, *_ = split_data(cleaned_df)
    all_rows = list(X_train.index) + list(X_val.index) + list(X_test.index)
    assert len(all_rows) == len(set(all_rows)) == 100


def test_split_data_keeps_the_churn_share_in_every_part(cleaned_df):
    y_train, y_val, y_test = split_data(cleaned_df)[3:]
    for part in (y_train, y_val, y_test):
        assert part.mean() == pytest.approx(0.30, abs=0.01)


def test_split_data_gives_the_same_split_every_time(cleaned_df):
    first = split_data(cleaned_df)[0]
    second = split_data(cleaned_df)[0]
    assert list(first.index) == list(second.index)
