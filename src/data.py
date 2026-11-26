from pathlib import Path

import pandas as pd

# This file lives in src/, so the project folder is one level up.
# Building the path from __file__ means it works no matter where we run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"

TARGET = "Churn"
ID_COLUMN = "customerID"


def load_raw(path=DATA_PATH):
    """Read the raw Telco churn CSV into a DataFrame, with no cleaning."""
    return pd.read_csv(path)


def clean(df):
    """Return a cleaned copy of the raw data. The input is left unchanged."""
    df = df.copy()

    # The ID is just a label for each customer, not something to learn from.
    df = df.drop(columns=ID_COLUMN)

    # TotalCharges is read as text because a few rows are blank.
    # errors="coerce" turns those blanks into NaN, then we fill them with 0.0.
    # The blank rows are customers with tenure 0 (they have not paid anything yet).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # The model needs numbers, so Yes becomes 1 and No becomes 0.
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})

    return df


def split_columns(df):
    """Return (numeric_columns, categorical_columns), leaving out the target."""
    features = df.drop(columns=TARGET)
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()
    return numeric_columns, categorical_columns
