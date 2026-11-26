from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# This file lives in src/, so the project folder is one level up.
# Building the path from __file__ means it works no matter where we run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"

TARGET = "Churn"
ID_COLUMN = "customerID"
RANDOM_STATE = 42  # fixed so the split is the same every time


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


def split_data(df):
    """Split a cleaned DataFrame into train (60%), validation (20%) and test (20%).

    Every part keeps the same share of churners as the full data (stratified).
    Returns X_train, X_val, X_test, y_train, y_val, y_test.
    """
    X = df.drop(columns=TARGET)
    y = df[TARGET]

    # Step 1: keep 60% for training, set 40% aside.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE
    )
    # Step 2: cut the 40% in half, so validation and test get 20% each.
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
