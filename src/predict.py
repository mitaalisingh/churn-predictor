import math

import joblib
import pandas as pd

from src.timing import timed
from src.train import MODEL_PATH


def load_bundle(path=MODEL_PATH):
    """Load the saved model (made by python -m src.train)."""
    return joblib.load(path)


def validate_customer(bundle, customer):
    """Check one customer. Returns a list of problems (empty list means it is fine)."""
    if not isinstance(customer, dict):
        return ["customer must be an object with one value per column"]

    problems = []
    columns = bundle["feature_columns"]
    missing = [c for c in columns if c not in customer]
    extra = [c for c in customer if c not in columns]
    if missing:
        problems.append(f"missing columns: {missing}")
    if extra:
        problems.append(f"unknown columns: {extra}")

    for column, allowed in bundle["categorical_values"].items():
        if column in customer and customer[column] not in allowed:
            problems.append(f"{column}: {customer[column]!r} is not one of {allowed}")

    for column, (low, high) in bundle["numeric_ranges"].items():
        if column not in customer:
            continue
        value = customer[column]
        # bool is a number in Python, but True/False is not a valid charge or tenure.
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            problems.append(f"{column}: must be a number, got {value!r}")
        elif not low <= value <= high:
            problems.append(f"{column}: {value} is outside the range seen in training ({low} to {high})")
    return problems


def describe_factor(bundle, customer, feature_name):
    """Turn a model column name into a sentence about this customer.

    The model turns a text column like Contract into one 0/1 column per value
    (for example Contract_Two year), so the raw name can mislead: it may raise
    the risk because the customer does NOT have that value.
    """
    for column in bundle["categorical_values"]:
        if feature_name.startswith(column + "_"):
            value = feature_name[len(column) + 1:]
            return f"{column} is {value}" if customer[column] == value else f"{column} is not {value}"
    return f"{feature_name} = {customer[feature_name]}"


def predict_churn(bundle, customer):
    """Return churn probability, a risk label and the top factors raising the risk.

    Raises ValueError with all problems if the customer data is not valid.
    """
    problems = validate_customer(bundle, customer)
    if problems:
        raise ValueError("; ".join(problems))

    row = pd.DataFrame([customer], columns=bundle["feature_columns"])
    pipeline = bundle["pipeline"]
    with timed("predict"):
        probability = float(pipeline.predict_proba(row)[0, 1])

    # LightGBM can return each column's push on the score (TreeSHAP) with pred_contrib=True.
    # The last number is the starting value, so it is dropped.
    with timed("explain"):
        transformed = pipeline[:-1].transform(row)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        pushes = pipeline[-1].predict(transformed, pred_contrib=True)[0][:-1]
        names = [n.split("__", 1)[1] for n in pipeline[0].get_feature_names_out()]
        raising = sorted(zip(names, pushes), key=lambda pair: pair[1], reverse=True)[:3]

    return {
        "churn_probability": round(probability, 3),
        "risk_level": "high" if probability >= bundle["threshold"] else "low",
        "top_factors_raising_risk": [describe_factor(bundle, customer, name) for name, push in raising if push > 0],
    }
