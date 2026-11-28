import numpy as np
import pandas as pd
import pytest

from src.train import fit_bundle


@pytest.fixture(scope="session")
def bundle():
    """A tiny model on made-up customers, so tests need neither the CSV nor the saved model."""
    rng = np.random.RandomState(0)
    n = 200
    X = pd.DataFrame(
        {
            "tenure": rng.randint(0, 73, n),
            "MonthlyCharges": rng.uniform(20, 110, n).round(2),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        }
    )
    y = ((X["Contract"] == "Month-to-month") & (X["tenure"] < 24)).astype(int)
    return fit_bundle(X, y, threshold=0.5)


@pytest.fixture
def customer():
    return {"tenure": 5, "MonthlyCharges": 50.0, "Contract": "Month-to-month"}
