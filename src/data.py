from pathlib import Path

import pandas as pd

# This file lives in src/, so the project folder is one level up.
# Building the path from __file__ means it works no matter where we run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"


def load_raw(path=DATA_PATH):
    """Read the raw Telco churn CSV into a DataFrame, with no cleaning."""
    return pd.read_csv(path)
