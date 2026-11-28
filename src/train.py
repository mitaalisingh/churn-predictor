"""Train the churn model and save it.

    python -m src.train

The model is trained on the training split only. The threshold is chosen on
the validation split. The test split is not used here.
"""
import joblib
from lightgbm import LGBMClassifier
from sklearn.pipeline import make_pipeline

from src.data import PROJECT_ROOT, clean, load_raw, split_data
from src.features import build_preprocessor
from src.metrics import best_f1_threshold, evaluate

MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"

MODEL_SETTINGS = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, random_state=42, verbose=-1)


def fit_bundle(X_train, y_train, threshold):
    """Fit the model and keep everything predict.py needs to check new customers."""
    numeric_columns = X_train.select_dtypes(include="number").columns.tolist()
    categorical_columns = X_train.select_dtypes(exclude="number").columns.tolist()

    pipeline = make_pipeline(
        build_preprocessor(numeric_columns, categorical_columns),
        LGBMClassifier(**MODEL_SETTINGS),
    )
    pipeline.fit(X_train, y_train)

    return {
        "pipeline": pipeline,
        "threshold": float(threshold),
        "feature_columns": X_train.columns.tolist(),
        # Allowed values, taken from the training data only.
        "numeric_ranges": {c: (float(X_train[c].min()), float(X_train[c].max())) for c in numeric_columns},
        "categorical_values": {c: sorted(X_train[c].unique().tolist()) for c in categorical_columns},
    }


def main():
    df = clean(load_raw())
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    first_fit = fit_bundle(X_train, y_train, threshold=0.5)
    val_proba = first_fit["pipeline"].predict_proba(X_val)[:, 1]
    threshold = best_f1_threshold(y_val, val_proba)

    bundle = fit_bundle(X_train, y_train, threshold)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    print("saved:", MODEL_PATH.relative_to(PROJECT_ROOT))
    print("threshold chosen on validation:", round(threshold, 2))
    print("validation scores:", {k: round(v, 3) for k, v in evaluate(y_val, val_proba, threshold).items()})


if __name__ == "__main__":
    main()
