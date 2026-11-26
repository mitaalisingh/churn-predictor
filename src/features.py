from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numeric_columns, categorical_columns):
    """Scale the numeric columns and one-hot encode the text columns.

    One-hot means each category (for example "Month-to-month") becomes its
    own 0/1 column. handle_unknown="ignore" avoids a crash if a new category
    shows up later.
    """
    return ColumnTransformer(
        [
            ("numbers", StandardScaler(), numeric_columns),
            ("categories", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ]
    )
