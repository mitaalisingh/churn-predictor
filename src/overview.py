"""Logic for the overview page: grouping, risk bands, factor counts and the action cache.

There is no Streamlit code here, so everything can be tested on its own.
Every number is computed from the data and the saved model, never typed in.
"""
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import ID_COLUMN, TARGET, clean, split_data
from src.predict import describe_factor, explain_batch, validate_dataframe

# What the user can group by: option name -> column in the frame.
GROUP_COLUMNS = {
    "Contract": "Contract",
    "Internet service": "InternetService",
    "Payment method": "PaymentMethod",
    "Tenure group": "Tenure group",
    "Monthly charge band": "Monthly charge band",
    "Senior citizen": "Senior citizen group",
    "Gender": "gender",
}
# The model column behind each option. A reason about this column is part of how the
# group was chosen, so level 3 leaves it out (for example, Contract for a Contract group).
GROUP_SOURCE = {
    "Contract": "Contract",
    "Internet service": "InternetService",
    "Payment method": "PaymentMethod",
    "Tenure group": "tenure",
    "Monthly charge band": "MonthlyCharges",
    "Senior citizen": "SeniorCitizen",
    "Gender": "gender",
}
TENURE_LABELS = ["Under 12 months", "12 to 24 months", "24 to 48 months", "48 or more months"]
TENURE_EDGES = [-np.inf, 12, 24, 48, np.inf]  # each group includes its lower edge: 12 is "12 to 24"
BAND_ORDER = ["low", "medium", "high"]
SMALL_GROUP = 30  # groups smaller than this get a warning in the summary sentence


# --- loading and checking a file ------------------------------------------------

def normalize(raw):
    """Tidy a raw table the same way src/data.py does, but keep customerID and Churn optional.

    TotalCharges blanks become 0.0 (those customers have tenure 0).
    """
    df = raw.copy()
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return df


def check_file(bundle, df):
    """Problems with a normalized table (empty list means it can be used)."""
    problems = validate_dataframe(bundle, df)
    if TARGET in df.columns:
        bad = df.loc[~df[TARGET].isin(["Yes", "No"]), TARGET]
        if len(bad):
            problems.append(f"{TARGET}: {len(bad)} rows are not Yes or No, for example {sorted(bad.astype(str).unique())[:5]}")
    return problems


def training_ids(raw_bundled):
    """customerIDs the saved model was trained on: the same split as src/train.py."""
    X_train, *_ = split_data(clean(raw_bundled))
    return set(raw_bundled.loc[X_train.index, ID_COLUMN])


@dataclass
class Dataset:
    frame: pd.DataFrame
    has_churn: bool        # False if the file has no Churn column
    can_tell_seen: bool    # True if we know which customers the model trained on
    threshold: float       # risk threshold saved with the model


def tenure_group(tenure):
    """Under 12, 12 to 24, 24 to 48, 48 or more months. A value on an edge goes to the higher group."""
    return pd.cut(tenure, TENURE_EDGES, labels=TENURE_LABELS, right=False)


def pretty(column):
    """TechSupport -> Tech support, StreamingTV -> Streaming TV."""
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", column).split()
    words = [words[0].capitalize()] + [w if w.isupper() else w.lower() for w in words[1:]]
    return " ".join(words)


def factor_source(bundle, feature_name):
    """The customer column a model column comes from (Contract_Two year -> Contract)."""
    if feature_name in bundle["numeric_ranges"]:
        return feature_name
    return next(c for c in bundle["categorical_values"] if feature_name.startswith(c + "_"))


# Plain phrases for yes/no columns: column -> (when the customer has it, when the customer does not)
YES_NO_PHRASES = {
    "SeniorCitizen": ("Is a senior citizen", "Is not a senior citizen"),
    "Partner": ("Has a partner", "Does not have a partner"),
    "Dependents": ("Has dependents", "Does not have dependents"),
    "PhoneService": ("Has phone service", "Does not have phone service"),
    "MultipleLines": ("Has multiple lines", "Does not have multiple lines"),
    "OnlineSecurity": ("Has online security", "Does not have online security"),
    "OnlineBackup": ("Has online backup", "Does not have online backup"),
    "DeviceProtection": ("Has device protection", "Does not have device protection"),
    "TechSupport": ("Has tech support", "Does not have tech support"),
    "StreamingTV": ("Streams TV", "Does not stream TV"),
    "StreamingMovies": ("Streams movies", "Does not stream movies"),
    "PaperlessBilling": ("Uses paperless billing", "Does not use paperless billing"),
}


def factor_text(bundle, row, feature_name, means):
    """A readable sentence for one risk-raising model column of one customer."""
    if feature_name in bundle["numeric_ranges"]:
        low, high = bundle["numeric_ranges"][feature_name]
        name = pretty(feature_name)
        if (low, high) == (0.0, 1.0):                       # a yes/no column stored as 0 and 1
            yes_phrase, no_phrase = YES_NO_PHRASES.get(feature_name, (f"{name} is Yes", f"{name} is No"))
            return yes_phrase if row[feature_name] == 1 else no_phrase
        side = "below" if row[feature_name] < means[feature_name] else "above"
        verb = "are" if name.endswith("s") else "is"        # "Monthly charges are", "Tenure is"
        return f"{name} {verb} {side} average"
    sentence = describe_factor(bundle, row, feature_name)
    column = next(c for c in bundle["categorical_values"] if feature_name.startswith(c + "_"))
    # "Multiple lines is not No" is hard to read: say "Has multiple lines" instead
    if column in YES_NO_PHRASES and sentence in (f"{column} is not No", f"{column} is not Yes"):
        yes_phrase, no_phrase = YES_NO_PHRASES[column]
        if sentence.endswith("not No") and row[column] == "Yes":
            return yes_phrase
        if sentence.endswith("not Yes") and row[column] == "No":
            return no_phrase
        return f"{pretty(column)} is {row[column]}"             # e.g. "No phone service"
    return sentence.replace(column, pretty(column), 1)


def build_frame(raw, bundle, known_training_ids=None, validate=True):
    """Score every customer with the saved model and add the columns the page needs.

    raw must already be normalized (see normalize). Uploaded files are checked
    strictly (validate=True). The bundled Telco file is not an upload: a few of its
    customers lie just outside the range of the training split alone, so the app
    builds it with validate=False.
    """
    df = raw.reset_index(drop=True).copy()
    if validate:
        problems = check_file(bundle, df)
        if problems:
            raise ValueError("; ".join(problems))

    has_churn = TARGET in df.columns
    df["ID"] = df[ID_COLUMN].astype(str) if ID_COLUMN in df.columns else df.index.astype(str)
    df["left"] = (df[TARGET] == "Yes") if has_churn else False

    # Group labels. Monthly charge bands are quarters of this file's own bills.
    if "tenure" in df.columns:
        df["Tenure group"] = tenure_group(df["tenure"])
    if "MonthlyCharges" in df.columns:
        edges = np.unique(df["MonthlyCharges"].quantile([0, 0.25, 0.5, 0.75, 1]).to_numpy())
        names = [f"${edges[i]:.0f} to ${edges[i + 1]:.0f}" for i in range(len(edges) - 1)]
        df["Monthly charge band"] = pd.cut(df["MonthlyCharges"], edges, labels=names, include_lowest=True)
    if "SeniorCitizen" in df.columns:
        df["Senior citizen group"] = np.where(df["SeniorCitizen"] == 1, "Senior citizen", "Not a senior citizen")

    # Risk and the reasons for it, from the saved model.
    probabilities, factors = explain_batch(bundle, df)
    df["risk"] = probabilities
    df["risk_band"] = [risk_band(p, bundle["threshold"]) for p in probabilities]
    df.loc[df["left"], "risk_band"] = ""  # bands are only for customers who are still here
    means = df[list(bundle["numeric_ranges"])].mean()
    rows = df[bundle["feature_columns"]].to_dict("records")
    df["factor_texts"] = [[factor_text(bundle, rows[i], name, means) for name, _ in f] for i, f in enumerate(factors)]
    df["factor_columns"] = [[factor_source(bundle, name) for name, _ in f] for f in factors]

    can_tell = known_training_ids is not None and ID_COLUMN in raw.columns and df["ID"].isin(known_training_ids).any()
    df["seen"] = df["ID"].isin(known_training_ids) if can_tell else False
    return Dataset(df, has_churn, bool(can_tell), bundle["threshold"])


def filter_unseen(frame):
    """Only customers outside the training split."""
    return frame[~frame["seen"]]


# --- risk bands and the top tiles -----------------------------------------------

def risk_band(probability, threshold):
    """low: below half the threshold; medium: from half the threshold up to the threshold; high: at or above it."""
    if probability >= threshold:
        return "high"
    if probability >= threshold / 2:
        return "medium"
    return "low"


def still_here(frame):
    return frame[~frame["left"]]


def tiles(frame, threshold, has_churn):
    """Numbers for the four tiles at the top of the overview."""
    total = len(frame)
    left = int(frame["left"].sum())
    here = still_here(frame)
    flagged = int((here["risk"] >= threshold).sum())
    return {
        "total": total,
        "left": left,
        "churn_rate": left / total if total and has_churn else None,
        "still_here": len(here),
        "flagged": flagged,
        "flagged_share": flagged / len(here) if len(here) else None,
    }


def band_counts(frame):
    """Customers still here in each risk band, in the order low, medium, high."""
    counts = still_here(frame)["risk_band"].value_counts()
    return pd.DataFrame({"group": BAND_ORDER, "customers": [int(counts.get(b, 0)) for b in BAND_ORDER]})


# --- groups, paths and the drill-down -------------------------------------------

@dataclass(frozen=True)
class Step:
    """One click on the way down: a group (option + value) or a risk band."""
    kind: str      # "group" or "risk"
    option: str    # group-by option for kind "group", empty for "risk"
    value: str     # the group label or the band name

    def label(self):
        return f"{self.value.capitalize()} risk (still here)" if self.kind == "risk" else self.value


def breadcrumb(path):
    return ["All customers"] + [step.label() for step in path]


def apply_path(frame, path):
    """The customers selected by the clicks so far."""
    for step in path:
        if step.kind == "risk":
            frame = still_here(frame)
            frame = frame[frame["risk_band"] == step.value]
        else:
            frame = frame[frame[GROUP_COLUMNS[step.option]].astype(str) == step.value]
    return frame


def available_options(frame, exclude=()):
    """Group-by options whose column exists and that are not already used."""
    return [o for o, c in GROUP_COLUMNS.items() if c in frame.columns and o not in exclude]


def overall_churn_rate(frame):
    return float(frame["left"].mean()) if len(frame) else float("nan")


def group_summary(frame, option, has_churn):
    """One row per group: customers, how many left, churn rate (NaN without a Churn column).

    Natural orders (tenure, charge bands) are kept; other groups go from highest churn rate down.
    """
    column = GROUP_COLUMNS[option]
    labels = frame[column]
    grouped = frame.groupby(labels, observed=True)["left"].agg(["size", "sum"])
    out = pd.DataFrame({
        "group": grouped.index.astype(str),
        "customers": grouped["size"].to_numpy(),
        "left": grouped["sum"].astype(int).to_numpy(),
    })
    out["churn_rate"] = out["left"] / out["customers"] if has_churn else np.nan
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        out = out.sort_values("churn_rate" if has_churn else "customers", ascending=False, ignore_index=True, kind="stable")
    return out


def rate_sentence(summary, overall):
    """One plain sentence on which groups are above or below the overall churn rate."""
    parts = []
    for row in summary.sort_values("churn_rate", ascending=False).itertuples():
        diff = (row.churn_rate - overall) * 100
        word = "above" if diff > 0 else "below"
        small = f" (only {row.customers} customers)" if row.customers < SMALL_GROUP else ""
        parts.append(f"{row.group} is {abs(diff):.1f} points {word}{small}")
    return f"Compared with the overall churn rate of {overall:.1%}: " + "; ".join(parts) + "."


def group_stats(selected, everyone, has_churn):
    """Numbers for the level 2 header."""
    count = len(selected)
    rate = float(selected["left"].mean()) if count and has_churn else None
    overall = overall_churn_rate(everyone) if has_churn else None
    return {
        "customers": count,
        "share_of_all": count / len(everyone) if len(everyone) else None,
        "churn_rate": rate,
        "overall_rate": overall,
        "points_vs_overall": (rate - overall) * 100 if rate is not None else None,
        "avg_tenure": float(selected["tenure"].mean()) if count and "tenure" in selected else None,
        "avg_monthly": float(selected["MonthlyCharges"].mean()) if count and "MonthlyCharges" in selected else None,
    }


def describe_group(selected, everyone, categorical_columns, top=3):
    """Who is in the group: the values it has much more often than all customers do."""
    if selected.empty:
        return "No customers in this group."
    lifts = []
    for column in categorical_columns:
        in_group = selected[column].value_counts(normalize=True)
        overall = everyone[column].value_counts(normalize=True)
        for value, share in in_group.items():
            lifts.append((share - overall.get(value, 0.0), pretty(column), value, share, overall.get(value, 0.0)))
    lifts = [item for item in sorted(lifts, reverse=True) if item[0] > 0.05][:top]
    if not lifts:
        return "This group looks much like all customers."
    bits = [f"{col} is {value} ({share:.0%} of the group, {overall:.0%} of all customers)" for _, col, value, share, overall in lifts]
    return "Compared with all customers, this group is more likely to have: " + "; ".join(bits) + "."


def hidden_columns(path):
    """Model columns the user already chose in the drill-down. Their reasons are not shown again."""
    return {GROUP_SOURCE[step.option] for step in path if step.kind == "group"}


def factor_counts(selected_still_here, hidden=()):
    """How often each reason appears among the selected customers who are still here.

    Reasons about a column in `hidden` are left out. The group size stays the full group.
    """
    total = len(selected_still_here)
    counter = Counter()
    if total:
        for texts, columns in zip(selected_still_here["factor_texts"], selected_still_here.get("factor_columns", [[]] * total)):
            for text, column in zip(texts, columns if hidden else [None] * len(texts)):
                if column not in hidden:
                    counter[text] += 1
    rows = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    return pd.DataFrame({
        "factor": [f for f, _ in rows],
        "customers": [c for _, c in rows],
        "share": [c / total for _, c in rows],
        "group_size": total,
    }, columns=["factor", "customers", "share", "group_size"])


def why_and_note(selected_still_here, path):
    """The reasons to show for the group, and a one-line note when there is nothing to show."""
    counts = factor_counts(selected_still_here, hidden_columns(path))
    if not counts.empty:
        return counts, None
    if factor_counts(selected_still_here).empty:
        return counts, "None of the customers still here has a risk-raising reason."
    return counts, "Every reason the model gives for these customers is part of how the group was chosen, so there is nothing more to show."


GAP_CLEAR = 0.05   # a reason is "clearly more common" in the group when it is 5 points above the overall share


def format_share(share):
    """A percentage for people. A share above zero but under 1% is written <1%, never 0%."""
    return "<1%" if 0 < share < 0.01 else f"{share:.0%}"


def count_text(customers, total):
    """For example '430 of 966 (45%)'."""
    return f"{customers:,} of {total:,} ({format_share(customers / total if total else 0)})"


def reason_comparison(group_here, everyone_here, path):
    """Each reason's share in the group next to its share among all customers still here.

    The reason that defines the group is left out (see hidden_columns). Rows are ordered by
    how much more common the reason is in the group than overall, most over-represented first.
    """
    in_group = factor_counts(group_here, hidden_columns(path))
    overall = factor_counts(everyone_here).set_index("factor")
    table = in_group.copy()
    table["overall_customers"] = table["factor"].map(overall["customers"]).fillna(0).astype(int)
    table["overall_size"] = len(everyone_here)
    table["overall_share"] = table["overall_customers"] / table["overall_size"] if len(everyone_here) else 0.0
    table["gap"] = table["share"] - table["overall_share"]
    table["group_text"] = [count_text(c, n) for c, n in zip(table["customers"], table["group_size"])]
    table["overall_text"] = [count_text(c, n) for c, n in zip(table["overall_customers"], table["overall_size"])]
    return table.sort_values(["gap", "factor"], ascending=[False, True]).reset_index(drop=True)


def reasons_sentence(comparison, path):
    """One plain sentence above the chart: which reasons are clearly more common here than overall."""
    clear = comparison[comparison["gap"] >= GAP_CLEAR]
    if clear.empty:
        options = [step.option for step in path if step.kind == "group"]
        if not options:
            return "Being in this group makes little difference here: the reasons look the same as for all customers."
        names = options[0] if len(options) == 1 else ", ".join(options[:-1]) + " and " + options[-1]
        verb = "makes" if len(options) == 1 else "make"
        return f"{names} {verb} little difference here: the reasons look the same as for all customers."
    parts = [f"{r.factor} ({format_share(r.share)} against {format_share(r.overall_share)})" for r in clear.head(3).itertuples()]
    return "Clearly more common in this group than among all customers still here: " + "; ".join(parts) + "."


def with_reason(selected, reason):
    """Only the customers who have this reason among their top reasons."""
    return selected[[reason in texts for texts in selected["factor_texts"]]]


def customer_table(selected, include_left=False):
    """ID, risk percentage and top reasons, riskiest first."""
    rows = selected if include_left else still_here(selected)
    table = pd.DataFrame({
        "ID": rows["ID"],
        "Risk %": (rows["risk"] * 100).round(1),
        "Top reasons": rows["factor_texts"].map("; ".join),
    })
    if include_left:
        table["Status"] = np.where(rows["left"], "Already left", "Still here")
    return table.sort_values("Risk %", ascending=False).reset_index(drop=True)


class ActionCache:
    """Remembers one result per key, so the same (group, factor) is never asked twice."""

    def __init__(self):
        self._items = {}

    def get_or_create(self, key, create):
        if key not in self._items:
            self._items[key] = create()
        return self._items[key]

    def get(self, key):
        return self._items[key]

    def discard(self, key):
        self._items.pop(key, None)

    def __contains__(self, key):
        return key in self._items
