import numpy as np
import pandas as pd
import pytest

from src import overview
from src.overview import (
    Step, apply_path, available_options, band_counts, breadcrumb, build_frame, check_file,
    customer_table, describe_group, factor_counts, filter_unseen, group_stats, group_summary,
    normalize, overall_churn_rate, pretty, rate_sentence, risk_band, still_here, tenure_group, tiles,
    count_text, factor_text, format_share, reason_comparison, reasons_sentence, with_reason,
)
from src.train import fit_bundle


def small_frame():
    """Eight made-up customers. Overall: 3 of 8 left (37.5%)."""
    rows = [
        # ID,  Contract,        left,  tenure, monthly, risk
        ("c1", "Month-to-month", True, 3, 80.0, 0.9),
        ("c2", "Month-to-month", True, 5, 70.0, 0.8),
        ("c3", "Month-to-month", False, 8, 75.0, 0.7),
        ("c4", "Month-to-month", False, 30, 60.0, 0.3),
        ("c5", "One year", False, 20, 55.0, 0.2),
        ("c6", "One year", True, 15, 50.0, 0.4),
        ("c7", "Two year", False, 60, 40.0, 0.05),
        ("c8", "Two year", False, 70, 45.0, 0.02),
    ]
    df = pd.DataFrame(rows, columns=["ID", "Contract", "left", "tenure", "MonthlyCharges", "risk"])
    df["Tenure group"] = tenure_group(df["tenure"])
    df["risk_band"] = [risk_band(p, 0.4) for p in df["risk"]]
    df.loc[df["left"], "risk_band"] = ""
    df["factor_texts"] = [["A"], ["A", "B"], ["A", "B"], ["B"], [], ["A"], [], []]
    # which model column each reason is about: "A" is about tenure, "B" about the monthly charge
    df["factor_columns"] = [[{"A": "tenure", "B": "MonthlyCharges"}[t] for t in texts] for texts in df["factor_texts"]]
    df["seen"] = [True, False, True, False, False, True, True, False]
    return df


# --- group counts and churn rates ---

def test_group_summary_counts_and_churn_rates():
    summary = group_summary(small_frame(), "Contract", has_churn=True).set_index("group")
    assert summary.loc["Month-to-month", ["customers", "left"]].tolist() == [4, 2]
    assert summary.loc["Month-to-month", "churn_rate"] == pytest.approx(0.5)
    assert summary.loc["One year", "churn_rate"] == pytest.approx(0.5)
    assert summary.loc["Two year", "churn_rate"] == pytest.approx(0.0)
    assert summary["customers"].sum() == 8


def test_overall_rate_and_the_sentence_that_compares_groups_with_it():
    frame = small_frame()
    overall = overall_churn_rate(frame)
    assert overall == pytest.approx(0.375)
    text = rate_sentence(group_summary(frame, "Contract", True), overall)
    assert "37.5%" in text
    assert "Month-to-month is 12.5 points above" in text
    assert "Two year is 37.5 points below" in text


def test_a_small_group_is_flagged_in_the_sentence():
    summary = group_summary(small_frame(), "Contract", True)
    assert "(only 2 customers)" in rate_sentence(summary, 0.375)


def test_without_a_churn_column_the_group_sizes_still_work_and_rates_are_missing():
    frame = small_frame().assign(left=False)
    summary = group_summary(frame, "Contract", has_churn=False)
    assert summary["churn_rate"].isna().all()
    assert summary.iloc[0]["group"] == "Month-to-month"  # biggest group first
    assert tiles(frame, 0.4, has_churn=False)["churn_rate"] is None


def test_tenure_groups_put_an_edge_value_in_the_higher_group():
    groups = tenure_group(pd.Series([0, 11, 12, 23, 24, 47, 48, 72])).astype(str).tolist()
    assert groups == ["Under 12 months", "Under 12 months", "12 to 24 months", "12 to 24 months",
                      "24 to 48 months", "24 to 48 months", "48 or more months", "48 or more months"]


# --- tiles and risk bands ---

def test_tiles_count_customers_who_are_still_here_and_flagged():
    t = tiles(small_frame(), threshold=0.4, has_churn=True)
    assert (t["total"], t["left"], t["still_here"]) == (8, 3, 5)
    assert t["churn_rate"] == pytest.approx(0.375)
    # still here with risk >= 0.4: c3 (0.7) only; c6 left, c4 is 0.3
    assert t["flagged"] == 1 and t["flagged_share"] == pytest.approx(1 / 5)


def test_risk_band_boundaries_exactly_on_the_edge():
    threshold = 0.4
    assert risk_band(0.0, threshold) == "low"
    assert risk_band(0.199999, threshold) == "low"
    assert risk_band(0.2, threshold) == "medium"      # exactly half the threshold
    assert risk_band(0.399999, threshold) == "medium"
    assert risk_band(0.4, threshold) == "high"        # exactly the threshold
    assert risk_band(1.0, threshold) == "high"


def test_band_counts_only_include_customers_still_here():
    counts = band_counts(small_frame()).set_index("group")["customers"]
    # still here: c3 0.7 high, c4 0.3 medium, c5 0.2 medium (exactly half), c7 low, c8 low
    assert counts.to_dict() == {"low": 2, "medium": 2, "high": 1}


# --- the drill-down path ---

def test_breadcrumb_and_path_filtering():
    frame = small_frame()
    path = [Step("group", "Contract", "Month-to-month"), Step("group", "Tenure group", "Under 12 months")]
    assert breadcrumb([]) == ["All customers"]
    assert breadcrumb(path) == ["All customers", "Month-to-month", "Under 12 months"]
    assert apply_path(frame, path)["ID"].tolist() == ["c1", "c2", "c3"]
    assert apply_path(frame, path[:1])["ID"].tolist() == ["c1", "c2", "c3", "c4"]


def test_a_risk_band_step_selects_only_customers_still_here_in_that_band():
    frame = small_frame()
    step = Step("risk", "", "medium")
    assert step.label() == "Medium risk (still here)"
    assert apply_path(frame, [step])["ID"].tolist() == ["c4", "c5"]


def test_sub_group_split_inside_a_selected_group():
    frame = small_frame()
    selected = apply_path(frame, [Step("group", "Contract", "Month-to-month")])
    split = group_summary(selected, "Tenure group", True).set_index("group")
    assert split.loc["Under 12 months", ["customers", "left"]].tolist() == [3, 2]
    assert split.loc["Under 12 months", "churn_rate"] == pytest.approx(2 / 3)
    assert split.loc["24 to 48 months", ["customers", "left"]].tolist() == [1, 0]
    assert list(split.index) == ["Under 12 months", "24 to 48 months"]  # natural order, empty groups dropped


def test_the_option_already_chosen_is_not_offered_again():
    options = available_options(small_frame(), exclude=["Contract"])
    assert "Contract" not in options and "Tenure group" in options


def test_group_stats_and_description():
    frame = small_frame()
    selected = apply_path(frame, [Step("group", "Contract", "Month-to-month")])
    stats = group_stats(selected, frame, has_churn=True)
    assert stats["customers"] == 4 and stats["share_of_all"] == pytest.approx(0.5)
    assert stats["points_vs_overall"] == pytest.approx(12.5)
    assert stats["avg_tenure"] == pytest.approx(11.5) and stats["avg_monthly"] == pytest.approx(71.25)
    text = describe_group(selected, frame, ["Contract"])
    assert "Contract is Month-to-month (100% of the group, 50% of all customers)" in text
    assert describe_group(frame.iloc[0:0], frame, ["Contract"]) == "No customers in this group."


# --- why: factor counts ---

def test_factor_counts_and_percentages_ordered_by_frequency():
    frame = small_frame()
    group = frame[frame["ID"].isin(["c1", "c2", "c3"])]  # texts: [A], [A, B], [A, B]
    counts = factor_counts(group)
    assert counts["factor"].tolist() == ["A", "B"]          # A is in 3 of 3, B in 2 of 3
    assert counts["customers"].tolist() == [3, 2]
    assert counts["share"].tolist() == pytest.approx([1.0, 2 / 3])
    assert (counts["group_size"] == 3).all()


def test_factors_with_the_same_count_are_ordered_alphabetically():
    frame = small_frame()
    group = frame[frame["ID"].isin(["c1", "c2", "c3", "c4"])]  # A in c1, c2, c3; B in c2, c3, c4
    counts = factor_counts(group)
    assert counts["factor"].tolist() == ["A", "B"]
    assert counts["customers"].tolist() == [3, 3]
    assert counts["share"].tolist() == pytest.approx([0.75, 0.75])


def test_a_group_with_no_factors_gives_an_empty_table_but_keeps_the_group_size():
    group = small_frame()[lambda f: f["ID"].isin(["c5", "c7", "c8"])]
    counts = factor_counts(group)
    assert counts.empty and list(counts.columns) == ["factor", "customers", "share", "group_size"]


def test_factor_counts_for_an_empty_group_do_not_divide_by_zero():
    assert factor_counts(small_frame().iloc[0:0]).empty


# --- unseen customers only ---

def test_unseen_filter_keeps_only_customers_outside_the_training_split():
    unseen = filter_unseen(small_frame())
    assert unseen["ID"].tolist() == ["c2", "c4", "c5", "c8"]
    assert not unseen["seen"].any()


# --- the table ---

def test_customer_table_is_sorted_by_risk_and_leaves_out_people_who_left_by_default():
    table = customer_table(small_frame())
    assert table["ID"].tolist() == ["c3", "c4", "c5", "c7", "c8"]
    assert table.loc[0, "Risk %"] == 70.0 and table.loc[0, "Top reasons"] == "A; B"
    everyone = customer_table(small_frame(), include_left=True)
    assert everyone["ID"].iloc[0] == "c1" and set(everyone["Status"]) == {"Already left", "Still here"}


# --- building the frame from a file with the saved model ---

@pytest.fixture(scope="module")
def model_and_raw():
    rng = np.random.RandomState(1)
    n = 300
    raw = pd.DataFrame({
        "customerID": [f"id{i}" for i in range(n)],
        "gender": rng.choice(["Female", "Male"], n),
        "SeniorCitizen": rng.randint(0, 2, n),
        "tenure": rng.randint(0, 73, n),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check"], n),
        "MonthlyCharges": rng.uniform(20, 110, n).round(2),
    })
    left = (raw["Contract"] == "Month-to-month") & (raw["tenure"] < 24)
    raw["Churn"] = np.where(left, "Yes", "No")
    features = raw.drop(columns=["customerID", "Churn"])
    bundle = fit_bundle(features, left.astype(int), threshold=0.4)
    return bundle, raw


def test_build_frame_scores_everyone_and_explains_in_plain_words(model_and_raw):
    bundle, raw = model_and_raw
    data = build_frame(normalize(raw), bundle, known_training_ids=set(raw["customerID"][:100]))
    frame = data.frame
    assert len(frame) == 300 and data.has_churn and data.can_tell_seen
    assert frame["risk"].between(0, 1).all()
    assert int(frame["seen"].sum()) == 100
    assert (frame.loc[frame["left"], "risk_band"] == "").all()
    assert all(len(texts) <= 3 for texts in frame["factor_texts"])
    sentences = {t for texts in frame["factor_texts"] for t in texts}
    assert any(t.startswith("Contract is") for t in sentences)
    assert not [t for t in sentences if "=" in t or "_" in t]      # no raw column names or values like "x = 5"


def test_without_a_churn_column_everyone_is_still_here_and_without_ids_seen_is_unknown(model_and_raw):
    bundle, raw = model_and_raw
    plain = raw.drop(columns=["Churn", "customerID"])
    data = build_frame(normalize(plain), bundle, known_training_ids=set(raw["customerID"]))
    assert not data.has_churn and not data.can_tell_seen
    assert not data.frame["left"].any()
    assert data.frame["ID"].iloc[0] == "0"


def test_a_bad_file_is_refused_with_a_clear_message(model_and_raw):
    bundle, raw = model_and_raw
    bad = raw.copy()
    bad.loc[0, "Contract"] = "Weekly"
    bad.loc[1, "Churn"] = "Maybe"
    problems = check_file(bundle, normalize(bad))
    assert any("Contract" in p for p in problems) and any("Churn" in p for p in problems)
    with pytest.raises(ValueError):
        build_frame(normalize(bad), bundle)


def test_blank_total_charges_become_zero_like_in_the_training_code():
    raw = pd.DataFrame({"TotalCharges": ["29.85", " ", "100"]})
    assert normalize(raw)["TotalCharges"].tolist() == [29.85, 0.0, 100.0]


def test_pretty_names():
    assert pretty("TechSupport") == "Tech support"
    assert pretty("StreamingTV") == "Streaming TV"
    assert pretty("tenure") == "Tenure"


def test_an_out_of_range_value_stops_an_upload_but_not_the_bundled_file(model_and_raw):
    bundle, raw = model_and_raw
    odd = raw.copy()
    odd.loc[0, "MonthlyCharges"] = 5.0   # below the range the model was trained on
    with pytest.raises(ValueError, match="MonthlyCharges"):
        build_frame(normalize(odd), bundle)                       # an upload: checked
    data = build_frame(normalize(odd), bundle, validate=False)    # the bundled file: trusted
    assert len(data.frame) == len(odd) and data.frame["risk"].between(0, 1).all()


def test_reasons_about_numbers_read_as_normal_sentences(model_and_raw):
    from src.overview import factor_text
    bundle, raw = model_and_raw
    row = raw.drop(columns=["customerID", "Churn"]).iloc[0].to_dict()
    means = {"tenure": 36.0, "MonthlyCharges": 65.0, "SeniorCitizen": 0.16}
    assert factor_text(bundle, {**row, "tenure": 5}, "tenure", means) == "Tenure is below average"
    assert factor_text(bundle, {**row, "MonthlyCharges": 100.0}, "MonthlyCharges", means) == "Monthly charges are above average"
    assert factor_text(bundle, {**row, "SeniorCitizen": 1}, "SeniorCitizen", means) == "Is a senior citizen"


# --- level 3: reasons in the group against everyone still here ---

MTM = [Step("group", "Contract", "Month-to-month")]


def comparison_for(path, frame=None):
    frame = small_frame() if frame is None else frame
    return reason_comparison(still_here(apply_path(frame, path)), still_here(frame), path)


def test_reasons_are_ordered_by_how_much_more_common_they_are_in_the_group_than_overall():
    table = comparison_for(MTM)
    # still here in the group: c3 (A, B) and c4 (B). Everyone still here: five customers, A in 1, B in 2.
    assert table["factor"].tolist() == ["B", "A"]
    assert table["gap"].round(2).tolist() == [0.6, 0.3]          # B: 100% - 40%, A: 50% - 20%


def test_the_ordering_follows_the_gap_not_the_group_share():
    frame = small_frame()
    # still here: c3, c4 (the group) and c5, c7, c8. "A" is everywhere; "B" only for c3.
    texts = {"c3": ["A", "B"], "c4": ["A"], "c5": ["A"], "c7": ["A"], "c8": ["A"]}
    frame["factor_texts"] = [texts.get(i, []) for i in frame["ID"]]
    frame["factor_columns"] = [[{"A": "tenure", "B": "MonthlyCharges"}[t] for t in x] for x in frame["factor_texts"]]
    table = comparison_for(MTM, frame).set_index("factor")
    assert table.loc["A", "share"] == 1.0 and table.loc["B", "share"] == 0.5      # A is more common in the group...
    assert table.index.tolist() == ["B", "A"]                                      # ...but B is more over-represented


def test_the_tooltip_texts_show_both_counts_and_percentages():
    row = comparison_for(MTM).iloc[0]
    assert row["group_text"] == "2 of 2 (100%)"
    assert row["overall_text"] == "2 of 5 (40%)"


def test_the_factor_that_defines_the_group_is_not_in_the_chart():
    frame = small_frame()
    frame["factor_texts"] = [t + ["Contract is Month-to-month"] if c == "Month-to-month" else t
                             for t, c in zip(frame["factor_texts"], frame["Contract"])]
    frame["factor_columns"] = [c + ["Contract"] if x == "Month-to-month" else c
                               for c, x in zip(frame["factor_columns"], frame["Contract"])]
    table = comparison_for(MTM, frame)
    assert "Contract is Month-to-month" not in table["factor"].tolist()
    assert table["factor"].tolist() == ["B", "A"]


def test_the_sentence_names_the_reasons_that_are_clearly_more_common():
    sentence = reasons_sentence(comparison_for(MTM), MTM)
    assert sentence.startswith("Clearly more common in this group")
    assert "B (100% against 40%)" in sentence and "A (50% against 20%)" in sentence


def test_the_sentence_says_little_difference_when_every_gap_is_under_five_points():
    frame = small_frame()
    path = [Step("group", "Gender", "Female")]
    # the whole data set is the group, so every gap is zero
    table = reason_comparison(still_here(frame), still_here(frame), path)
    assert (table["gap"].abs() < 0.05).all()
    assert reasons_sentence(table, path) == "Gender makes little difference here: the reasons look the same as for all customers."


def test_a_share_under_one_percent_is_written_with_its_count():
    assert format_share(0.003) == "<1%"
    assert count_text(3, 966) == "3 of 966 (<1%)"
    assert format_share(0.45) == "45%" and count_text(435, 966) == "435 of 966 (45%)"
    assert format_share(0.0) == "0%" and format_share(0.01) == "1%"


def test_with_reason_keeps_only_customers_who_have_that_reason():
    ids = with_reason(small_frame(), "A")["ID"].tolist()
    assert ids == ["c1", "c2", "c3", "c6"]


# --- readable reason wording ---

WORDING_BUNDLE = {
    "numeric_ranges": {"SeniorCitizen": (0.0, 1.0), "tenure": (0.0, 72.0)},
    "categorical_values": {"MultipleLines": ["No", "No phone service", "Yes"], "TechSupport": ["No", "No internet service", "Yes"],
                           "Contract": ["Month-to-month", "One year", "Two year"]},
}


def wording(feature, **customer):
    return factor_text(WORDING_BUNDLE, customer, feature, {"tenure": 32.0})


def test_not_no_and_not_yes_are_reworded_to_plain_phrases():
    assert wording("MultipleLines_No", MultipleLines="Yes") == "Has multiple lines"
    assert wording("TechSupport_Yes", TechSupport="No") == "Does not have tech support"
    assert wording("MultipleLines_No", MultipleLines="No phone service") == "Multiple lines is No phone service"


def test_a_senior_citizen_value_is_reworded():
    assert wording("SeniorCitizen", SeniorCitizen=1) == "Is a senior citizen"
    assert wording("SeniorCitizen", SeniorCitizen=0) == "Is not a senior citizen"


def test_other_wording_is_unchanged():
    assert wording("TechSupport_No", TechSupport="No") == "Tech support is No"
    assert wording("Contract_Two year", Contract="Month-to-month") == "Contract is not Two year"
    assert wording("tenure", tenure=5) == "Tenure is below average"
