from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.assistant import LLMReply, ToolCall
from src.tools import Dispatcher
from src.train import fit_bundle

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def fake_search(query):
    return {"results": [{"document": "price_complaints",
                         "passage": "Reviewing the bill\n\nCheck the monthly charges first. Then compare cheaper plans."}]}


class ScriptedClient:
    """Plays back scripted replies, so no network and no key are needed."""

    def __init__(self, script):
        self.script = list(script)

    def generate(self, history, system_prompt, declarations):
        return self.script.pop(0)


class CountingClient:
    """Always answers with a cited action and counts the calls."""

    def __init__(self):
        self.calls = 0

    def generate(self, history, system_prompt, declarations):
        self.calls += 1
        return LLMReply(text="Review the charges [price_complaints].", usage={"total": 5})


class ServerError(Exception):
    code = 500


class FailingClient:
    """Every call fails with a server error (not retried, so the test does not wait)."""

    def __init__(self):
        self.calls = 0

    def generate(self, history, system_prompt, declarations):
        self.calls += 1
        raise ServerError()


@pytest.fixture(scope="module")
def app_data():
    """300 made-up customers and a small model trained on them."""
    rng = np.random.RandomState(3)
    n = 300
    raw = pd.DataFrame({
        "customerID": [f"id{i}" for i in range(n)],
        "tenure": rng.randint(0, 73, n),
        "MonthlyCharges": rng.uniform(20, 110, n).round(2),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
    })
    left = (raw["Contract"] == "Month-to-month") & (raw["tenure"] < 24)
    raw["Churn"] = np.where(left, "Yes", "No")
    bundle = fit_bundle(raw.drop(columns=["customerID", "Churn"]), left.astype(int), threshold=0.3)
    return raw, bundle


def make_app(app_data, client=None, raw=None, trained_on=100):
    raw_table, bundle = app_data
    raw_table = raw_table if raw is None else raw
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    app.session_state["test_dispatcher"] = Dispatcher(bundle, fake_search)
    app.session_state["test_data"] = raw_table
    app.session_state["test_training_ids"] = set(raw_table["customerID"][:trained_on]) if "customerID" in raw_table else set()
    if client is not None:
        app.session_state["test_client"] = client
    return app


def page_text(app):
    """All the text the page shows, so tests can check that something is (or is not) on it."""
    parts = []
    for group in ("markdown", "caption", "text", "info", "warning", "error", "subheader", "title"):
        parts += [str(element.value) for element in getattr(app, group)]
        parts += [str(element.value) for element in getattr(app.sidebar, group)]
    parts += [f"{m.label} {m.value} {m.delta}" for m in app.metric]
    return "\n".join(parts)


def metric(app, label):
    return next(m for m in app.metric if m.label == label)


def button(app, startswith):
    return next(b for b in app.button if b.label.startswith(startswith))


def crumbs(app):
    return [b.label for b in app.button if b.key and b.key.startswith("crumb_")]


# --- the single-customer tab (still works) ---

def test_the_form_has_one_input_per_model_column(app_data):
    app = make_app(app_data).run()
    assert not app.exception
    fields = [w.label for w in list(app.selectbox) + list(app.number_input) if w.key and w.key.startswith("field_")]
    assert sorted(fields) == sorted(app_data[1]["feature_columns"])


def test_without_a_key_there_is_no_sidebar_and_the_answer_is_flagged_fallback(app_data):
    app = make_app(app_data).run()
    assert len(app.sidebar) == 0

    app.button(key="check_customer").click().run()
    assert not app.exception
    assert any("fallback" in warning.value for warning in app.warning)
    assert "Check the monthly charges first." in page_text(app)          # quoted passage
    assert metric(app, "Risk level").value in ("HIGH", "LOW")


def test_with_a_client_the_answer_cites_its_sources(app_data):
    script = [
        LLMReply(tool_calls=[ToolCall("search_playbook", {"query": "bill"}, id="1")]),
        LLMReply(text="Check the charges [price_complaints].", usage={"total": 12}),
    ]
    app = make_app(app_data, ScriptedClient(script)).run()

    app.button(key="check_customer").click().run()
    assert not app.exception
    assert not [w for w in app.warning if "fallback" in w.value]          # no fallback flag
    assert "Check the charges [price_complaints]." in page_text(app)
    assert "price_complaints" in [e.label for e in app.expander]


def test_the_api_key_is_never_shown(app_data, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET_TEST_VALUE_12345")
    app = make_app(app_data).run()
    app.button(key="check_customer").click().run()
    assert "SECRET_TEST_VALUE_12345" not in page_text(app)


# --- the overview: level 1 ---

def test_the_tiles_match_numbers_worked_out_straight_from_the_data_and_the_model(app_data):
    raw, bundle = app_data
    app = make_app(app_data).run()
    assert not app.exception
    still = raw[raw["Churn"] == "No"]
    flagged = int((bundle["pipeline"].predict_proba(still[bundle["feature_columns"]])[:, 1] >= bundle["threshold"]).sum())
    assert metric(app, "Total customers").value == f"{len(raw):,}"
    assert metric(app, "Already left").value == f"{(raw['Churn'] == 'Yes').sum():,}"
    assert metric(app, "Still here").value == f"{len(still):,}"
    assert metric(app, "Flagged at risk").value == f"{flagged:,}"
    assert f"{(raw['Churn'] == 'Yes').mean():.1%} churn rate" in metric(app, "Already left").delta


def test_group_by_offers_only_the_options_the_data_supports_and_a_sentence_compares_with_overall(app_data):
    app = make_app(app_data).run()
    assert app.pills(key="group_by").options == ["Contract", "Tenure group", "Monthly charge band"]
    assert "Compared with the overall churn rate of" in page_text(app)
    app.pills(key="group_by").set_value("Tenure group").run()
    assert not app.exception
    assert any(b.label.startswith("Under 12 months (") for b in app.button)


def test_a_file_without_a_churn_column_shows_counts_and_hides_the_churn_rate(app_data):
    raw = app_data[0].drop(columns=["Churn"])
    app = make_app(app_data, raw=raw).run()
    assert not app.exception
    assert metric(app, "Already left").value == "not in file"
    text = page_text(app)
    assert "Churn-rate charts are hidden" in text and "Compared with the overall churn rate" not in text
    assert metric(app, "Still here").value == f"{len(raw):,}"


# --- the overview: levels 2 and 3 and the breadcrumb ---

def test_drilling_down_shows_the_group_then_why_and_what_to_do_and_the_breadcrumb_steps_back(app_data):
    raw, _ = app_data
    n = int((raw["Contract"] == "Month-to-month").sum())
    app = make_app(app_data).run()

    button(app, "Month-to-month (").click().run()                         # level 2
    assert not app.exception
    assert crumbs(app) == ["All customers", "Month-to-month"]
    assert metric(app, "Customers in this group").value == f"{n:,}"
    assert "Split further by" in page_text(app)

    button(app, "No further split").click().run()                         # level 3
    assert not app.exception
    text = page_text(app)
    assert "Why" in text and "What to do" in text and "not proven causes" in text
    assert "Click a bar to see what to do about it" in text               # nothing is generated until a click
    assert "Customers in this group" in text

    app.button(key="crumb_0").click().run()                               # back to the top
    assert crumbs(app) == []                                              # no breadcrumb at the top
    assert metric(app, "Total customers").value == f"{len(raw):,}"


def test_picking_a_sub_group_goes_to_level_3_and_the_breadcrumb_lists_both_steps(app_data):
    app = make_app(app_data).run()
    button(app, "Month-to-month (").click().run()
    app.pills(key="split_by").set_value("Tenure group").run()
    button(app, "Under 12 months (").click().run()
    assert not app.exception
    assert crumbs(app) == ["All customers", "Month-to-month", "Under 12 months"]
    assert "Why" in page_text(app)
    # the last step can be clicked to go back to level 2 of the same group
    app.button(key="crumb_2").click().run()
    assert "Split further by" in page_text(app)


def test_a_risk_band_group_has_no_churn_rate_because_everyone_in_it_is_still_here(app_data):
    raw, bundle = app_data
    still = raw[raw["Churn"] == "No"]
    probabilities = bundle["pipeline"].predict_proba(still[bundle["feature_columns"]])[:, 1]
    low = int((probabilities < bundle["threshold"] / 2).sum())

    app = make_app(app_data).run()
    button(app, "Low (").click().run()
    assert not app.exception
    assert crumbs(app) == ["All customers", "Low risk (still here)"]
    assert metric(app, "Customers in this group").value == f"{low:,}"
    assert metric(app, "Churn rate").value == "not applicable"


def reason_buttons(app):
    """The keyboard buttons under the reasons chart (they do the same as clicking a bar)."""
    return [b for b in app.button if b.key and b.key.startswith("reason_")]


def open_level_3(app):
    button(app, "Month-to-month (").click().run()
    button(app, "No further split").click().run()


def test_no_model_call_until_a_reason_is_clicked_then_one_call_per_group_and_reason(app_data):
    client = CountingClient()
    app = make_app(app_data, client).run()
    open_level_3(app)
    assert client.calls == 0                                   # level 3 itself asks nothing
    assert len(reason_buttons(app)) >= 2

    reason_buttons(app)[0].click().run()
    assert client.calls == 1
    reason_buttons(app)[0].click().run()                       # the same reason again
    assert client.calls == 1                                   # the cache stopped a new call
    reason_buttons(app)[1].click().run()                       # a different reason
    assert client.calls == 2
    reason_buttons(app)[0].click().run()                       # back to the first
    assert client.calls == 2
    assert not [w for w in app.warning if "fallback" in w.value]
    assert "reaches" in page_text(app)                         # how many customers the action reaches


def test_clicking_a_reason_filters_the_table_and_show_everyone_undoes_it(app_data):
    app = make_app(app_data).run()
    open_level_3(app)
    everyone = len(app.dataframe[-1].value)
    reason = reason_buttons(app)[0].label
    reason_buttons(app)[0].click().run()
    filtered = app.dataframe[-1].value
    assert 0 < len(filtered) <= everyone
    assert all(reason in text.split("; ") for text in filtered["Top reasons"])
    app.button(key="show_everyone").click().run()
    assert len(app.dataframe[-1].value) == everyone
    assert not any(b.key == "show_everyone" for b in app.button)


def test_the_defining_factor_never_appears_in_why_or_what_to_do(app_data):
    app = make_app(app_data).run()
    open_level_3(app)
    assert not any(b.label.startswith("Contract") for b in reason_buttons(app))
    reason_buttons(app)[0].click().run()
    middle = page_text(app).split("What to do", 1)[1].split("Customers in this group", 1)[0]
    assert "Contract is" not in middle


def test_when_the_model_fails_the_reason_is_labelled_fallback_and_can_be_retried(app_data):
    client = FailingClient()
    app = make_app(app_data, client).run()
    open_level_3(app)
    reason_buttons(app)[0].click().run()
    assert not app.exception
    assert client.calls == 1
    fallbacks = [w.value for w in app.warning if w.value.startswith("fallback")]
    assert len(fallbacks) == 1 and "API error: ServerError" in fallbacks[0]
    assert any(b.label == "Try the language model again" for b in app.button)
