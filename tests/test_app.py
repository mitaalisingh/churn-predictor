from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.assistant import LLMReply, ToolCall
from src.tools import Dispatcher

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def fake_search(query):
    return {"results": [{"document": "price_complaints", "passage": "Check the monthly charges first."}]}


class FakeClient:
    """Plays back scripted replies, so no network and no key are needed."""

    def __init__(self, script):
        self.script = list(script)

    def generate(self, history, system_prompt, declarations):
        return self.script.pop(0)


def make_app(bundle, client=None):
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.session_state["test_dispatcher"] = Dispatcher(bundle, fake_search)
    if client is not None:
        app.session_state["test_client"] = client
    return app


def page_text(app):
    """All the text the page shows, so tests can check that something is (or is not) on it."""
    parts = []
    for group in ("markdown", "caption", "text", "info", "warning", "error", "subheader", "title"):
        parts += [str(element.value) for element in getattr(app, group)]
        parts += [str(element.value) for element in getattr(app.sidebar, group)]
    parts += [f"{m.label} {m.value}" for m in app.metric]
    return "\n".join(parts)


def test_the_form_has_one_input_per_model_column(bundle):
    app = make_app(bundle).run()
    assert not app.exception
    names = [w.label for w in app.selectbox] + [w.label for w in app.number_input]
    assert sorted(names) == sorted(bundle["feature_columns"])
    assert app.selectbox[0].options == bundle["categorical_values"]["Contract"]


def test_without_a_key_the_switch_is_off_and_disabled_and_the_answer_is_flagged_fallback(bundle):
    app = make_app(bundle).run()
    switch = app.sidebar.toggle[0]
    assert switch.value is False
    assert switch.proto.disabled is True
    assert any("No Gemini key" in info.value for info in app.sidebar.info)

    app.button[0].click().run()
    assert not app.exception
    assert any("fallback" in warning.value for warning in app.warning)
    text = page_text(app)
    assert "Check the monthly charges first." in text          # quoted passage
    assert app.metric[0].label == "Risk level"                 # risk level is shown
    assert app.metric[0].value in ("HIGH", "LOW")
    assert not app.expander                                    # a fallback answer already quotes its passages


def test_with_a_client_the_switch_is_on_and_the_answer_cites_its_sources(bundle):
    script = [
        LLMReply(tool_calls=[ToolCall("search_playbook", {"query": "bill"}, id="1")]),
        LLMReply(text="Check the charges [price_complaints].", usage={"total": 12}),
    ]
    app = make_app(bundle, FakeClient(script)).run()
    switch = app.sidebar.toggle[0]
    assert switch.value is True
    assert switch.proto.disabled is False

    app.button[0].click().run()
    assert not app.exception
    assert not app.warning                                     # no fallback flag
    assert "Check the charges [price_complaints]." in page_text(app)
    assert [e.label for e in app.expander] == ["price_complaints"]


def test_turning_the_switch_off_falls_back_even_when_a_client_exists(bundle):
    app = make_app(bundle, FakeClient([])).run()
    app.sidebar.toggle[0].set_value(False).run()
    app.button[0].click().run()
    assert not app.exception
    assert any("fallback" in warning.value for warning in app.warning)


def test_the_api_key_is_never_shown(bundle, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET_TEST_VALUE_12345")
    app = make_app(bundle).run()
    app.button[0].click().run()
    assert "SECRET_TEST_VALUE_12345" not in page_text(app)
