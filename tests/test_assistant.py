import pytest

from src import assistant as assistant_module
from src.assistant import Assistant, LLMReply, ToolCall, check_citations
from src.tools import Dispatcher


def fake_search(query):
    return {"results": [{"document": "price_complaints", "passage": "Check the monthly charges first."}]}


class RateLimited(Exception):
    code = 429


class ServerDown(Exception):
    code = 500


class Unavailable(Exception):
    code = 503


class FakeClient:
    """Plays back a scripted list of replies (or errors). No network, no key."""

    def __init__(self, script):
        self.script = list(script)
        self.histories = []

    def generate(self, history, system_prompt, declarations):
        self.histories.append(list(history))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def search_call(query="bill too high"):
    return LLMReply(tool_calls=[ToolCall("search_playbook", {"query": query}, id="1")], usage={"total": 10})


def final(text):
    return LLMReply(text=text, usage={"prompt": 5, "output": 5, "total": 10})


def make(bundle, script, **kwargs):
    client = FakeClient(script)
    sleeps = []
    bot = Assistant(Dispatcher(bundle, fake_search), client=client, sleep=sleeps.append, **kwargs)
    return bot, client, sleeps


def test_search_then_final_answer_with_valid_citation(bundle):
    bot, client, _ = make(bundle, [search_call(), final("Check the charges [price_complaints].")])
    result = bot.ask("The bill is too high")
    assert result["mode"] == "llm"
    assert result["tools_called"] == ["search_playbook"]
    assert result["cited_documents"] == ["price_complaints"]
    assert result["rounds"] == 2
    assert result["tokens"]["total"] == 20
    assert result["cost_usd"] == 0.0
    # the second call must contain the tool result
    assert client.histories[1][-1][0] == "tool"


def test_citation_check_passes_and_fails_correctly():
    assert check_citations("See [a] and [b].", ["a", "b"]) == []
    assert check_citations("See [a] and [made_up_doc].", ["a"]) == ["made_up_doc"]
    assert check_citations("No citations here.", []) == []


def test_grouped_citations_are_checked_too():
    # Gemini sometimes writes [a, b] instead of [a] [b].
    assert check_citations("See [a, b].", ["a", "b"]) == []
    assert check_citations("See [a, made_up_doc].", ["a"]) == ["made_up_doc"]
    assert check_citations("See [a,b] and [c].", ["a"]) == ["b", "c"]


def test_answer_citing_an_unreturned_document_falls_back(bundle):
    bot, _, _ = make(bundle, [search_call(), final("Offer 90% off [invented_policy].")])
    result = bot.ask("The bill is too high")
    assert result["mode"] == "fallback"
    assert "invented_policy" in result["fallback_reason"]
    assert "Check the monthly charges first." in result["answer"]  # quoted from the playbook
    assert "90%" not in result["answer"]


def test_validation_error_is_passed_back_to_the_model(bundle, customer):
    bad = {**customer, "Contract": "Weekly"}
    script = [
        LLMReply(tool_calls=[ToolCall("predict_churn", {"customer": bad}, id="9")]),
        final("The customer data is invalid."),
    ]
    bot, client, _ = make(bundle, script)
    result = bot.ask("How risky is this customer?", customer=bad)
    sent_back = client.histories[1][-1][1][0][1]  # the result of the first tool call
    assert "not one of" in sent_back["error"]
    assert result["risk"]["error"]
    assert result["mode"] == "llm"


def test_unknown_tool_requested_by_the_model_is_rejected(bundle):
    script = [
        LLMReply(tool_calls=[ToolCall("send_email", {"to": "x"}, id="3")]),
        final("I cannot do that."),
    ]
    bot, client, _ = make(bundle, script)
    bot.ask("Email the customer")
    assert "unknown tool" in client.histories[1][-1][1][0][1]["error"]


def test_api_error_falls_back_to_quoted_passages(bundle):
    bot, _, _ = make(bundle, [ServerDown()])
    result = bot.ask("The bill is too high")
    assert result["mode"] == "fallback"
    assert "ServerDown" in result["fallback_reason"]
    assert "[price_complaints]" in result["answer"]


def test_rate_limit_is_retried_then_succeeds(bundle):
    script = [RateLimited(), final("Hello.")]
    bot, _, sleeps = make(bundle, script)
    result = bot.ask("Hi")
    assert result["mode"] == "llm"
    assert sleeps == [2]


def test_persistent_rate_limit_falls_back_after_two_retries(bundle):
    bot, client, sleeps = make(bundle, [RateLimited(), RateLimited(), RateLimited()])
    result = bot.ask("The bill is too high")
    assert result["mode"] == "fallback"
    assert "429" in result["fallback_reason"]
    assert sleeps == [2, 4]
    assert len(client.histories) == 3  # one try plus two retries


def test_503_is_retried_like_429_then_succeeds(bundle):
    bot, _, sleeps = make(bundle, [Unavailable(), Unavailable(), final("Hello.")])
    result = bot.ask("Hi")
    assert result["mode"] == "llm"
    assert sleeps == [2, 4]


def test_persistent_503_falls_back_after_two_retries(bundle):
    bot, client, sleeps = make(bundle, [Unavailable(), Unavailable(), Unavailable()])
    result = bot.ask("The bill is too high")
    assert result["mode"] == "fallback"
    assert "503" in result["fallback_reason"]
    assert sleeps == [2, 4]
    assert len(client.histories) == 3


def test_other_server_errors_are_not_retried(bundle):
    bot, client, sleeps = make(bundle, [ServerDown()])
    bot.ask("Hi")
    assert sleeps == [] and len(client.histories) == 1


def test_every_request_reports_time_per_stage(bundle, customer):
    script = [
        LLMReply(tool_calls=[ToolCall("predict_churn", {"customer": customer}, id="1")]),
        final("Done."),
    ]
    bot, _, _ = make(bundle, script)
    result = bot.ask("How risky?", customer=customer)
    stages = result["stage_seconds"]
    assert set(stages) == {"predict", "explain", "search", "rerank", "llm", "backoff", "total"}
    assert stages["predict"] > 0 and stages["explain"] > 0 and stages["llm"] >= 0
    assert stages["total"] >= stages["predict"] + stages["explain"]


def test_round_limit_stops_a_model_that_never_answers(bundle):
    script = [search_call() for _ in range(10)]
    bot, client, _ = make(bundle, script)
    result = bot.ask("The bill is too high")
    assert len(client.histories) == assistant_module.MAX_ROUNDS == 4
    assert result["mode"] == "fallback"
    assert "round limit" in result["fallback_reason"]


def test_use_llm_false_never_calls_the_model(bundle, customer):
    client = FakeClient([])
    bot = Assistant(Dispatcher(bundle, fake_search), client=client, use_llm=False)
    result = bot.ask("The bill is too high", customer=customer)
    assert client.histories == []
    assert result["mode"] == "fallback"
    assert "Churn risk level" in result["answer"]
    assert "[price_complaints]" in result["answer"]


def test_fallback_with_nothing_relevant_says_it_can_only_help_with_the_playbook(bundle):
    empty = Dispatcher(bundle, lambda q: {"results": [], "note": "nothing relevant in the playbook"})
    bot = Assistant(empty, client=None)
    result = bot.ask("What is the capital of France?")
    assert assistant_module.REFUSAL in result["answer"]


def test_gemini_history_conversion_keeps_the_models_own_message_and_call_ids():
    from google.genai import types

    model_message = types.Content(role="model", parts=[types.Part.from_text(text="calling a tool")])
    history = [
        ("user", "question"),
        ("model", LLMReply(raw=model_message)),
        ("tool", [(ToolCall("search_playbook", {"query": "q"}, id="abc"), {"result": {"results": []}})]),
    ]
    contents = assistant_module.GeminiClient.to_contents(history)
    assert contents[0].role == "user"
    assert contents[1] is model_message  # unchanged
    assert contents[2].role == "user"
    assert contents[2].parts[0].function_response.id == "abc"
    assert contents[2].parts[0].function_response.name == "search_playbook"


def test_gemini_client_refuses_to_start_without_a_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(assistant_module, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        assistant_module.GeminiClient()
