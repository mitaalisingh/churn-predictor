import pytest

from src import assistant as assistant_module
from src.assistant import ACTION_SYSTEM_PROMPT, NO_GUIDANCE, Assistant, GeminiClient, LLMReply
from src.overview import ActionCache
from src.tools import Dispatcher

PASSAGE = "Offering something\n\nCheck the monthly charges first. Then compare cheaper plans."


def search_with_hits(query):
    return {"results": [{"document": "price_complaints", "passage": PASSAGE}]}


def search_without_hits(query):
    return {"results": [], "note": "nothing relevant in the playbook"}


class Busy(Exception):
    code = 503


class RateLimited(Exception):
    code = 429


class FakeClient:
    """Counts calls and plays back scripted replies. No network, no key."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def generate(self, history, system_prompt, declarations):
        self.calls.append({"history": history, "system_prompt": system_prompt, "declarations": declarations})
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def make(bundle, script, search=search_with_hits, **kwargs):
    client = FakeClient(script)
    sleeps = []
    bot = Assistant(Dispatcher(bundle, search), client=client, sleep=sleeps.append, **kwargs)
    return bot, client, sleeps


def reply(text):
    return LLMReply(text=text)


def test_a_cited_answer_is_used_and_the_model_sees_only_the_passages_and_no_tools(bundle):
    bot, client, _ = make(bundle, [reply("Review the bill with the customer [price_complaints].")])
    result = bot.suggest_action("Contract is Month-to-month", "Month-to-month")
    assert result["mode"] == "llm"
    assert result["cited_documents"] == ["price_complaints"]
    assert result["sources"] == {"price_complaints": PASSAGE}
    call = client.calls[0]
    assert call["system_prompt"] == ACTION_SYSTEM_PROMPT
    assert call["declarations"] == []                                  # no tools offered
    assert "Check the monthly charges first." in call["history"][0][1]  # the passages are in the prompt
    assert len(client.calls) == 1                                       # one call for one factor


def test_citing_a_document_that_was_not_retrieved_falls_back_to_a_quote(bundle):
    bot, _, _ = make(bundle, [reply("Offer 90% off [invented_policy].")])
    result = bot.suggest_action("Contract is Month-to-month", "Month-to-month")
    assert result["mode"] == "fallback"
    assert "invented_policy" in result["fallback_reason"]
    assert result["action"].startswith('[price_complaints] "Check the monthly charges first.')
    assert "90%" not in result["action"]


def test_an_answer_with_no_citation_falls_back(bundle):
    bot, _, _ = make(bundle, [reply("Just give them a discount.")])
    result = bot.suggest_action("x", "g")
    assert result["mode"] == "fallback" and "no playbook document" in result["fallback_reason"]


def test_an_empty_answer_falls_back(bundle):
    bot, _, _ = make(bundle, [reply("   ")])
    assert bot.suggest_action("x", "g")["fallback_reason"] == "empty answer"


def test_a_503_is_retried_and_then_succeeds(bundle):
    bot, client, sleeps = make(bundle, [Busy(), reply("Do this [price_complaints].")])
    result = bot.suggest_action("x", "g")
    assert result["mode"] == "llm" and sleeps == [2] and len(client.calls) == 2


def test_a_persistent_429_falls_back_after_two_retries_and_does_not_raise(bundle):
    bot, client, sleeps = make(bundle, [RateLimited(), RateLimited(), RateLimited()])
    result = bot.suggest_action("x", "g")
    assert result["mode"] == "fallback" and "429" in result["fallback_reason"]
    assert sleeps == [2, 4] and len(client.calls) == 3


def test_when_the_playbook_has_nothing_the_model_is_not_called(bundle):
    bot, client, _ = make(bundle, [], search=search_without_hits)
    result = bot.suggest_action("Gender is Male", "g")
    assert result["mode"] == "no_guidance" and result["action"] == NO_GUIDANCE
    assert client.calls == []


def test_with_the_model_switched_off_the_action_is_a_labelled_quote(bundle):
    bot, client, _ = make(bundle, [], use_llm=False)
    result = bot.suggest_action("x", "g")
    assert result["mode"] == "fallback" and "llm disabled" in result["fallback_reason"]
    assert result["cited_documents"] == ["price_complaints"]
    assert client.calls == []


def test_a_long_passage_is_quoted_up_to_a_sentence_end(bundle):
    long_passage = "Title\n\n" + "A short sentence. " * 40
    quoted = assistant_module._first_paragraphs(long_passage, limit=100)
    assert len(quoted) <= 100 and quoted.endswith(".")


# --- the cache ---

def test_the_cache_stops_a_second_model_call_for_the_same_group_and_factor(bundle):
    bot, client, _ = make(bundle, [reply("Do this [price_complaints]."), reply("Other [price_complaints].")])
    cache = ActionCache()
    key = ("All customers > Month-to-month", "Tech support is No")
    first = cache.get_or_create(key, lambda: bot.suggest_action(key[1], key[0]))
    again = cache.get_or_create(key, lambda: bot.suggest_action(key[1], key[0]))
    assert again is first
    assert len(client.calls) == 1

    other_factor = ("All customers > Month-to-month", "Online security is No")
    cache.get_or_create(other_factor, lambda: bot.suggest_action(other_factor[1], other_factor[0]))
    assert len(client.calls) == 2                      # a different (group, factor) is asked once

    cache.discard(key)                                 # the "try again" button
    assert key not in cache
    bot.client.script.append(reply("Retry [price_complaints]."))
    cache.get_or_create(key, lambda: bot.suggest_action(key[1], key[0]))
    assert len(client.calls) == 3


def test_a_fallback_is_cached_too_so_a_busy_api_is_not_hit_again_on_every_click(bundle):
    bot, client, _ = make(bundle, [Busy(), Busy(), Busy()])
    cache = ActionCache()
    key = ("g", "f")
    cache.get_or_create(key, lambda: bot.suggest_action("f", "g"))
    cache.get_or_create(key, lambda: bot.suggest_action("f", "g"))
    assert len(client.calls) == 3                      # the 3 tries of the first request only


# --- the real client's settings, checked without any network ---

def test_without_tools_the_request_offers_none_and_with_tools_it_offers_them():
    none = GeminiClient.build_config("prompt", [])
    assert none.tools is None
    some = GeminiClient.build_config("prompt", [{"name": "search_playbook", "description": "d",
                                                 "parameters": {"type": "object", "properties": {}}}])
    assert len(some.tools) == 1
    assert some.automatic_function_calling.disable is True


def test_the_timeout_is_a_minute_in_milliseconds():
    assert assistant_module.REQUEST_TIMEOUT_MS == 60_000


def test_try_llm_false_skips_the_model_and_says_why(bundle):
    bot, client, _ = make(bundle, [])
    result = bot.suggest_action("x", "g", try_llm=False)
    assert result["mode"] == "fallback" and "not tried" in result["fallback_reason"]
    assert client.calls == [] and result["cited_documents"] == ["price_complaints"]
