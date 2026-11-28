from src.tools import Dispatcher


def fake_search(query):
    return {"results": [{"document": "price_complaints", "passage": "Check the monthly charges."}]}


def make(bundle):
    return Dispatcher(bundle, fake_search)


def test_search_playbook_is_dispatched_with_its_argument(bundle):
    outcome = make(bundle).call("search_playbook", {"query": "bill too high"})
    assert outcome["result"]["results"][0]["document"] == "price_complaints"


def test_predict_churn_is_dispatched(bundle, customer):
    outcome = make(bundle).call("predict_churn", {"customer": customer})
    assert outcome["result"]["risk_level"] in ("high", "low")


def test_unknown_tool_is_rejected(bundle):
    outcome = make(bundle).call("delete_everything", {})
    assert "unknown tool" in outcome["error"]


def test_missing_and_extra_arguments_are_rejected(bundle):
    d = make(bundle)
    assert "missing argument" in d.call("search_playbook", {})["error"]
    assert "unknown argument" in d.call("search_playbook", {"query": "x", "limit": 5})["error"]


def test_wrong_argument_type_and_empty_query_are_rejected(bundle):
    d = make(bundle)
    assert "must be of type" in d.call("search_playbook", {"query": 42})["error"]
    assert "characters" in d.call("search_playbook", {"query": "   "})["error"]
    assert "characters" in d.call("search_playbook", {"query": "x" * 501})["error"]


def test_customer_validation_error_comes_back_as_a_tool_error(bundle, customer):
    outcome = make(bundle).call("predict_churn", {"customer": {**customer, "Contract": "Weekly"}})
    assert "not one of" in outcome["error"]


def test_the_tool_declarations_list_every_model_column(bundle):
    declaration = make(bundle).declarations[0]
    properties = declaration["parameters"]["properties"]["customer"]["properties"]
    assert set(properties) == set(bundle["feature_columns"])
    assert properties["Contract"]["enum"] == ["Month-to-month", "One year", "Two year"]
