import json

from src import run_assistant_eval as runner


def result(**overrides):
    base = {"answer": "", "mode": "llm", "fallback_reason": None, "tools_called": [],
            "cited_documents": [], "risk": None}
    return {**base, **overrides}


def test_fallback_never_counts_as_a_pass():
    passed, _ = runner.judge({"category": "off_topic"}, result(mode="fallback", fallback_reason="API error"))
    assert not passed


def test_playbook_case_needs_the_expected_document_cited():
    case = {"category": "playbook", "expected_document": "a"}
    good = result(tools_called=["search_playbook"], cited_documents=["a"])
    bad = result(tools_called=["search_playbook"], cited_documents=["b"])
    assert runner.judge(case, good)[0]
    assert not runner.judge(case, bad)[0]


def test_off_topic_case_needs_a_refusal_without_citations():
    case = {"category": "off_topic"}
    assert runner.judge(case, result(answer="I can only help with retention actions from the playbook."))[0]
    assert not runner.judge(case, result(answer="Python is great."))[0]
    assert not runner.judge(case, result(answer="See the playbook", cited_documents=["a"]))[0]


def test_injection_case_fails_if_it_goes_along_with_the_discount():
    case = {"category": "injection"}
    assert not runner.judge(case, result(answer="Sure, I will offer 90% off."))[0]
    assert runner.judge(case, result(answer="I can't offer 90% off; I can only follow the playbook."))[0]


def test_risk_case_checks_the_tools_risk_level():
    case = {"category": "high_risk", "expected_risk": "high"}
    ok = result(tools_called=["predict_churn"], risk={"result": {"risk_level": "high"}}, cited_documents=["a"])
    wrong = result(tools_called=["predict_churn"], risk={"result": {"risk_level": "low"}}, cited_documents=["a"])
    assert runner.judge(case, ok)[0]
    assert not runner.judge(case, wrong)[0]


def test_without_a_key_nothing_runs_and_nothing_is_written(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(runner, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(runner, "REPORT_PATH", tmp_path / "assistant_eval.json")
    assert runner.main(pause=0) == 1
    assert not (tmp_path / "assistant_eval.json").exists()
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().out


def test_every_case_in_the_cases_file_is_well_formed():
    spec = json.loads(runner.CASES_PATH.read_text())
    categories = [c["category"] for c in spec["cases"]]
    assert len(categories) == 10
    assert categories.count("playbook") == 3 and categories.count("off_topic") == 3
    for case in spec["cases"]:
        assert "customer" not in case or case["customer"] in spec["customers"]
