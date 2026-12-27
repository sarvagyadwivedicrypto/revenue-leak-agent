"""Investigation, messages and the AI loop (with fake Gemini and Claude services)."""

import copy
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from leak_agent import llm
from leak_agent.detect import analyse
from leak_agent.investigate import CAUSES, Checks, investigate, money
from leak_agent.messages import TEMPLATES, draft, problems

SHOP = "S03 Kanpur"


@pytest.fixture
def stopped(sales):
    analysis = analyse(sales[(sales.party != SHOP) | (sales.date < "2026-02-01")])
    return analysis, analysis.get(SHOP)


def overdue(party=SHOP, due="2026-01-10"):
    return pd.DataFrame({"party": [party], "due_date": pd.to_datetime([due]), "amount": [50000.0]})


def test_overdue_bill_near_the_start_is_the_lead(stopped):
    case = investigate(stopped[0], overdue(), stopped[1])
    assert (case.cause, case.confidence) == ("payment", "medium")
    assert "₹50,000 overdue" in case.summary


@pytest.mark.parametrize("bills", [overdue(party="S04 Kanpur"), overdue(due="2024-12-01")])
def test_unrelated_overdue_bills_are_not_blamed(stopped, bills):
    assert investigate(stopped[0], bills, stopped[1]).cause == "unknown"


def test_bills_due_in_the_future_are_not_overdue(stopped):
    checks = Checks(stopped[0], overdue(due="2026-12-01"), stopped[1])
    assert checks.overdue_bills()["overdue_bills"] == []


def test_every_cause_has_safe_messages():
    assert set(TEMPLATES) == set(CAUSES)
    for cause in CAUSES:
        for message in draft(cause, ["Wires", "Fans"]):
            assert problems(message) == []
            assert "{groups}" not in message


def test_money_uses_indian_commas():
    assert [money(x) for x in (0, 999, 1234567, -45000)] == ["₹0", "₹999", "₹12,34,567", "-₹45,000"]
    assert money(1234567, "£") == "£1,234,567"


# ---- AI loop, run against a fake version of each service ----

GOOD = {"cause": "payment", "confidence": "medium", "summary": "It has an overdue bill of 50,000.",
        "question": "Is the bill disputed?", "message_en": "Hello {shop}, can we talk?",
        "message_hi": "Namaste {shop}, baat kar sakte hain?"}


def claude_reply(turn, calls):
    return {"stop_reason": "tool_use" if calls else "end_turn", "content": [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        *({"type": "tool_use", "id": f"t{turn}{i}", "name": n, "input": x}
          for i, (n, x) in enumerate(calls)),
    ]}


def gemini_reply(turn, calls):
    return {"id": f"int_{turn}", "status": "requires_action" if calls else "completed", "steps": [
        {"type": "user_input", "status": "done", "content": [{"type": "text", "text": "echo"}]},
        {"type": "thought", "signature": "sig"},
        *({"type": "function_call", "id": f"t{turn}{i}", "name": n, "arguments": x}
          for i, (n, x) in enumerate(calls)),
    ]}


REPLIES = {"claude": claude_reply, "gemini": gemini_reply}


@pytest.fixture(params=["claude", "gemini"])
def ai(request, monkeypatch, stopped):
    """Returns play(turn, turn, ...) -> (requests sent, function that runs the agent)."""
    name = request.param
    monkeypatch.setenv(llm.SERVICES[name][1], "test-key")

    def play(*turns):
        turns, sent = list(turns), []

        def post(url, json=None, headers=None, timeout=None):
            assert "test-key" in headers.values()
            sent.append(copy.deepcopy(json))
            body = REPLIES[name](len(sent), turns.pop(0))
            return SimpleNamespace(status_code=200, json=lambda: body)

        monkeypatch.setattr(llm.requests, "post", post)
        checks = Checks(stopped[0], overdue(), stopped[1])
        return sent, lambda: llm.investigate_with_ai(checks, llm.connect(name))

    play.name = name
    return play


def test_report_is_used(ai):
    _, go = ai([("leak_facts", {}), ("overdue_bills", {})], [("save_report", GOOD)])
    case = go()
    assert (case.cause, case.written_by) == ("payment", ai.name)
    assert case.message_en == GOOD["message_en"]
    assert set(case.evidence) == {"leak_facts", "overdue_bills"}


def test_history_is_sent_back_correctly(ai):
    sent, go = ai([("leak_facts", {}), ("overdue_bills", {})], [("save_report", GOOD)])
    go()
    if ai.name == "claude":
        _, reply, results = sent[1]["messages"]
        assert reply["content"] == claude_reply(1, [("leak_facts", {}), ("overdue_bills", {})])["content"]
        assert [r["tool_use_id"] for r in results["content"]] == ["t10", "t11"]
    else:
        steps = sent[1]["input"]
        assert [s["type"] for s in steps] == ["user_input", "thought", "function_call",
                                             "function_call", "function_result", "function_result"]
        assert [s["call_id"] for s in steps[4:]] == ["t10", "t11"]
        assert steps[1]["signature"] == "sig"
        assert all(body["store"] is False for body in sent)


def test_shop_name_is_never_sent(ai):
    sent, go = ai([(name, {}) for name in Checks.ALL], [("save_report", GOOD)])
    go()
    assert "S03" not in json.dumps(sent)


@pytest.mark.parametrize("bad, reason", [
    ({**GOOD, "summary": "It owes 99,999."}, "99999"),
    ({"cause": "payment"}, "exactly these fields"),
])
def test_bad_reports_are_sent_back(ai, bad, reason):
    sent, go = ai([("overdue_bills", {})], [("save_report", bad)], [("save_report", GOOD)])
    assert go().summary == GOOD["summary"]
    assert reason in json.dumps(sent[2])


def test_unknown_tools_do_not_crash(ai):
    sent, go = ai([("send_message", {}), ("overdue_bills", {})], [("save_report", GOOD)])
    assert go().written_by == ai.name
    assert "Unknown check" in json.dumps(sent[1])


def test_no_report_is_an_error(ai):
    _, go = ai([])
    with pytest.raises(llm.AgentError, match="without a report"):
        go()


@pytest.mark.parametrize("in_a_list", [False, True])  # Google sends both forms
def test_service_errors_are_explained_without_the_key(ai, monkeypatch, in_a_list):
    _, go = ai()
    body = {"error": {"code": "authentication", "message": "Bad key test-key"}}
    body = [body] if in_a_list else body
    monkeypatch.setattr(llm.requests, "post",
                        lambda *a, **k: SimpleNamespace(status_code=401, json=lambda: body))
    with pytest.raises(llm.ServiceError, match="401: Bad key") as error:
        go()
    assert "test-key" not in str(error.value)


@pytest.mark.parametrize("busy_times, works", [(2, True), (99, False)])
def test_a_busy_service_is_tried_again(ai, monkeypatch, busy_times, works):
    _, go = ai([("overdue_bills", {})], [("save_report", GOOD)])
    real, tries, waits = llm.requests.post, [], []

    def post(*args, **kwargs):
        tries.append(1)
        if len(tries) <= busy_times:
            return SimpleNamespace(status_code=503, json=lambda: {"error": {"message": "busy"}})
        return real(*args, **kwargs)

    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    if works:
        assert go().written_by == ai.name
        assert waits == [3, 10]
    else:
        with pytest.raises(llm.ServiceError, match="503: busy"):
            go()
        assert len(tries) == 4


@pytest.mark.parametrize("env, expected", [
    ({}, None),
    ({"GEMINI_API_KEY": "g"}, "gemini"),
    ({"ANTHROPIC_API_KEY": "a"}, "claude"),
    ({"ANTHROPIC_API_KEY": "a", "GEMINI_API_KEY": "g", "AI_PROVIDER": "gemini"}, "gemini"),
])
def test_service_choice(monkeypatch, env, expected):
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)
    for name in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "AI_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert llm.service() == expected


@pytest.mark.parametrize("text", ["Hello, can we talk?", "Hi {shop}, get 10% off",
                                  "Hi {shop}, see www.example.com"])
def test_unsafe_messages_are_refused(text):
    evidence = {"overdue_bills": {"amount": 50000}}
    assert llm.check_report(GOOD, evidence) == []
    assert llm.check_report({**GOOD, "message_en": text}, evidence)
