"""Database, API, pipeline and the Streamlit screen, on small test data."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import api
from leak_agent import llm, pipeline
from leak_agent.config import ROOT
from leak_agent.evaluate import evaluate
from leak_agent.pipeline import Dataset, run
from leak_agent.store import Store

SHOPS = ["S03 Kanpur", "S07 Kanpur"]


@pytest.fixture
def small(tmp_path, monkeypatch, raw):
    """Point the project at temporary files, so real data is never touched."""
    gone = raw["Party Name"].isin(SHOPS) & (raw["Date"] >= "2026-02-01")
    raw[~gone].to_csv(tmp_path / "sales.csv", index=False)
    pd.DataFrame({"party": [SHOPS[0]], "due_date": ["2026-01-10"], "amount": [50000]}).to_csv(
        tmp_path / "outstanding.csv", index=False)
    data = Dataset("Test data", tmp_path / "sales.csv", tmp_path / "outstanding.csv", "₹")
    monkeypatch.setitem(pipeline.DATASETS, "simulated", data)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setattr(llm, "service", lambda: None)
    return tmp_path


def test_rerun_keeps_decisions(small):
    store = Store()
    assert run("simulated", store).saved == {"new": 2, "updated": 0, "kept_decision": 0, "removed": 0}
    first = store.cases()[0]
    store.decide(first["id"], "approved", "My own words")
    assert run("simulated", store).saved == {"new": 0, "updated": 1, "kept_decision": 1, "removed": 0}
    assert store.case(first["id"])["final_message"] == "My own words"


def test_pending_cases_disappear_when_the_leak_does(small):
    store = Store()
    run("simulated", store)
    assert store.save("simulated", "2026-06-30", [])["removed"] == 2


def test_missing_key_falls_back_to_rules(small):
    result = run("simulated", None, use_ai=2)
    assert len(result.cases) == 2 and "GEMINI_API_KEY" in result.warnings[0]


def test_a_failing_api_falls_back_to_rules(small, monkeypatch):
    monkeypatch.setattr(llm, "service", lambda: "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def fail(*args, **kwargs):
        raise llm.requests.ConnectionError

    monkeypatch.setattr(llm.requests, "post", fail)
    result = run("simulated", None, use_ai=2)
    assert {c.written_by for c in result.cases} == {"rules"} and len(result.warnings) == 1


def test_api_flow(small):
    store = Store()
    api.app.dependency_overrides[api.get_store] = lambda: store
    try:
        client = TestClient(api.app)
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/runs", json={}).json()["leaks"] == 2
        case = client.get("/cases", params={"status": "pending"}).json()[0]
        url = f"/cases/{case['id']}/decision"
        assert client.post(url, json={"status": "approved", "message": "  "}).status_code == 422
        assert client.post(url, json={"status": "sent"}).status_code == 422
        done = client.post(url, json={"status": "approved"}).json()
        assert done["final_message"] == case["message_en"] and done["decided_at"]
        assert client.get("/cases/9999").status_code == 404
    finally:
        api.app.dependency_overrides.clear()


def test_screen_find_and_approve(small):
    import streamlit as st
    st.cache_resource.clear(), st.cache_data.clear()
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    next(b for b in app.button if b.label == "Find leaks").click().run()
    assert not app.exception
    assert app.metric[0].value == "2"
    next(b for b in app.button if b.label == "Approve").click().run()
    assert not app.exception
    assert app.metric[2].value == "1"
    assert len(Store().cases(status="approved")) == 1
    st.cache_resource.clear(), st.cache_data.clear()


def test_evaluate_reads_an_answer_file(small):
    # A made-up answer file. The real one stays closed.
    shops = [f"S{i:02d} Kanpur" for i in range(30)]
    truth = pd.DataFrame({"party": shops, "kind": ["stopped" if s in SHOPS else "none" for s in shops]})
    truth.to_csv(small / "answers.csv", index=False)
    text = evaluate(str(small / "answers.csv"), small / "sales.csv")
    assert "caught" in text and "2" in text


def test_only_the_evaluate_module_knows_the_answer_file():
    for path in (ROOT / "leak_agent").glob("*.py"):
        if path.name not in ("evaluate.py", "__main__.py"):
            assert "truth.csv" not in path.read_text(encoding="utf-8"), path.name
