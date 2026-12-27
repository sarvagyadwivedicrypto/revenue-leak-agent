"""HTTP API. Start with: uvicorn api:app

There is no login, so keep it on your own computer (127.0.0.1, the default).
"""

from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from leak_agent import __version__
from leak_agent.pipeline import run
from leak_agent.store import Store

app = FastAPI(title="Revenue Leak Agent", version=__version__)
DatasetName = Literal["simulated", "uk_gifts"]


@lru_cache
def get_store() -> Store:
    return Store()


class RunRequest(BaseModel):
    dataset: DatasetName = "simulated"
    use_ai: int = Field(0, ge=0, le=20, description="How many top leaks Gemini or Claude investigates")


class Decision(BaseModel):
    status: Literal["approved", "rejected", "pending"]
    message: str | None = Field(None, max_length=1000, description="Edited text, if changed")
    note: str | None = Field(None, max_length=1000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/runs")
def start_run(request: RunRequest, store: Store = Depends(get_store)) -> dict:
    """Find leaks and save them as cases waiting for approval."""
    result = run(request.dataset, store, request.use_ai)
    return {
        "as_of": str(result.analysis.grid.as_of.date()),
        "leaks": len(result.cases),
        "monthly_loss": round(sum(c.finding.monthly_loss for c in result.cases)),
        "saved": result.saved,
        "warnings": result.warnings,
    }


@app.get("/cases")
def list_cases(dataset: DatasetName | None = None,
               status: Literal["pending", "approved", "rejected"] | None = None,
               store: Store = Depends(get_store)) -> list[dict]:
    return store.cases(dataset, status)


@app.get("/cases/{case_id}")
def get_case(case_id: int, store: Store = Depends(get_store)) -> dict:
    try:
        return store.case(case_id)
    except KeyError as error:
        raise HTTPException(404, error.args[0]) from error


@app.post("/cases/{case_id}/decision")
def decide(case_id: int, decision: Decision, store: Store = Depends(get_store)) -> dict:
    """Approve, reject or reopen a case. This never sends the message."""
    try:
        return store.decide(case_id, decision.status, decision.message, decision.note)
    except KeyError as error:
        raise HTTPException(404, error.args[0]) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
