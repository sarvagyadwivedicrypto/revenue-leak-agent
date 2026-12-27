"""Run the whole job: load, detect, investigate, draft, save."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import llm
from .config import DATA_DIR
from .data import load_outstanding, load_sales
from .detect import Analysis, analyse
from .investigate import Case, Checks, investigate
from .messages import draft
from .store import Store


@dataclass(frozen=True)
class Dataset:
    label: str
    sales: Path
    outstanding: Path | None
    currency: str


DATASETS = {
    "simulated": Dataset("Simulated electrical distributor", DATA_DIR / "sales.csv",
                         DATA_DIR / "outstanding.csv", "₹"),
    "uk_gifts": Dataset("Real UK gift wholesaler, 2010-11", DATA_DIR / "real_sales.csv", None, "£"),
}


@dataclass
class Result:
    analysis: Analysis
    outstanding: pd.DataFrame
    cases: list[Case]
    warnings: list[str]
    saved: dict | None = None


def analyse_dataset(name: str, as_of: str | None = None) -> tuple[Analysis, pd.DataFrame]:
    source = DATASETS[name]
    return analyse(load_sales(source.sales), as_of), load_outstanding(source.outstanding)


def run(name: str = "simulated", store: Store | None = None, use_ai: int = 0,
        as_of: str | None = None) -> Result:
    """use_ai: how many of the biggest leaks Gemini or Claude should investigate.

    The rest use the built-in rules, which keeps the cost under control.
    """
    analysis, outstanding = analyse_dataset(name, as_of)
    currency = DATASETS[name].currency
    service = llm.service() if use_ai else None
    warnings = []
    if use_ai and not service:
        warnings.append("No GEMINI_API_KEY or ANTHROPIC_API_KEY in .env, so the built-in rules "
                        "were used.")
    cases = []
    for finding in analysis.leaks:
        case = None
        if service and len(cases) < use_ai:
            try:
                case = llm.investigate_with_ai(Checks(analysis, outstanding, finding),
                                               llm.connect(service))
            except llm.ServiceError as error:  # wrong key, no credits, rate limit, no internet
                warnings.append(f"Stopped using {llm.LABELS[service]} and used the rules. {error}")
                service = None
            except llm.AgentError as error:
                warnings.append(f"{finding.party}: used the rules instead. {error}")
        if case is None:
            case = investigate(analysis, outstanding, finding, currency)
            case.message_en, case.message_hi = draft(case.cause, finding.lost_groups)
        cases.append(case)
    result = Result(analysis, outstanding, cases, warnings)
    if store is not None:
        result.saved = store.save(name, str(analysis.grid.as_of.date()), cases)
    return result
