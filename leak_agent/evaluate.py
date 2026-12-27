"""Score the detector against an answer file.

This is the ONLY module that reads the answers, and nothing imports it except
the "evaluate" command. Detection must never see this file.
"""

import pandas as pd

from .config import DATA_DIR
from .data import load_sales
from .detect import detect
from .simulate import score

KINDS = {"none", "stopped", "shrinking", "lost_group", "temporary"}


def _find_columns(truth: pd.DataFrame) -> tuple[str, str]:
    """Find the shop and kind columns by what they are called or contain."""
    party = next((c for c in truth.columns if c.lower() in ("party", "party name", "shop")), None)
    kind = next((c for c in truth.columns if set(truth[c].dropna().astype(str)) <= KINDS
                 and truth[c].notna().any()), None)
    if party is None or kind is None:
        raise ValueError(f"Cannot find shop and kind columns in: {', '.join(truth.columns)}")
    return party, kind


def evaluate(truth_path: str, sales_path=DATA_DIR / "sales.csv") -> str:
    # keep_default_na=False, or pandas would read the word "none" style blanks as missing.
    raw = pd.read_csv(truth_path, keep_default_na=False)
    party, kind = _find_columns(raw)
    truth = pd.DataFrame({"party": raw[party].str.strip(), "kind": raw[kind].str.strip()})
    found = {f.party: f.kind for f in detect(load_sales(sales_path))}
    numbers = pd.Series(score(truth, found)).round(3).to_string()
    guess = truth["party"].map(found).fillna("missing")
    table = pd.crosstab(truth["kind"].rename("truth"), guess.rename("detector said"))
    return f"{numbers}\n\n{table.to_string()}"
