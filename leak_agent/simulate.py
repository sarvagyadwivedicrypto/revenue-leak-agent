"""Plant fake leaks in healthy shops, to measure the detector.

This lets us test without opening the answer file. We know what we planted,
so we can count what was caught, what was missed and what was a false alarm.
"""

import numpy as np
import pandas as pd

from .config import DEFAULTS, Settings
from .detect import LEAK_KINDS, detect

KINDS = ("stopped", "shrinking", "lost_group", "temporary")


def plant(sales: pd.DataFrame, seed: int, share: float = 0.4, healthy=None):
    """Return (changed sales, truth table). Only shops that look healthy are used."""
    rng = np.random.default_rng(seed)
    if healthy is None:
        healthy = [f.party for f in detect(sales) if f.kind == "none"]
    base = sales[sales["party"].isin(healthy)]
    end = base["date"].max()
    pieces, truth = [], []
    for party, rows in base.groupby("party", sort=True):
        kind = str(rng.choice(KINDS)) if rng.random() < share else "none"
        start, depth, group = pd.NaT, 0.0, ""
        if kind != "none":
            start = end - pd.Timedelta(days=int(rng.integers(60, 330)))
            after = rows["date"] > start
            if kind == "stopped":
                rows = rows[~after]
            elif kind == "lost_group":
                share_of = rows.groupby("group")["amount"].sum()
                share_of = share_of[share_of >= 0.1 * share_of.sum()]
                group = str(rng.choice(share_of.index))
                rows = rows[~(after & (rows["group"] == group))]
            elif kind == "temporary":
                back = start + pd.Timedelta(days=int(rng.integers(35, 75)))
                if back > end - pd.Timedelta(days=21):
                    back = end - pd.Timedelta(days=21)
                rows = rows[~(after & (rows["date"] < back))]
            else:
                depth = float(rng.uniform(0.3, 0.7))
                rows = rows.copy()
                # The drop builds up over eight weeks, as it does in real life.
                ramp = ((rows["date"] - start).dt.days / 56).clip(0, 1)
                keep = 1 - depth * ramp
                if rng.random() < 0.5:  # smaller bills
                    rows["amount"] = rows["amount"] * keep
                else:  # fewer bills
                    bills = rows["bill"].drop_duplicates()
                    luck = pd.Series(rng.random(len(bills)), index=bills)
                    rows = rows[rows["bill"].map(luck) < keep]
        pieces.append(rows)
        truth.append({"party": party, "kind": kind, "start": start, "depth": depth, "group": group})
    return pd.concat(pieces, ignore_index=True), pd.DataFrame(truth)


def score(truth: pd.DataFrame, predicted: dict[str, str]) -> dict:
    """Precision and recall for 'is it a leak', plus how often the type is right."""
    kinds = truth["party"].map(predicted).fillna("none")
    real, said = truth["kind"].isin(LEAK_KINDS), kinds.isin(LEAK_KINDS)
    hits = int((real & said).sum())
    result = {
        "shops": len(truth), "leaks": int(real.sum()), "caught": hits,
        "false_alarms": int((~real & said).sum()),
        "precision": hits / max(int(said.sum()), 1),
        "recall": hits / max(int(real.sum()), 1),
        "right_type": float((kinds == truth["kind"])[real & said].mean()) if hits else 0.0,
    }
    for kind in LEAK_KINDS:
        mine = truth["kind"] == kind
        result[f"recall_{kind}"] = float(said[mine].mean()) if mine.any() else float("nan")
    pauses = truth["kind"] == "temporary"
    result["pauses_wrongly_flagged"] = int(said[pauses].sum())
    return result


def benchmark(sales: pd.DataFrame, seeds=range(5), cfg: Settings = DEFAULTS) -> pd.DataFrame:
    healthy = [f.party for f in detect(sales, cfg=cfg) if f.kind == "none"]
    rows = []
    for seed in seeds:
        changed, truth = plant(sales, seed, healthy=healthy)
        found = {f.party: f.kind for f in detect(changed, cfg=cfg)}
        rows.append({"seed": seed, **score(truth, found)})
    return pd.DataFrame(rows).set_index("seed")
