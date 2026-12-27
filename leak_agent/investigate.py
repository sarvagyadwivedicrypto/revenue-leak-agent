"""Look for the likely reason behind a leak.

Each check answers one question and returns plain facts. The same checks are
used by the built-in rules below and offered as tools to an AI model in llm.py.

Sales data shows WHAT changed. It cannot prove WHY, so every cause here is a
lead for the salesman to confirm, never a fact to state to the shop.
"""

from dataclasses import dataclass, field

import pandas as pd

from .data import city_of
from .detect import Analysis, Finding

CAUSES = {
    "payment": "An overdue bill may be holding back new orders",
    "area": "Several shops in the same city are leaking, so it may be an area problem",
    "competitor_group": "It may be buying this product group from someone else",
    "smaller_bills": "It still visits but buys less, so it may be splitting orders with another supplier",
    "fewer_visits": "It orders less often, so visits or deliveries may have changed",
    "unknown": "The sales data gives no clear reason",
}
SHORT_CAUSES = {
    "payment": "Overdue bill",
    "area": "Area problem",
    "competitor_group": "Buys this product elsewhere",
    "smaller_bills": "Splitting orders",
    "fewer_visits": "Ordering less often",
    "unknown": "Not clear",
}

QUESTIONS = {
    "payment": "Is there a problem with the pending bill, such as a dispute, a return or a cash shortage?",
    "area": "Has a new supplier started in this area, or have our visits or deliveries changed?",
    "competitor_group": "Where do they buy this product group now, and is it price, credit or stock?",
    "smaller_bills": "Are they buying part of their order elsewhere, and what made them start?",
    "fewer_visits": "Are our visits and deliveries still on time for them?",
    "unknown": "Is the shop still open, and who do they buy from now?",
}


@dataclass
class Case:
    finding: Finding
    evidence: dict[str, dict]
    cause: str
    confidence: str  # "medium" or "low". Sales data alone never earns "high".
    summary: str
    question: str
    message_en: str = ""
    message_hi: str = ""
    written_by: str = "rules"
    notes: list[str] = field(default_factory=list)


class Checks:
    """The questions we can ask the data about one shop."""

    def __init__(self, analysis: Analysis, outstanding: pd.DataFrame, finding: Finding):
        self.analysis, self.outstanding, self.finding = analysis, outstanding, finding

    def leak_facts(self) -> dict:
        """What was found: type, start date, and money before and now."""
        f = self.finding
        return {
            "type": f.kind,
            "started_about": str(f.started.date()),
            "normal_per_month": round(f.normal_monthly),
            "now_per_month": round(f.recent_monthly),
            "loss_per_month": round(f.monthly_loss),
            "days_since_last_bill": f.days_silent,
            "usual_days_between_bills": f.usual_gap_days,
            "dropped_groups": f.lost_groups,
        }

    def overdue_bills(self) -> dict:
        """Unpaid bills past their due date, and how close they are to the leak start."""
        f, as_of = self.finding, self.analysis.grid.as_of
        mine = self.outstanding[
            (self.outstanding["party"] == f.party) & (self.outstanding["due_date"] <= as_of)
        ]
        bills = [
            {
                "due_date": str(row.due_date.date()),
                "amount": round(row.amount),
                "days_overdue": (as_of - row.due_date).days,
                "days_from_due_date_to_leak": (f.started - row.due_date).days,
            }
            for row in mine.itertuples()
        ]
        near = any(-30 <= b["days_from_due_date_to_leak"] <= 150 for b in bills)
        return {"overdue_bills": bills, "due_near_leak_start": near}

    def group_changes(self) -> dict:
        """Each product group since the leak began, against what the season predicts."""
        table = self.analysis.by_group(self.finding)
        return {
            "groups": [
                {
                    "group": r.group,
                    "expected_per_month": round(r.expected),
                    "actual_per_month": round(r.actual),
                    "change_pct": round(100 * (r.actual / r.expected - 1)),
                }
                for r in table.itertuples()
            ]
        }

    def order_pattern(self) -> dict:
        """Is the fall in the size of bills, in how often it orders, or both?"""
        x = self.finding.features
        if self.finding.kind == "stopped":
            return {"note": "No bills at all since the leak began", "earlier_pauses": x["n_pauses"]}
        return {
            "bill_size_change_pct": round(-100 * x["size_drop"]),
            "order_count_change_pct": round(-100 * x["bills_drop"]),
            "earlier_pauses": x["n_pauses"],
        }

    def nearby_shops(self) -> dict:
        """Are other shops in the same city leaking since about the same time?"""
        f = self.finding
        city = city_of(f.party)
        if city is None:
            return {"city": None, "note": "This data has no city names"}
        rated = [x for x in self.analysis.findings if x.kind != "too_little_history"]
        here = [x for x in rated if city_of(x.party) == city]
        others = [x for x in here if x.party != f.party]
        close = [x for x in others if x.is_leak and abs((x.started - f.started).days) <= 45]
        everywhere = [
            x for x in rated
            if x.party != f.party and x.is_leak and abs((x.started - f.started).days) <= 45
        ]
        here_pct = 100 * len(close) / max(len(others), 1)
        all_pct = 100 * len(everywhere) / max(len(rated) - 1, 1)
        return {
            "city": city,
            "other_shops_in_city": len(others),
            "leaks_starting_within_45_days": len(close),
            "city_pct": round(here_pct),
            "all_cities_pct": round(all_pct),
            "unusual_for_city": len(close) >= 4 and here_pct >= 2 * all_pct,
        }

    ALL = ("leak_facts", "overdue_bills", "group_changes", "order_pattern", "nearby_shops")

    def run(self, name: str) -> dict:
        if name not in self.ALL:
            raise KeyError(f"Unknown check: {name}")
        return getattr(self, name)()


def money(amount: float, currency: str = "₹") -> str:
    """Indian style commas for rupees: 1234567 -> ₹12,34,567."""
    digits = str(abs(round(amount)))
    if currency == "₹" and len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        pairs = []
        while head:
            pairs.insert(0, head[-2:])
            head = head[:-2]
        digits = ",".join([*pairs, tail])
    else:
        digits = f"{int(digits):,}"
    return f"{'-' if amount < 0 else ''}{currency}{digits}"


def choose_cause(finding: Finding, evidence: dict) -> tuple[str, str]:
    """Pick the best supported lead. The order runs from strongest evidence down."""
    if evidence["overdue_bills"]["due_near_leak_start"]:
        return "payment", "medium"
    if evidence["nearby_shops"].get("unusual_for_city"):
        return "area", "medium"
    if finding.kind == "lost_group":
        return "competitor_group", "medium"
    if finding.kind == "shrinking":
        pattern = evidence["order_pattern"]
        if pattern["bill_size_change_pct"] <= pattern["order_count_change_pct"]:
            return "smaller_bills", "low"
        return "fewer_visits", "low"
    return "unknown", "low"


def describe(finding: Finding, evidence: dict, cause: str, currency: str) -> str:
    """Two or three sentences a salesman can read before calling."""
    f = finding
    day = f"{f.started.day} {f.started:%b %Y}"
    if f.kind == "stopped":
        text = (f"No bill for {f.days_silent} days. It usually buys every "
                f"{f.usual_gap_days:g} days or so.")
    elif f.kind == "lost_group":
        text = f"Stopped buying {' and '.join(f.lost_groups)} around {day}. It still buys other groups."
    else:
        text = f"Buying has fallen {round(100 * f.drop)}% below normal since about {day}."
    text += f" That is about {money(f.monthly_loss, currency)} lost each month."
    bills = evidence["overdue_bills"]["overdue_bills"]
    if bills:
        total = sum(b["amount"] for b in bills)
        text += (f" It has {money(total, currency)} overdue, "
                 f"{max(b['days_overdue'] for b in bills)} days past the due date.")
    return f"{text} {CAUSES[cause]}."


def investigate(
    analysis: Analysis, outstanding: pd.DataFrame, finding: Finding, currency: str = "₹"
) -> Case:
    """Run every check and pick a lead with fixed rules. Needs no internet."""
    if not finding.is_leak:
        raise ValueError(f"{finding.party} is not leaking ({finding.kind})")
    checks = Checks(analysis, outstanding, finding)
    evidence = {name: checks.run(name) for name in Checks.ALL}
    cause, confidence = choose_cause(finding, evidence)
    return Case(finding, evidence, cause, confidence,
                describe(finding, evidence, cause, currency), QUESTIONS[cause])
