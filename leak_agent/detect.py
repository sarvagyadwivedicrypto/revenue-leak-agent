"""Find shops that are buying less than they should be.

The idea in four steps:

1. Learn the season of each product group from all healthy shops together
   (fans sell in summer, geysers in winter).
2. Learn each shop's own normal level for each group.
3. normal level x season = what the shop SHOULD have bought each week.
4. Compare that with what it did buy, and flag gaps too big to be luck.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import DEFAULTS, Settings

LEAK_KINDS = ("stopped", "shrinking", "lost_group")
WEEKS_PER_MONTH = 30.4 / 7


@dataclass
class Finding:
    """What we decided about one shop, with the numbers behind it."""

    party: str
    kind: str  # stopped, shrinking, lost_group, temporary, none, too_little_history
    started: pd.Timestamp | None = None
    monthly_loss: float = 0.0
    normal_monthly: float = 0.0
    recent_monthly: float = 0.0
    drop: float = 0.0
    score: float = 0.0
    days_silent: int = 0
    usual_gap_days: float = 0.0
    lost_groups: list[str] = field(default_factory=list)
    pause: tuple[pd.Timestamp, pd.Timestamp] | None = None
    features: dict = field(default_factory=dict)

    @property
    def is_leak(self) -> bool:
        return self.kind in LEAK_KINDS


class Grid:
    """Sales as arrays shaped shop x group x week. The last week ends on as_of."""

    def __init__(self, sales: pd.DataFrame, as_of: pd.Timestamp):
        sales = sales[sales["date"] <= as_of]
        self.as_of = as_of
        self.parties = sorted(sales["party"].unique())
        self.groups = sorted(sales["group"].unique())
        self.n_weeks = max(1, ((as_of - sales["date"].min()).days + 1) // 7)
        week = self.n_weeks - 1 - (as_of - sales["date"]).dt.days // 7
        keep = week >= 0  # drops the few days that do not fill a whole week
        shape = (len(self.parties), len(self.groups), self.n_weeks)
        s = pd.Categorical(sales["party"], self.parties).codes[keep]
        g = pd.Categorical(sales["group"], self.groups).codes[keep]
        w = week[keep].to_numpy()
        amount = sales["amount"].to_numpy()[keep]
        self.amount = np.zeros(shape)
        np.add.at(self.amount, (s, g, w), amount)
        self.bills = np.zeros(shape)
        np.add.at(self.bills, (s, g, w), (amount > 0).astype(float))
        visits = sales[keep & (sales["amount"] > 0)].drop_duplicates(["party", "date", "bill"])
        self.visits = np.zeros((shape[0], 1, self.n_weeks))
        vw = self.n_weeks - 1 - (as_of - visits["date"]).dt.days.to_numpy() // 7
        np.add.at(self.visits, (pd.Categorical(visits["party"], self.parties).codes, 0, vw), 1.0)

    def week_of(self, day) -> int:
        """Week number of a day. Negative means before the first full week."""
        return self.n_weeks - 1 - (self.as_of - pd.Timestamp(day)).days // 7

    def week_start(self, week: int) -> pd.Timestamp:
        return self.as_of - pd.Timedelta(days=7 * (self.n_weeks - week) - 1)


def season_index(values: np.ndarray, healthy: np.ndarray) -> np.ndarray:
    """Season of each group per week: 1.0 is an average week. Every shop counts equally."""
    use = np.clip(values[healthy], 0, None)
    mean = use.mean(axis=2, keepdims=True)
    scaled = np.divide(use, mean, out=np.zeros_like(use), where=mean > 0)
    buyers = np.maximum((mean[:, :, 0] > 0).sum(axis=0), 1)
    index = scaled.sum(axis=0) / buyers[:, None]
    # Smooth over three weeks so one quiet week does not look like a season.
    padded = np.pad(index, ((0, 0), (1, 1)), mode="edge")
    index = (padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]) / 3
    # A group nobody in the healthy set buys gets a flat season.
    index[index.sum(axis=1) == 0] = 1.0
    return index


def _level(actual, index, weeks):
    """Normal level per group = what was bought / what the season would predict."""
    season = index[:, weeks].sum(axis=1)
    bought = actual[:, weeks].sum(axis=1)
    return np.divide(bought, season, out=np.zeros_like(bought), where=season > 0)


def _find_pauses(dates: np.ndarray, gap: float, cfg: Settings):
    """Long silences that ended with the shop coming back."""
    limit = max(cfg.stopped_min_days, cfg.stopped_missed_bills * gap)
    gaps = np.diff(dates) / np.timedelta64(1, "D")
    return [
        (pd.Timestamp(dates[i]), pd.Timestamp(dates[i + 1]))
        for i in np.flatnonzero(gaps >= limit)
        if len(dates) - (i + 1) >= 2  # one single bill is not a real return
    ]


@dataclass
class _Drop:
    """The clearest fall in buying: when, how big, and how sure."""

    week: int | None = None
    drop: float = 0.0
    score: float = 0.0
    size_drop: float = 0.0
    bills_drop: float = 0.0


def _changes(n1, s1, m1, e1, n2, s2, m2, e2, noise, gap_noise):
    """Log change from period 1 to period 2, for many candidate splits at once.

    n, s: lines and summed log sizes, shaped group x split.
    m, e: bills and season-expected bills, one value per split.
    Returns (size change, its variance, bill-count change, its variance).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        # A group must be bought on both sides to be compared.
        weight = np.where((n1 > 0) & (n2 > 0), n1 * n2 / (n1 + n2), 0.0)
        change = np.where(weight > 0, s2 / n2 - s1 / n1, 0.0)
        total = weight.sum(axis=0)
        size = (weight * change).sum(axis=0) / total
        count = np.log((m2 / e2) / (m1 / e1))
        return size, noise**2 / total, count, gap_noise * (1 / m1 + 1 / m2)


def _find_drop(sums, counts, noise, bill_n, bill_e, gap_noise, open_weeks, recent) -> _Drop:
    """Try every possible start week and keep the one with the clearest fall."""
    usable = np.flatnonzero(open_weeks)
    if len(usable) < 22:
        return _Drop()
    splits = usable[16:-5]

    def before_after(values):
        """Totals before and after each split, counting open weeks only."""
        running = np.cumsum(values * open_weeks, axis=-1)
        before = running[..., splits - 1]
        return before, running[..., -1:] - before

    (n1, n2), (s1, s2) = before_after(counts), before_after(sums)
    (m1, m2), (e1, e2) = before_after(bill_n), before_after(bill_e)
    size, size_var, count, count_var = _changes(
        n1, s1, m1, e1, n2, s2, m2, e2, noise, gap_noise
    )
    # Test bill size alone, and size and count together: some shops keep
    # visiting but buy less, others also come less often.
    change = np.stack([size, size + count])
    with np.errstate(divide="ignore", invalid="ignore"):
        score = -change / np.sqrt(np.stack([size_var, size_var + count_var]))
    score = np.where(np.isfinite(score), score, 0.0)
    test, k = np.unravel_index(score.argmax(), score.shape)
    if score[test, k] <= 0:
        return _Drop()
    best = _Drop(int(splits[k]), 1 - np.exp(change[test, k]), float(score[test, k]),
                 1 - np.exp(size[k]), 1 - np.exp(count[k]))

    # The fall must still be there now. A shop that recovered is not a leak.
    now = open_weeks & recent & (np.arange(len(open_weeks)) >= best.week)
    size, _, count, _ = _changes(
        n1[:, [k]], s1[:, [k]], m1[[k]], e1[[k]],
        counts[:, now].sum(axis=1, keepdims=True), sums[:, now].sum(axis=1, keepdims=True),
        bill_n[now].sum(keepdims=True), bill_e[now].sum(keepdims=True), noise, gap_noise,
    )
    still = 1 - np.exp(min(size[0], size[0] + count[0]))
    if not still >= 0.6 * best.drop:  # also true when there is nothing to compare
        best.score = 0.0
    return best


def _analyse(party, dates, lines, amount, bills, season, grid, cfg) -> Finding:
    out = Finding(party, "none")
    as_of, n_weeks = grid.as_of, grid.n_weeks
    idx_amount, idx_bills, idx_visits = season
    history = (as_of - pd.Timestamp(dates[0])).days if len(dates) else 0
    if len(dates) < cfg.min_bills or history < cfg.min_history_days:
        out.kind = "too_little_history"
        return out

    # 1. The shop's rhythm, leaving out any time it was closed.
    last = pd.Timestamp(dates[-1])
    active_days = max((last - pd.Timestamp(dates[0])).days, 1)
    gap = active_days / (len(dates) - 1)
    pauses = _find_pauses(dates, gap, cfg)
    if pauses:
        closed = sum((end - start).days for start, end in pauses)
        gap = max(active_days - closed, 1) / max(len(dates) - 1 - len(pauses), 1)
        pauses = _find_pauses(dates, gap, cfg)
    gaps = np.diff(dates) / np.timedelta64(1, "D")
    normal_gaps = gaps[gaps < max(cfg.stopped_min_days, cfg.stopped_missed_bills * gap)]
    gap_noise = 0.25
    if len(normal_gaps) > 3:
        gap_noise = float(np.clip((normal_gaps.std() / normal_gaps.mean()) ** 2, 0.25, 1.5))
    out.usual_gap_days, out.days_silent = round(gap, 1), (as_of - last).days
    missed = out.days_silent / gap

    weeks, week_of = np.arange(n_weeks), grid.week_of
    open_weeks = weeks >= week_of(dates[0])
    for start, end in pauses:
        open_weeks &= ~((weeks > week_of(start)) & (weeks < week_of(end)))
    recent = weeks >= n_weeks - cfg.recent_weeks

    # 2. Group by group: how many bills should have come since the last one?
    silent, group_missed = [], {}
    for g, name in enumerate(grid.groups):
        bought = np.flatnonzero(bills[g] > 0)
        if len(bought) < 4:
            continue
        before = open_weeks & (weeks <= bought[-1])
        after = open_weeks & (weeks > bought[-1])
        rate = bills[g, before].sum() / max(idx_bills[g, before].sum(), 1e-9)
        group_missed[name] = float(rate * idx_bills[g, after].sum())
        level = _level(amount, idx_amount, before)
        share = level[g] / max(level.sum(), 1e-9)
        if group_missed[name] >= cfg.lost_group_missed_bills and share >= cfg.lost_group_min_share:
            silent.append((int(bought[-1]), g, name, float(level[g])))
    silent.sort()
    top_missed = max(group_missed.values(), default=0.0)

    # 3. Is it buying smaller amounts, or less often, in the groups it still buys?
    sums, counts, noise = lines
    bill_n = grid.visits[grid.parties.index(party), 0]
    fall = _find_drop(sums, counts, noise, bill_n, idx_visits, gap_noise, open_weeks, recent)
    shrinking = fall.drop >= cfg.shrinking_min_drop and fall.score >= cfg.shrinking_min_score

    def money(normal_weeks, window):
        """Normal and actual money per month over a window of weeks."""
        level = _level(amount, idx_amount, normal_weeks)
        n = max(window.sum(), 1)
        normal = (level[:, None] * idx_amount[:, window]).sum() / n * WEEKS_PER_MONTH
        return normal, amount[:, window].sum() / n * WEEKS_PER_MONTH

    window = recent & open_weeks
    normal, actual = money(open_weeks, window)
    # 4. Decide, most serious first.
    if missed >= cfg.stopped_missed_bills and out.days_silent >= cfg.stopped_min_days:
        out.kind, out.started, out.score = "stopped", last, missed
        normal, _ = money(open_weeks & (weeks <= week_of(last)), recent)
        actual = 0.0  # it buys nothing now, even if it bought early in the window
    elif shrinking:
        out.kind, out.started, out.score = "shrinking", grid.week_start(fall.week), fall.score
        out.lost_groups = [name for _, _, name, _ in silent]
        normal, actual = money(open_weeks & (weeks < fall.week), window & (weeks >= fall.week))
    elif silent:
        out.kind, out.score = "lost_group", top_missed
        out.lost_groups = [name for _, _, name, _ in silent]
        out.started = grid.week_start(min(silent[0][0] + 1, n_weeks - 1))
        # Only the dropped groups count as lost. Averaged over a full year,
        # or a lost summer product would look free in winter.
        year = weeks >= n_weeks - 52
        lost = sum(level * idx_amount[g, year].mean() for _, g, _, level in silent) * WEEKS_PER_MONTH
        since = window & (weeks > silent[0][0])
        actual = amount[:, since].sum() / max(since.sum(), 1) * WEEKS_PER_MONTH
        normal = actual + lost
    elif pauses:
        out.kind, out.pause, out.started = "temporary", pauses[-1], pauses[-1][0]

    out.normal_monthly, out.recent_monthly = float(normal), float(actual)
    out.drop = float(1 - actual / normal) if normal > 0 else 0.0
    if out.is_leak:
        out.monthly_loss = max(out.normal_monthly - out.recent_monthly, 0.0)
    out.features = {
        "missed_bills": missed,
        "size_drop": fall.size_drop,
        "bills_drop": fall.bills_drop,
        "drop_score": fall.score,
        "top_group_missed": top_missed,
        "usual_gap_days": gap,
        "size_noise": noise,
        "n_pauses": len(pauses),
        "groups_bought": len(group_missed),
    }
    return out


def _line_sizes(sales, grid, idx_amount, idx_bills):
    """Season-free log size of every purchase line, summed per shop, group and week.

    Logs are used because one huge order should not hide a real fall.
    """
    week = grid.n_weeks - 1 - (grid.as_of - sales["date"]).dt.days.to_numpy() // 7
    keep = (week >= 0) & (sales["amount"].to_numpy() > 0)
    s = pd.Categorical(sales["party"], grid.parties).codes[keep]
    g = pd.Categorical(sales["group"], grid.groups).codes[keep]
    w = week[keep]
    size_season = np.log(np.maximum(idx_amount, 0.02) / np.maximum(idx_bills, 0.02))
    x = np.log(sales["amount"].to_numpy()[keep]) - size_season[g, w]
    sums, counts = np.zeros_like(grid.amount), np.zeros_like(grid.amount)
    np.add.at(sums, (s, g, w), x)
    np.add.at(counts, (s, g, w), 1.0)
    # Noise = typical line-to-line variation, taken from neighbouring lines so
    # that the fall we are looking for does not inflate it.
    order = np.lexsort((w, g, s))
    same = (np.diff(s[order]) == 0) & (np.diff(g[order]) == 0)
    step = np.diff(x[order])[same]
    noise = pd.Series(step**2).groupby(s[order][1:][same]).mean() / 2
    noise = np.sqrt(noise.reindex(range(len(grid.parties))).fillna(1.0).to_numpy())
    return sums, counts, np.maximum(noise, 0.3)


@dataclass
class Analysis:
    """All findings, plus what is needed to explain and draw them."""

    findings: list[Finding]
    grid: Grid
    season: np.ndarray

    @property
    def leaks(self) -> list[Finding]:
        return [f for f in self.findings if f.is_leak]

    def watchlist(self, top: int = 10) -> list[Finding]:
        """Shops that look a little weak, but not enough to call a leak."""
        fine = [f for f in self.findings if f.kind == "none" and f.features["drop_score"] > 0]
        return sorted(fine, key=lambda f: -f.features["drop_score"])[:top]

    def get(self, party: str) -> Finding:
        for finding in self.findings:
            if finding.party == party:
                return finding
        raise KeyError(f"Unknown shop: {party}")

    def normal_weeks(self, finding: Finding) -> np.ndarray:
        """Weeks that show the shop's usual buying: before the leak, if any."""
        weeks = np.arange(self.grid.n_weeks)
        if not finding.is_leak:
            return np.ones_like(weeks, dtype=bool)
        start = self.grid.week_of(finding.started)
        if finding.kind == "stopped":  # started is the last bill, so that week was normal
            return weeks <= start
        return weeks < start

    def by_group(self, finding: Finding) -> pd.DataFrame:
        """Expected and actual money per month since the leak began, per group."""
        i = self.grid.parties.index(finding.party)
        before = self.normal_weeks(finding)
        level = _level(self.grid.amount[i], self.season, before)
        after = ~before if finding.is_leak else before
        n = max(after.sum(), 1)
        table = pd.DataFrame({
            "group": self.grid.groups,
            "expected": level * self.season[:, after].sum(axis=1) / n * WEEKS_PER_MONTH,
            "actual": self.grid.amount[i][:, after].sum(axis=1) / n * WEEKS_PER_MONTH,
        })
        table = table[table["expected"] > 0]
        return table.sort_values("expected", ascending=False, ignore_index=True)

    def history(self, party: str, weeks_per_point: int = 4) -> pd.DataFrame:
        """Bought and expected money over time, one row per four weeks."""
        finding = self.get(party)
        i = self.grid.parties.index(party)
        level = _level(self.grid.amount[i], self.season, self.normal_weeks(finding))
        expected = (level[:, None] * self.season).sum(axis=0)
        skip = self.grid.n_weeks % weeks_per_point
        shape = (-1, weeks_per_point)
        return pd.DataFrame({
            "period": [self.grid.week_start(w)
                       for w in range(skip, self.grid.n_weeks, weeks_per_point)],
            "bought": self.grid.amount[i].sum(axis=0)[skip:].reshape(shape).sum(axis=1),
            "expected": expected[skip:].reshape(shape).sum(axis=1),
        })


def analyse(
    sales: pd.DataFrame, as_of: pd.Timestamp | None = None, cfg: Settings = DEFAULTS
) -> Analysis:
    """Check every shop. Leaks come first, biggest monthly loss on top."""
    as_of = pd.Timestamp(as_of) if as_of is not None else sales["date"].max()
    sales = sales[sales["date"] <= as_of]
    if sales.empty:
        raise ValueError(f"No sales on or before {as_of.date()}")
    grid = Grid(sales, as_of)
    real_bills = sales[sales["amount"] > 0].drop_duplicates(["party", "date", "bill"])
    dates = {p: np.sort(d.unique()) for p, d in real_bills.groupby("party")["date"]}
    nothing = np.array([], dtype="datetime64[ns]")

    # Round 1 uses every shop to learn the season. Round 2 leaves out the
    # leaking ones, because they would make the drop look normal.
    healthy = np.ones(len(grid.parties), dtype=bool)
    for _ in range(2):
        if healthy.sum() < 5:
            healthy[:] = True
        idx_amount = season_index(grid.amount, healthy)
        idx_bills = season_index(grid.bills, healthy)
        idx_visits = season_index(grid.visits, healthy)[0]
        sums, counts, noise = _line_sizes(sales, grid, idx_amount, idx_bills)
        findings = [
            _analyse(p, dates.get(p, nothing), (sums[i], counts[i], noise[i]), grid.amount[i],
                     grid.bills[i], (idx_amount, idx_bills, idx_visits), grid, cfg)
            for i, p in enumerate(grid.parties)
        ]
        healthy = np.array([f.kind == "none" for f in findings])
    findings.sort(key=lambda f: (not f.is_leak, -f.monthly_loss, f.party))
    return Analysis(findings, grid, idx_amount)


def detect(sales, as_of=None, cfg: Settings = DEFAULTS) -> list[Finding]:
    return analyse(sales, as_of, cfg).findings


def to_frame(findings: list[Finding]) -> pd.DataFrame:
    rows = [
        {
            "party": f.party, "kind": f.kind, "started": f.started,
            "monthly_loss": round(f.monthly_loss), "normal_monthly": round(f.normal_monthly),
            "recent_monthly": round(f.recent_monthly), "drop_pct": round(100 * f.drop),
            "days_silent": f.days_silent, "usual_gap_days": f.usual_gap_days,
            "lost_groups": ", ".join(f.lost_groups), "score": round(f.score, 1),
        }
        for f in findings
    ]
    return pd.DataFrame(rows)
