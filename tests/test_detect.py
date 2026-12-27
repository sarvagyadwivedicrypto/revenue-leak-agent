import pandas as pd
import pytest

from leak_agent.data import DataError, clean_sales
from leak_agent.detect import analyse, detect
from leak_agent.simulate import plant, score

SHOP = "S03 Kanpur"
START = pd.Timestamp("2026-02-01")


def finding(sales, party=SHOP):
    return next(f for f in detect(sales) if f.party == party)


def test_steady_shops_are_left_alone(sales):
    assert [f.party for f in detect(sales) if f.is_leak] == []


def test_stopped(sales):
    f = finding(sales[(sales.party != SHOP) | (sales.date < START)])
    assert f.kind == "stopped"
    assert abs((f.started - START).days) <= 10
    assert f.recent_monthly == 0 and f.monthly_loss > 0


def test_shrinking_smaller_bills(sales):
    hit = (sales.party == SHOP) & (sales.date >= START)
    sales.loc[hit, "amount"] *= 0.4
    f = finding(sales)
    assert f.kind == "shrinking"
    assert abs((f.started - START).days) <= 21
    assert 0.45 < f.drop < 0.75


def test_lost_group_counts_only_that_group(sales):
    hit = (sales.party == SHOP) & (sales.date >= START) & (sales.group == "Wires")
    f = finding(sales[~hit])
    assert (f.kind, f.lost_groups) == ("lost_group", ["Wires"])
    assert f.monthly_loss == pytest.approx(1000 * 30.4 / 7, rel=0.35)


def test_a_closed_shop_that_came_back_is_not_a_leak(sales):
    away = sales.date.between(START, START + pd.Timedelta(days=45))
    f = finding(sales[(sales.party != SHOP) | ~away])
    assert f.kind == "temporary" and not f.is_leak


def test_recovered_shop_is_not_a_leak(sales):
    hit = (sales.party == SHOP) & sales.date.between("2025-10-01", "2026-01-31")
    sales.loc[hit, "amount"] *= 0.3
    assert not finding(sales).is_leak


def test_a_market_wide_season_is_not_a_leak(sales):
    # Every shop's Fans fall away together: that is weather, not a lost customer.
    sales.loc[(sales.group == "Fans") & (sales.date >= START), "amount"] *= 0.2
    assert sum(f.is_leak for f in detect(sales)) == 0


def test_new_shop_is_not_judged(sales):
    f = finding(sales[(sales.party != SHOP) | (sales.date >= "2026-05-01")])
    assert f.kind == "too_little_history"


def test_as_of_hides_the_future(sales):
    cut = sales[(sales.party != SHOP) | (sales.date < START)]
    early = {f.party: f.kind for f in detect(cut, as_of="2026-01-31")}
    assert early[SHOP] == "none"


def test_returns_do_not_break_anything(sales):
    back = sales.iloc[[5, 50, 500]].copy()
    back["amount"] *= -1
    assert sum(f.is_leak for f in detect(pd.concat([sales, back]))) == 0


def test_history_adds_up(sales):
    history = analyse(sales).history(SHOP)
    assert history["bought"].sum() == pytest.approx(history["expected"].sum(), rel=0.1)


def test_planted_leaks_are_found(sales):
    changed, truth = plant(sales, seed=3)
    result = score(truth, {f.party: f.kind for f in detect(changed)})
    assert result["leaks"] >= 5
    assert result["recall"] >= 0.6 and result["precision"] >= 0.8


@pytest.mark.parametrize("column, value", [("Date", "not a date"), ("Amount", "abc")])
def test_bad_rows_are_reported_with_their_line(raw, column, value):
    broken = raw.astype({column: object}).copy()
    broken.loc[2, column] = value
    with pytest.raises(DataError, match="line 4"):
        clean_sales(broken)


def test_missing_column_is_named(raw):
    with pytest.raises(DataError, match="Amount"):
        clean_sales(raw.drop(columns="Amount"))
