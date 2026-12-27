import numpy as np
import pandas as pd
import pytest

from leak_agent.data import clean_sales

END = pd.Timestamp("2026-06-30")


def make_raw(n_shops=30, days=600, seed=1) -> pd.DataFrame:
    """A small steady market: every shop buys Wires and Fans about weekly."""
    rng = np.random.default_rng(seed)
    rows, bill = [], 0
    for shop in range(n_shops):
        day = END - pd.Timedelta(days=days - int(rng.integers(0, 7)))
        while day <= END:
            bill += 1
            season = 1 + 0.6 * np.sin(2 * np.pi * day.day_of_year / 365)
            for group, factor in (("Wires", 1.0), ("Fans", season)):
                amount = 1000 * factor * rng.lognormal(0, 0.35)
                rows.append((day, f"B{bill}", f"S{shop:02d} Kanpur", group, 5, round(amount, 2)))
            day += pd.Timedelta(days=int(rng.integers(5, 10)))
    return pd.DataFrame(rows, columns=["Date", "Voucher No", "Party Name", "Stock Group",
                                       "Quantity", "Amount"])


@pytest.fixture(scope="session")
def raw():
    return make_raw()


@pytest.fixture
def sales(raw):
    return clean_sales(raw)
