"""Load the sales and overdue-bill files and check them before use."""

from pathlib import Path

import pandas as pd

SALES_COLUMNS = {
    "Date": "date",
    "Voucher No": "bill",
    "Party Name": "party",
    "Stock Group": "group",
    "Quantity": "quantity",
    "Amount": "amount",
}
OUTSTANDING_COLUMNS = ["party", "due_date", "amount"]


class DataError(ValueError):
    """The file is not in the shape we expect."""


def _require(frame: pd.DataFrame, columns, source) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise DataError(f"{source}: missing column(s): {', '.join(missing)}")


def clean_sales(raw: pd.DataFrame, source: str = "sales") -> pd.DataFrame:
    """Rename columns, fix types and reject rows we cannot trust."""
    _require(raw, SALES_COLUMNS, source)
    sales = raw[list(SALES_COLUMNS)].rename(columns=SALES_COLUMNS)
    sales["date"] = pd.to_datetime(sales["date"], errors="coerce")
    sales["amount"] = pd.to_numeric(sales["amount"], errors="coerce")
    sales["quantity"] = pd.to_numeric(sales["quantity"], errors="coerce")
    bad = sales.isna().any(axis=1)
    if bad.any():
        # +2: one for the header row, one because people count from 1.
        first = int(bad.to_numpy().argmax()) + 2
        raise DataError(f"{source}: {int(bad.sum())} bad row(s), first at line {first}")
    if sales.empty:
        raise DataError(f"{source}: no rows")
    for column in ("bill", "party", "group"):
        sales[column] = sales[column].astype(str).str.strip()
    return sales.sort_values(["date", "bill"], ignore_index=True)


def load_sales(path: str | Path) -> pd.DataFrame:
    return clean_sales(pd.read_csv(path, dtype={"Voucher No": str}), Path(path).name)


def load_outstanding(path: str | Path | None) -> pd.DataFrame:
    """Overdue bills. A missing file is fine: it just means no such evidence."""
    if path is None or not Path(path).exists():
        empty = pd.DataFrame(columns=OUTSTANDING_COLUMNS)
        return empty.astype({"due_date": "datetime64[ns]", "amount": float})
    raw = pd.read_csv(path)
    _require(raw, OUTSTANDING_COLUMNS, Path(path).name)
    overdue = raw[OUTSTANDING_COLUMNS].copy()
    overdue["party"] = overdue["party"].astype(str).str.strip()
    overdue["due_date"] = pd.to_datetime(overdue["due_date"])
    return overdue


def city_of(party: str) -> str | None:
    """'SHOP-012 Kanpur' -> 'Kanpur'. Codes with no city give None."""
    parts = party.split(" ", 1)
    return parts[1] if len(parts) == 2 else None
