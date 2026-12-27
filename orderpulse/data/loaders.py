"""Typed loaders for raw OrderPulse data."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
NULL_STRINGS = {"NaN": pd.NA, "nan": pd.NA, "": pd.NA}


def _clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace in all columns and turn string nulls into real nulls."""
    df.columns = df.columns.str.strip()
    for col in df.columns:
        df[col] = df[col].str.strip()
    return df.replace(NULL_STRINGS)


def load_orders_raw(path: Path | None = None) -> pd.DataFrame:
    """Read the raw orders CSV as text, with stripped strings and real nulls.

    Args:
        path: Optional CSV path. Defaults to data/raw/orders_base.csv.

    Returns:
        DataFrame with every column still as string; typing happens in cleaning.
    """
    path = path or RAW_DIR / "orders_base.csv"
    return _clean_strings(pd.read_csv(path, dtype=str))


def iter_orders_chunks(
    path: Path | None = None, chunksize: int = 10_000
) -> Iterator[pd.DataFrame]:
    """Yield the orders CSV in chunks (generator) to keep memory low."""
    path = path or RAW_DIR / "orders_base.csv"
    for chunk in pd.read_csv(path, dtype=str, chunksize=chunksize):
        yield _clean_strings(chunk)