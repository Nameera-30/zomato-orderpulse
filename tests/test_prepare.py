import numpy as np
import pandas as pd

from orderpulse.features.prepare import (
    CAT_COLS, NUM_IMPUTE, apply_encoders, fit_encoders, impute, time_split)


def test_time_split_has_no_date_overlap() -> None:
    t = pd.date_range("2022-03-01", periods=200, freq="6h", tz="Asia/Kolkata")
    df = pd.DataFrame({"order_placed_at": t})
    s = time_split(df)
    day = df["order_placed_at"].dt.normalize()
    tr, va, te = (day[s == k] for k in ("train", "val", "test"))
    assert tr.max() < va.min() <= va.max() < te.min()
    assert set(s) == {"train", "val", "test"}


def test_unseen_ids_map_to_zero() -> None:
    maps = fit_encoders(pd.DataFrame({c: ["a", "b"] for c in CAT_COLS}))
    out = apply_encoders(pd.DataFrame({c: ["a", "zzz"] for c in CAT_COLS}), maps)
    assert out["restaurant_id_idx"].tolist() == [1, 0]


def test_impute_fills_everything() -> None:
    df = pd.DataFrame({c: ["x"] * 6 for c in CAT_COLS})
    df.loc[0, "weather"] = None
    for c in NUM_IMPUTE:
        df[c] = [1.0, 2.0, np.nan, 4.0, np.nan, 6.0]
    out = impute(df, pd.Series([True] * 4 + [False] * 2))
    assert not out[CAT_COLS + NUM_IMPUTE].isna().any().any()