"""Leakage-free trailing-window features.

Every window uses closed="left": it covers [t - window, t), so the current
order and anything after it are never counted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from orderpulse.features.geo import haversine_km


def _naive_ns(s: pd.Series) -> pd.Series:
    """Datetime Series -> timezone-naive datetime64[ns] (local wall time)."""
    s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_localize(None)
    return s.astype("datetime64[ns]")


def trailing_sum(
    df: pd.DataFrame, key: str, time_col: str, window: str, values: object = None
) -> np.ndarray:
    """Sum of `values` over EARLIER rows of the same key within `window`.

    Output is aligned to df's original row order. Default values = 1 (a count).
    """
    n = len(df)
    v = np.ones(n) if values is None else np.asarray(values, dtype=float)
    d = pd.DataFrame({
        "k": df[key].to_numpy(),
        "t": _naive_ns(df[time_col]).to_numpy(),
        "v": v,
        "pos": np.arange(n),
    }).sort_values(["k", "t"], kind="stable")
    rolled = (
        d.set_index("t").groupby("k", sort=False)["v"]
        .rolling(window, closed="left").sum()
    )
    out = np.zeros(n)
    out[d["pos"].to_numpy()] = np.nan_to_num(rolled.to_numpy())
    return out


def trailing_count(df: pd.DataFrame, key: str, time_col: str, window: str) -> np.ndarray:
    """Number of earlier rows of the same key within `window` (excludes self)."""
    return trailing_sum(df, key, time_col, window).astype("int32")


def refund_count_30d(orders: pd.DataFrame, tickets: pd.DataFrame) -> np.ndarray:
    """Credits a customer received in the 30 days BEFORE each order was placed.

    Orders and credit-tickets go into one event stream; orders carry value 0 and
    tickets value 1, so the rolling sum at an order row counts only past credits.
    """
    paid = tickets.loc[tickets["outcome"] == "credit"]
    events = pd.concat([
        pd.DataFrame({"customer_id": orders["customer_id"].reset_index(drop=True),
                      "t": orders["order_placed_at"].reset_index(drop=True), "v": 0.0}),
        pd.DataFrame({"customer_id": paid["customer_id"].reset_index(drop=True),
                      "t": paid["created_at"].reset_index(drop=True), "v": 1.0}),
    ], ignore_index=True)
    out = trailing_sum(events, "customer_id", "t", "30D", events["v"])
    return out[: len(orders)].astype("int16")


def order_speed_kmph(pings: pd.DataFrame) -> pd.Series:
    """Median GPS speed (km/h) per order, robust to noise and jump outliers."""
    p = pings.sort_values(["order_id", "ping_seq"])
    g = p.groupby("order_id", sort=False)
    dist = haversine_km(g["lat"].shift(), g["lon"].shift(), p["lat"], p["lon"])
    hours = (p["ping_at"] - g["ping_at"].shift()).dt.total_seconds().to_numpy() / 3600
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = pd.Series(dist / hours, index=p.index)
    speed = speed.replace([np.inf, -np.inf], np.nan).clip(0, 80)
    return speed.groupby(p["order_id"]).median()


def last_rider_speed(orders: pd.DataFrame, pings: pd.DataFrame) -> np.ndarray:
    """Speed of the rider's most recent FINISHED delivery before each order.

    merge_asof with allow_exact_matches=False attaches the latest delivery whose
    delivered_at is strictly before this order was placed.
    """
    speed = order_speed_kmph(pings)
    delivered = orders["order_placed_at"] + pd.to_timedelta(
        orders["actual_delivery_min"], unit="m")
    done = pd.DataFrame({
        "rider_id": orders["rider_id"].to_numpy(),
        "delivered_at": _naive_ns(delivered).to_numpy(),
        "speed": orders["order_id"].map(speed).to_numpy(),
    }).dropna(subset=["speed"]).sort_values("delivered_at")
    left = pd.DataFrame({
        "rider_id": orders["rider_id"].to_numpy(),
        "t": _naive_ns(orders["order_placed_at"]).to_numpy(),
        "pos": np.arange(len(orders)),
    }).sort_values("t")
    merged = pd.merge_asof(left, done, left_on="t", right_on="delivered_at",
                           by="rider_id", allow_exact_matches=False)
    out = np.full(len(orders), np.nan)
    out[merged["pos"].to_numpy()] = merged["speed"].to_numpy()
    return out