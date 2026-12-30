"""Time-based features: hour, weekday, meal slot, match window, cyclical hour."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_temporal_features(df: pd.DataFrame, time_col: str = "order_placed_at") -> pd.DataFrame:
    """Add calendar features derived from the order placement time.

    Args:
        df: Table with a timezone-aware datetime column.
        time_col: Name of that column.

    Returns:
        Copy of df with hour, day_of_week, is_weekend, hour_sin, hour_cos,
        meal_slot and is_match_window added.
    """
    t = df[time_col]
    out = df.copy()
    hour = t.dt.hour.to_numpy()
    minutes = hour * 60 + t.dt.minute.to_numpy()
    hour_float = minutes / 60

    out["hour"] = hour.astype("int8")
    out["day_of_week"] = t.dt.dayofweek.astype("int8")
    out["is_weekend"] = out["day_of_week"] >= 5
    out["hour_sin"] = np.sin(2 * np.pi * hour_float / 24).astype("float32")
    out["hour_cos"] = np.cos(2 * np.pi * hour_float / 24).astype("float32")
    meal = np.select(
        [(hour >= 6) & (hour < 11), (hour >= 11) & (hour < 15),
         (hour >= 15) & (hour < 19), (hour >= 19) & (hour < 23)],
        ["breakfast", "lunch", "snack", "dinner"], "late_night",
    )
    out["meal_slot"] = pd.Series(meal, index=out.index).astype("category")
    out["is_match_window"] = (minutes >= 19 * 60 + 30) & (minutes < 23 * 60 + 30)
    return out