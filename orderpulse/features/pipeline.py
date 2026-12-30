"""Feature pipeline (Day 4 version). Day 5 adds imputation, encoding, split."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from orderpulse.features.rolling import (
    last_rider_speed, refund_count_30d, trailing_count)
from orderpulse.features.temporal import add_temporal_features

ID_COLS = ["order_id", "customer_id", "restaurant_id", "zone_id", "rider_id",
           "city", "order_placed_at"]
LABEL_COLS = ["delay_min", "sla_breach", "refund_claimed"]
BASE_COLS = ["distance_km", "promised_eta_min", "order_value_inr", "rider_age",
             "rider_rating", "multiple_deliveries", "weather", "traffic_density",
             "vehicle_type", "order_type", "city_type", "is_festival"]
# NOT included on purpose (leakage): actual_delivery_min, picked_up_at, prep_logs.


def build_features(
    orders: pd.DataFrame, restaurants: pd.DataFrame,
    pings: pd.DataFrame, tickets: pd.DataFrame,
) -> pd.DataFrame:
    """Build the model feature table, one row per order, no future information."""
    df = orders[ID_COLS + LABEL_COLS + BASE_COLS].copy()
    df = df.merge(
        restaurants[["restaurant_id", "kitchen_capacity", "avg_prep_time_min"]],
        on="restaurant_id", how="left")
    df = add_temporal_features(df)
    df["kitchen_load_30m"] = trailing_count(df, "restaurant_id", "order_placed_at", "30min")
    df["zone_density_60m"] = trailing_count(df, "zone_id", "order_placed_at", "60min")
    df["kitchen_load_ratio"] = (df["kitchen_load_30m"] / df["kitchen_capacity"]).astype("float32")
    df["refund_count_30d"] = refund_count_30d(orders, tickets)
    df["rider_last_speed_kmph"] = last_rider_speed(orders, pings).astype("float32")
    return df


def main() -> None:
    """Read processed tables, build features, save data/processed/features.parquet."""
    out = Path("data/processed")
    start = time.perf_counter()
    feats = build_features(
        pd.read_parquet(out / "orders.parquet"),
        pd.read_parquet(out / "restaurants.parquet"),
        pd.read_parquet(out / "rider_pings.parquet"),
        pd.read_parquet(out / "tickets.parquet"),
    )
    feats.to_parquet(out / "features.parquet", index=False)
    print("features", feats.shape, f"| {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()