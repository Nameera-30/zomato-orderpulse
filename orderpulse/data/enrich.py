"""Build supporting tables from the cleaned orders (PRD section 4.4).

Everything is vectorised and seeded with default_rng(42) for reproducibility.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from orderpulse.features.geo import haversine_km

SEED = 42
CITY_BASE = {"Metropolitan": 10, "Urban": 12, "Semi-Urban": 16}
CUISINES = {
    "North Indian": 1.0, "Biryani": 1.1, "South Indian": 0.8,
    "Chinese": 0.95, "Pizza": 1.2, "Desserts": 0.6,
}
DELAY_NOTES = [
    "gas khatam, 10 min extra", "bulk order ahead", "Biryani batch delayed",
    "chef late aaya, wait karna padega", "2 large party orders ahead",
    "oven kharab, thoda time lagega", "rush hai, 15 min extra",
]
NORMAL_NOTES = [
    "preparing fresh", "packed and ready", "no issues", "extra spicy as asked",
    "order being packed", "ready for pickup", "sealed bag",
]


def enrich(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create orders, restaurants and prep_logs tables.

    Args:
        clean: Output of clean_orders().

    Returns:
        (orders, restaurants, prep_logs)
    """
    rng = np.random.default_rng(SEED)
    coords = ["restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon"]
    need = coords + ["order_placed_at", "picked_up_at", "actual_delivery_min"]
    df = clean.dropna(subset=need).reset_index(drop=True)
    n = len(df)

    for col in ["order_placed_at", "picked_up_at"]:
        df[col] = df[col].dt.tz_localize("Asia/Kolkata")
    df["actual_delivery_min"] = df["actual_delivery_min"].astype("int16")

    # City code from rider id, e.g. "BANGRES19DEL01" -> "BANG"
    df["city"] = df["rider_id"].str.extract(r"^([A-Z]+?)RES")[0].fillna("UNK")

    # Restaurant ids: one per unique (city, rounded coordinates)
    key = (df["city"] + "|" + df["restaurant_lat"].round(4).astype(str)
           + "|" + df["restaurant_lon"].round(4).astype(str))
    codes = pd.Series(pd.factorize(key)[0] + 1, index=df.index)
    df["restaurant_id"] = "RST-" + df["city"] + "-" + codes.astype(str).str.zfill(5)

    # Zones: 0.1-degree grid cells (about 11 km) via pd.cut
    lat_bin = pd.cut(df["restaurant_lat"], np.arange(6, 38.2, 0.1), labels=False)
    lon_bin = pd.cut(df["restaurant_lon"], np.arange(68, 98.2, 0.1), labels=False)
    df["zone_id"] = (df["city"] + "-Z" + lat_bin.fillna(-1).astype(int).astype(str)
                     + "-" + lon_bin.fillna(-1).astype(int).astype(str))

    # New order and customer ids; keep the raw id for traceability
    df["raw_order_id"] = df["order_id"]
    day = df["order_placed_at"].dt.strftime("%Y%m%d")
    serial = pd.Series(100000 + np.arange(n), index=df.index).astype(str)
    df["order_id"] = "ZMT-" + df["city"] + "-" + day + "-" + serial
    df["customer_id"] = "CUS-" + pd.Series(
        rng.integers(10_000_000, 10_009_000, n), index=df.index
    ).astype(str)

    # Distance and promised ETA
    df["distance_km"] = haversine_km(
        df["restaurant_lat"], df["restaurant_lon"], df["drop_lat"], df["drop_lon"]
    ).astype("float32")
    base = df["city_type"].astype(str).map(CITY_BASE).fillna(12)
    eta = (8 + 2.6 * df["distance_km"] + base).round().clip(20, 55)
    df["promised_eta_min"] = eta.astype("int16")

    # Labels (PRD 4.3)
    df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    df["sla_breach"] = (df["delay_min"] > 10).astype("int8")

    # Restaurants table
    rest = pd.DataFrame({"restaurant_id": df["restaurant_id"].unique()})
    m = len(rest)
    rest["cuisine_primary"] = rng.choice(list(CUISINES), m)
    rest["avg_prep_time_min"] = rng.normal(15, 4, m).clip(6, 35).astype("float32")
    rest["kitchen_capacity"] = rng.integers(3, 16, m).astype("int16")
    rest["rating"] = rng.uniform(3.2, 4.9, m).round(1).astype("float32")
    rest["is_cloud_kitchen"] = rng.random(m) < 0.25

    # Order value: log-normal scaled by cuisine
    cuisine = df[["restaurant_id"]].merge(rest[["restaurant_id", "cuisine_primary"]],
                                          on="restaurant_id", how="left")["cuisine_primary"]
    mult = cuisine.map(CUISINES).to_numpy(dtype=float)
    value = 380 * mult * rng.lognormal(0, 0.55, n)
    df["order_value_inr"] = np.clip(value, 80, 4500).astype("float32")

    # prep_logs
    accepted = df["order_placed_at"] + pd.to_timedelta(rng.uniform(0.5, 3, n), unit="m")
    ready = df["picked_up_at"] - pd.to_timedelta(rng.uniform(1, 6, n), unit="m")
    ready = ready.mask(rng.random(n) < 0.03)  # ~3% merchant forgot to tap
    long_wait = (df["picked_up_at"] - df["order_placed_at"]) > pd.Timedelta(minutes=20)
    is_delay = rng.random(n) < np.where(long_wait, 0.6, 0.1)
    notes = np.where(is_delay, rng.choice(DELAY_NOTES, n), rng.choice(NORMAL_NOTES, n))
    prep = pd.DataFrame({
        "order_id": df["order_id"], "accepted_at": accepted,
        "food_ready_at": ready, "kitchen_note": notes,
    })
    return df, rest, prep


def main() -> None:
    """Build and save the tables to data/processed/."""
    from orderpulse.data.cleaning import clean_orders
    from orderpulse.data.loaders import load_orders_raw

    orders, rest, prep = enrich(clean_orders(load_orders_raw()))
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    orders.to_parquet(out / "orders.parquet", index=False)
    rest.to_parquet(out / "restaurants.parquet", index=False)
    prep.to_parquet(out / "prep_logs.parquet", index=False)
    print("orders", orders.shape, "| restaurants", rest.shape, "| prep_logs", prep.shape)
    print("SLA breach rate:", round(float(orders["sla_breach"].mean()), 3))


if __name__ == "__main__":
    main()