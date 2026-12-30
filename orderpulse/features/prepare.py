"""Day 5: impute, time-based split, encoding maps, memory optimisation.

Reads data/processed/features.parquet and writes:
  data/processed/model_table.parquet  (typed, split, with *_idx columns)
  artifacts/encoders.json             (id maps, scaling stats, medians)
All statistics are fitted on the TRAIN split only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CAT_COLS = ["restaurant_id", "zone_id", "rider_id", "city", "weather",
            "traffic_density", "vehicle_type", "order_type", "city_type", "meal_slot"]
NUM_IMPUTE = ["rider_age", "rider_rating", "multiple_deliveries",
              "rider_last_speed_kmph", "kitchen_capacity", "avg_prep_time_min"]
DENSE_COLS = ["distance_km", "promised_eta_min", "order_value_inr", "rider_age",
              "rider_rating", "multiple_deliveries", "kitchen_capacity",
              "avg_prep_time_min", "hour_sin", "hour_cos", "day_of_week",
              "is_weekend", "is_match_window", "is_festival", "kitchen_load_30m",
              "zone_density_60m", "kitchen_load_ratio", "refund_count_30d",
              "rider_last_speed_kmph", "rider_speed_missing"]
TRAFFIC_ORDER = ["Low", "Medium", "High", "Jam"]
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15


def time_split(df: pd.DataFrame) -> pd.Series:
    """Label rows train/val/test by DATE: first 70% of days, next 15%, last 15%."""
    day = df["order_placed_at"].dt.normalize()
    days = day.drop_duplicates().sort_values().reset_index(drop=True)
    i_val = int(len(days) * TRAIN_FRAC)
    i_test = int(len(days) * (TRAIN_FRAC + VAL_FRAC))
    split = np.where(day < days.iloc[i_val], "train",
                     np.where(day < days.iloc[i_test], "val", "test"))
    return pd.Series(split, index=df.index)


def impute(df: pd.DataFrame, is_train: pd.Series) -> pd.DataFrame:
    """Median per (city, weather) for numerics; 'unknown' for categoricals.

    Medians come from train rows only; groups with no train data fall back to
    the global train median.
    """
    out = df.copy()
    out["rider_speed_missing"] = out["rider_last_speed_kmph"].isna()
    for c in CAT_COLS:
        out[c] = out[c].astype("object").fillna("unknown").astype(str)
    keys = ["city", "weather"]
    for c in NUM_IMPUTE:
        col = out[c].astype(float)
        part = pd.DataFrame({"city": out.loc[is_train, "city"],
                             "weather": out.loc[is_train, "weather"],
                             "m": col[is_train]})
        med = part.groupby(keys)["m"].median().rename("med").reset_index()
        per_row = out[keys].merge(med, on=keys, how="left")["med"].to_numpy()
        fallback = np.where(np.isnan(per_row), col[is_train].median(), per_row)
        out[c] = col.fillna(pd.Series(fallback, index=out.index))
    return out


def fit_encoders(train: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Map every category to an integer; index 0 is reserved for 'unknown'."""
    maps: dict[str, dict[str, int]] = {}
    for c in CAT_COLS:
        values = TRAFFIC_ORDER if c == "traffic_density" else sorted(train[c].unique())
        values = [v for v in values if v != "unknown"]
        maps[c] = {"unknown": 0, **{v: i + 1 for i, v in enumerate(values)}}
    return maps


def apply_encoders(df: pd.DataFrame, maps: dict[str, dict[str, int]]) -> pd.DataFrame:
    """Add <col>_idx columns; values never seen in train become 0 (unknown)."""
    out = df.copy()
    for c, m in maps.items():
        out[f"{c}_idx"] = out[c].map(m).fillna(0).astype("int32")
    return out


def fit_dense_stats(train: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Mean/std of each dense feature on train, for standardising later."""
    stats = {}
    for c in DENSE_COLS:
        s = train[c].astype(float)
        std = float(s.std())
        stats[c] = {"mean": float(s.mean()), "std": std if std > 0 else 1.0}
    return stats


def naive_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """What pandas would hold by default: object strings, float64, int64."""
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            out[c] = s.astype(object)
        elif pd.api.types.is_float_dtype(s):
            out[c] = s.astype("float64")
        elif pd.api.types.is_integer_dtype(s):
            out[c] = s.astype("int64")
        elif pd.api.types.is_string_dtype(s):
            out[c] = s.astype(object)
    return out


def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    """float64 -> float32, ints downcast, low-cardinality strings -> category."""
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if (isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(s)
                or pd.api.types.is_datetime64_any_dtype(s)):
            continue
        if pd.api.types.is_float_dtype(s):
            out[c] = s.astype("float32")
        elif pd.api.types.is_integer_dtype(s):
            out[c] = pd.to_numeric(s, downcast="integer")
        elif pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s):
            if s.nunique() < 0.5 * len(s):
                out[c] = s.astype("category")
    return out


def main() -> None:
    """Build model_table.parquet and artifacts/encoders.json."""
    proc = Path("data/processed")
    df = (pd.read_parquet(proc / "features.parquet")
          .sort_values("order_placed_at").reset_index(drop=True))
    df["split"] = time_split(df)
    is_train = df["split"] == "train"

    df = impute(df, is_train)
    train = df[is_train]
    maps = fit_encoders(train)
    df = apply_encoders(df, maps)
    stats = fit_dense_stats(train)

    before = int(naive_dtypes(df).memory_usage(deep=True).sum())
    df = optimize_memory(df)
    after = int(df.memory_usage(deep=True).sum())
    print(f"memory: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB "
          f"({100 * (1 - after / before):.0f}% smaller, target >= 60%)")

    df.to_parquet(proc / "model_table.parquet", index=False)
    Path("artifacts").mkdir(exist_ok=True)
    enc = {
        "maps": maps,
        "cardinality": {c: len(m) for c, m in maps.items()},
        "dense_cols": DENSE_COLS,
        "dense_stats": stats,
        "global_medians": {c: float(train[c].median()) for c in NUM_IMPUTE},
    }
    with open("artifacts/encoders.json", "w", encoding="utf-8") as f:
        json.dump(enc, f, indent=1)

    for k in ("train", "val", "test"):
        part = df[df["split"] == k]
        print(f"{k:5s} rows={len(part):6d} "
              f"{part['order_placed_at'].min().date()} -> {part['order_placed_at'].max().date()} "
              f"| breach={float(part['sla_breach'].mean()):.3f}")
    print("NaNs left in dense cols:", int(df[DENSE_COLS].isna().sum().sum()))


if __name__ == "__main__":
    main()