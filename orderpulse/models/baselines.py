"""Day 6 baselines: Ridge/Logistic and LightGBM. This is the bar OrderPulseNet must beat."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_recall_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from orderpulse.features.prepare import CAT_COLS, DENSE_COLS

SMALL_CATS = ["weather", "traffic_density", "vehicle_type", "order_type",
              "city_type", "meal_slot"]
IDX_COLS = [f"{c}_idx" for c in CAT_COLS]
SEED = 42


def linear_x(df: pd.DataFrame) -> pd.DataFrame:
    """Dense features as float32 plus small categoricals as strings."""
    x = df[DENSE_COLS + SMALL_CATS].copy()
    x[DENSE_COLS] = x[DENSE_COLS].astype("float32")
    x[SMALL_CATS] = x[SMALL_CATS].astype(str)
    return x


def gbm_x(df: pd.DataFrame) -> pd.DataFrame:
    """Dense features plus integer category codes (LightGBM categoricals)."""
    x = df[DENSE_COLS + IDX_COLS].copy()
    x[DENSE_COLS] = x[DENSE_COLS].astype("float32")
    x[IDX_COLS] = x[IDX_COLS].astype("int32")
    return x


def make_prep() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), DENSE_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), SMALL_CATS),
    ])


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold with the highest F1 (chosen on validation data)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[int(np.argmax(f1))])


def score(y_reg, p_reg, y_cls, p_cls, thr) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_reg, p_reg)),
        "RMSE": float(np.sqrt(mean_squared_error(y_reg, p_reg))),
        "PR_AUC": float(average_precision_score(y_cls, p_cls)),
        "F1": float(f1_score(y_cls, p_cls >= thr)),
        "threshold": thr,
    }


def main() -> None:
    df = pd.read_parquet("data/processed/model_table.parquet")
    parts = {k: df[df["split"] == k] for k in ("train", "val", "test")}
    yr = {k: v["delay_min"].to_numpy(float) for k, v in parts.items()}
    yc = {k: v["sla_breach"].to_numpy(int) for k, v in parts.items()}
    results: dict[str, dict[str, float]] = {}

    # 1) Ridge + Logistic
    xl = {k: linear_x(v) for k, v in parts.items()}
    reg = make_pipeline(make_prep(), Ridge(alpha=1.0)).fit(xl["train"], yr["train"])
    clf = make_pipeline(make_prep(), LogisticRegression(max_iter=2000)).fit(xl["train"], yc["train"])
    thr = best_threshold(yc["val"], clf.predict_proba(xl["val"])[:, 1])
    results["linear"] = score(yr["test"], reg.predict(xl["test"]),
                              yc["test"], clf.predict_proba(xl["test"])[:, 1], thr)

    # 2) LightGBM
    xg = {k: gbm_x(v) for k, v in parts.items()}
    common = dict(n_estimators=600, learning_rate=0.05, num_leaves=31,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  random_state=SEED, verbose=-1)
    stop = [lgb.early_stopping(30, verbose=False)]
    greg = lgb.LGBMRegressor(**common).fit(
        xg["train"], yr["train"], eval_set=[(xg["val"], yr["val"])],
        categorical_feature=IDX_COLS, callbacks=stop)
    gclf = lgb.LGBMClassifier(**common).fit(
        xg["train"], yc["train"], eval_set=[(xg["val"], yc["val"])],
        categorical_feature=IDX_COLS, callbacks=stop)
    thr = best_threshold(yc["val"], gclf.predict_proba(xg["val"])[:, 1])
    results["lightgbm"] = score(yr["test"], greg.predict(xg["test"]),
                                yc["test"], gclf.predict_proba(xg["test"])[:, 1], thr)

    table = pd.DataFrame(results).T.round(3)
    print(table.to_string())
    best = min(r["MAE"] for r in results.values())
    print(f"\nBest baseline test MAE: {best:.3f} min")
    print(f"OrderPulseNet must reach MAE <= {0.92 * best:.3f} (8% better) to pass the Week 2 gate")
    Path("reports").mkdir(exist_ok=True)
    with open("reports/baselines.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()