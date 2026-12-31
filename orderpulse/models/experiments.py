"""Day 9: loss, pos_weight and lambda sweeps plus ablations -> reports/sweep.csv.

Choices are made on the VALIDATION split. The test split is used once, on Day 10.
"""
from __future__ import annotations

import argparse
import contextlib
import io
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from orderpulse.features.prepare import CAT_COLS
from orderpulse.models.dataset import OrderDataset, load_encoders, load_table
from orderpulse.models.inference import predict_arrays
from orderpulse.models.trainer import TrainConfig, Trainer

OUT = Path("reports/sweep.csv")
ID_COLS = ["restaurant_id", "zone_id", "rider_id"]
MSE_LIKE = 1e6  # Huber with a huge delta equals 0.5 * MSE

# (name, group, TrainConfig overrides, pos_weight multiplier, one-hot ids?)
RUNS: list[tuple[str, str, dict[str, Any], float, bool]] = [
    ("huber_d2", "huber_delta", {"huber_delta": 2.0}, 1.0, False),
    ("huber_d5", "huber_delta", {"huber_delta": 5.0}, 1.0, False),
    ("huber_d8", "huber_delta", {"huber_delta": 8.0}, 1.0, False),
    ("huber_d12", "huber_delta", {"huber_delta": 12.0}, 1.0, False),
    ("mse", "huber_delta", {"huber_delta": MSE_LIKE}, 1.0, False),
    ("posw_x0", "pos_weight", {}, 0.0, False),  # 0.0 means unweighted (w+ = 1)
    ("posw_x0.5", "pos_weight", {}, 0.5, False),
    ("posw_x2", "pos_weight", {}, 2.0, False),
    ("lcls_1", "lambda_cls", {"lambda_cls": 1.0}, 1.0, False),
    ("lcls_10", "lambda_cls", {"lambda_cls": 10.0}, 1.0, False),
    ("no_text", "ablation", {"use_text": False}, 1.0, False),
    ("one_hot_ids", "ablation", {}, 1.0, True),
]


def set_pos_weight(trainer: Trainer, mult: float) -> float:
    """Scale the class weight w+ = N_neg/N_pos by `mult` (0 means w+ = 1)."""
    w = trainer.pos_weight * mult if mult > 0 else 1.0
    trainer.cls_loss = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([w], device=trainer.device))
    return float(w)


def use_one_hot_ids(trainer: Trainer, enc: dict[str, Any]) -> None:
    """Ablation: swap the 3 ID embeddings for frozen one-hot lookups (identity matrices)."""
    m = trainer.model
    for i, c in enumerate(CAT_COLS):
        if c in ID_COLS:
            k = enc["cardinality"][c]
            m.embeds[i] = nn.Embedding.from_pretrained(
                torch.eye(k), freeze=True, padding_idx=0)
    n_in = (sum(e.embedding_dim for e in m.embeds) + len(enc["dense_cols"])
            + (32 if trainer.cfg.use_text else 0))
    m.trunk[0] = nn.Linear(n_in, 256)
    m.to(trainer.device)
    c = trainer.cfg  # the optimizer must see the new parameters
    trainer.opt = torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad],
        lr=c.lr, weight_decay=c.weight_decay)
    trainer.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        trainer.opt, factor=0.5, patience=2)


def slice_mask(df: pd.DataFrame) -> np.ndarray:
    """Hard slice: Stormy weather OR festival day."""
    return ((df["weather"].astype(str) == "Stormy")
            | df["is_festival"].astype(bool)).to_numpy()


def run_one(name: str, group: str, over: dict[str, Any], mult: float, one_hot: bool,
            epochs: int, enc: dict[str, Any], train_ds: OrderDataset,
            val_ds: OrderDataset, val_df: pd.DataFrame) -> dict[str, Any]:
    cfg = replace(TrainConfig(run_name=name, epochs=epochs), **over)
    trainer = Trainer(cfg, train_ds, val_ds, enc)
    w = set_pos_weight(trainer, mult)
    if one_hot:
        use_one_hot_ids(trainer, enc)
    with contextlib.redirect_stdout(io.StringIO()):  # hide per-epoch lines
        best = trainer.fit()
    pred = predict_arrays(trainer.model, val_ds)
    err = pred["delay"] - pred["y_reg"]
    sl = slice_mask(val_df)
    return {
        "run": name, "group": group, "huber_delta": cfg.huber_delta,
        "pos_weight": round(w, 2), "lambda_cls": cfg.lambda_cls,
        "use_text": cfg.use_text, "one_hot_ids": one_hot,
        "best_epoch": best["best_epoch"],
        "val_MAE": best["MAE"], "val_RMSE": best["RMSE"],
        "val_PR_AUC": best["PR_AUC"], "val_F1": best["F1"],
        "slice_MAE": float(np.abs(err[sl]).mean()),
        "slice_RMSE": float(np.sqrt((err[sl] ** 2).mean())),
        "slice_n": int(sl.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()

    enc, table = load_encoders(), load_table()
    train_ds = OrderDataset("train", enc, table)
    val_ds = OrderDataset("val", enc, table)
    val_df = table[table["split"] == "val"].reset_index(drop=True)
    OUT.parent.mkdir(exist_ok=True)
    done = set(pd.read_csv(OUT)["run"]) if OUT.exists() else set()

    for name, group, over, mult, one_hot in RUNS:
        if name in done:
            print(f"skip {name} (already done)")
            continue
        print(f"running {name} ...", flush=True)
        row = run_one(name, group, over, mult, one_hot, args.epochs,
                      enc, train_ds, val_ds, val_df)
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(f"  MAE {row['val_MAE']:.3f} | RMSE {row['val_RMSE']:.3f} | "
              f"PR-AUC {row['val_PR_AUC']:.3f} | slice MAE {row['slice_MAE']:.3f}")

    cols = ["run", "huber_delta", "pos_weight", "lambda_cls", "best_epoch", "val_MAE",
            "val_RMSE", "val_PR_AUC", "val_F1", "slice_MAE", "slice_RMSE"]
    print("\n" + pd.read_csv(OUT)[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()