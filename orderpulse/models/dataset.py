"""Day 7: OrderDataset, collate_fn and DataLoader helper."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from orderpulse.features.prepare import CAT_COLS

PROC = Path("data/processed")


def load_encoders(path: str | Path = "artifacts/encoders.json") -> dict[str, Any]:
    """Read id maps, dense scaling stats and cardinalities saved by prepare.py."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)  # type: ignore[no-any-return]


def load_note_table() -> tuple[dict[str, int], np.ndarray]:
    """Return (note -> row index, matrix [n_notes + 1, 384]); last row is all zeros."""
    emb = pd.read_parquet(PROC / "note_embeddings.parquet")
    matrix = np.vstack(emb["embedding"].to_numpy()).astype("float32")
    matrix = np.vstack([matrix, np.zeros((1, matrix.shape[1]), dtype="float32")])
    return {n: i for i, n in enumerate(emb["kitchen_note"])}, matrix


def load_table() -> pd.DataFrame:
    """model_table plus the kitchen note of each order."""
    df = pd.read_parquet(PROC / "model_table.parquet")
    prep = pd.read_parquet(PROC / "prep_logs.parquet", columns=["order_id", "kitchen_note"])
    df["order_id"] = df["order_id"].astype(str)
    prep["order_id"] = prep["order_id"].astype(str)
    return df.merge(prep, on="order_id", how="left")


class OrderDataset(Dataset):  # type: ignore[type-arg]
    """One split of the model table as ready-made tensors.

    Each item is a dict: cat [10] int64, dense [D] float32, text [384] float32,
    y_reg (delay minutes) and y_cls (SLA breach 0/1).
    """

    def __init__(self, split: str, enc: dict[str, Any] | None = None,
                 table: pd.DataFrame | None = None) -> None:
        enc = enc or load_encoders()
        df = table if table is not None else load_table()
        df = df[df["split"] == split].reset_index(drop=True)

        cols = enc["dense_cols"]
        mean = np.array([enc["dense_stats"][c]["mean"] for c in cols], dtype="float32")
        std = np.array([enc["dense_stats"][c]["std"] for c in cols], dtype="float32")
        dense = (df[cols].astype("float32").to_numpy() - mean) / std

        note_index, matrix = load_note_table()
        note_idx = df["kitchen_note"].map(note_index).fillna(len(note_index)).astype("int64")

        self.cat = torch.from_numpy(df[[f"{c}_idx" for c in CAT_COLS]].to_numpy().astype("int64"))
        self.dense = torch.from_numpy(dense.astype("float32"))
        self.note_idx = torch.from_numpy(note_idx.to_numpy())
        self.note_matrix = torch.from_numpy(matrix)
        self.y_reg = torch.from_numpy(df["delay_min"].to_numpy().astype("float32"))
        self.y_cls = torch.from_numpy(df["sla_breach"].to_numpy().astype("float32"))

    def __len__(self) -> int:
        return len(self.y_reg)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "cat": self.cat[i], "dense": self.dense[i],
            "text": self.note_matrix[self.note_idx[i]],
            "y_reg": self.y_reg[i], "y_cls": self.y_cls[i],
        }


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack a list of item dicts into one batch dict."""
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def make_loader(ds: OrderDataset, batch_size: int, shuffle: bool,
                num_workers: int = 0) -> DataLoader:  # type: ignore[type-arg]
    """DataLoader with custom collate, pin_memory on GPU, drop_last when training.

    drop_last avoids a final batch of size 1, which BatchNorm cannot handle.
    """
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(), collate_fn=collate,
        drop_last=shuffle, persistent_workers=num_workers > 0,
    )