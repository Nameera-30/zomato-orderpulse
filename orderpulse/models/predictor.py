"""Day 13: serve the promoted OrderPulseNet for one order id (calibrated probability)."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.special import expit

from orderpulse.features.prepare import CAT_COLS
from orderpulse.models.dataset import OrderDataset, load_table
from orderpulse.models.registry import ModelRegistry

DRIVER_CATS = ["weather", "traffic_density", "vehicle_type", "order_type",
               "city_type", "meal_slot", "city"]
SKIP_DENSE = {"hour_sin", "hour_cos", "rider_speed_missing"}
HIGH_P = 0.6  # DELAY-1.1: notify proactively when p >= 0.6


def risk_band(p: float, tau: float) -> str:
    """HIGH at p >= 0.6, MEDIUM at p >= the cost-optimal threshold, else LOW."""
    if p >= HIGH_P:
        return "HIGH"
    return "MEDIUM" if p >= min(tau, HIGH_P) else "LOW"


def _fmt(v: Any) -> str:
    return f"{v:.1f}" if isinstance(v, (float, np.floating)) else str(v)


class RiskPredictor:
    """Loads the promoted model once; predict(order_id) returns calibrated risk."""

    def __init__(self, version: str | None = None) -> None:
        reg = ModelRegistry()
        self.version = version or reg.promoted() or ""
        self.model, self.config, self.cal, enc = reg.load(self.version or None)
        self.dense_cols: list[str] = enc["dense_cols"]
        table = load_table()
        self.raw = table.assign(order_id=table["order_id"].astype(str)).set_index("order_id")
        self.pos: dict[str, tuple[OrderDataset, int]] = {}
        for split in ("train", "val", "test"):
            ds = OrderDataset(split, enc, table)
            ids = table.loc[table["split"] == split, "order_id"].astype(str).tolist()
            for i, oid in enumerate(ids):
                self.pos[oid] = (ds, i)

    @torch.no_grad()
    def predict(self, order_id: str) -> dict[str, Any]:
        if order_id not in self.pos:
            raise KeyError(order_id)
        ds, i = self.pos[order_id]
        text = ds.note_matrix[ds.note_idx[i]]
        delay, logit = self.model(
            {"cat": ds.cat[i][None], "dense": ds.dense[i][None], "text": text[None]})
        p = float(expit(float(logit.item()) / self.cal["T"] + self.cal["bias"]))
        return {
            "predicted_delay_min": round(float(delay.item()), 1),
            "sla_breach_probability": round(p, 4),
            "risk_band": risk_band(p, float(self.cal["tau_star"])),
            "top_drivers": self._drivers(order_id, ds, i),
            "model_version": self.version,
        }

    @torch.no_grad()
    def _drivers(self, order_id: str, ds: OrderDataset, i: int) -> list[str]:
        """Occlusion: neutralise one feature at a time, see how much predicted delay drops."""
        dense_names = [c for c in self.dense_cols if c not in SKIP_DENSE]
        g = len(DRIVER_CATS) + len(dense_names)
        cat = ds.cat[i][None].repeat(g + 1, 1)
        den = ds.dense[i][None].repeat(g + 1, 1)
        txt = ds.note_matrix[ds.note_idx[i]][None].repeat(g + 1, 1)
        for j, c in enumerate(DRIVER_CATS):
            cat[1 + j, CAT_COLS.index(c)] = 0  # index 0 = 'unknown' (zero embedding)
        for j, c in enumerate(dense_names):
            den[1 + len(DRIVER_CATS) + j, self.dense_cols.index(c)] = 0.0  # train mean
        delay, _ = self.model({"cat": cat, "dense": den, "text": txt})
        contrib = (delay[0] - delay[1:]).tolist()
        row = self.raw.loc[order_id]
        labels = ([f"{c}={row[c]}" for c in DRIVER_CATS]
                  + [f"{c}={_fmt(row[c])}" for c in dense_names])
        ranked = sorted(zip(contrib, labels), reverse=True)
        return [f"{lab} (+{c:.1f} min)" for c, lab in ranked[:3] if c > 0.3]