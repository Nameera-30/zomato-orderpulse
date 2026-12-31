"""Day 13: read-only order lookups for the agent tools (stand-in for the live order system)."""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROC = Path("data/processed")
GOLD_EVERY_N = 5  # simulated: 1 customer in 5 is Gold (the dataset has no membership data)


class OrderNotFoundError(KeyError):
    """Raised when an order id is not in the store."""


def is_gold_customer(customer_id: str) -> bool:
    """Stable simulated tier. crc32 is the same on every run; Python's hash() is not."""
    return zlib.crc32(customer_id.encode("utf-8")) % GOLD_EVERY_N == 0


@dataclass(frozen=True)
class OrderContext:
    """Facts the guardrails need about an order, read from records, never from chat text."""

    customer_id: str
    order_value_inr: float
    is_gold: bool
    refund_count_30d: int


def _py(ts: Any) -> datetime | None:
    return None if pd.isna(ts) else pd.Timestamp(ts).to_pydatetime()


class OrderStore:
    """In-memory lookups over orders, prep logs, last rider ping and refund counts."""

    def __init__(self, orders: pd.DataFrame, prep_logs: pd.DataFrame,
                 pings: pd.DataFrame, refund_counts: pd.Series) -> None:
        self.orders = orders.set_index("order_id", drop=False)
        self.prep = prep_logs.set_index("order_id")
        last = pings.sort_values(["order_id", "ping_seq"]).groupby("order_id").tail(1)
        self.last_ping = last.set_index("order_id")
        self.refunds = refund_counts

    @classmethod
    def load(cls, proc: Path = PROC) -> "OrderStore":
        cols = ["order_id", "customer_id", "order_placed_at", "picked_up_at",
                "promised_eta_min", "actual_delivery_min", "order_value_inr"]
        orders = pd.read_parquet(proc / "orders.parquet", columns=cols)
        prep = pd.read_parquet(proc / "prep_logs.parquet",
                               columns=["order_id", "accepted_at", "food_ready_at"])
        pings = pd.read_parquet(proc / "rider_pings.parquet")
        feats = pd.read_parquet(proc / "features.parquet",
                                columns=["order_id", "refund_count_30d"])
        return cls(orders, prep, pings, feats.set_index("order_id")["refund_count_30d"])

    def order(self, order_id: str) -> pd.Series:
        if order_id not in self.orders.index:
            raise OrderNotFoundError(order_id)
        return self.orders.loc[order_id]

    def context(self, order_id: str) -> OrderContext:
        o = self.order(order_id)
        cid = str(o["customer_id"])
        return OrderContext(cid, float(o["order_value_inr"]), is_gold_customer(cid),
                            int(self.refunds.get(order_id, 0)))

    def timeline(self, order_id: str) -> dict[str, Any]:
        """Timestamps for one order plus how late it was versus the promised ETA."""
        o = self.order(order_id)
        placed = pd.Timestamp(o["order_placed_at"])
        delivered = placed + pd.Timedelta(minutes=float(o["actual_delivery_min"]))
        promised = placed + pd.Timedelta(minutes=float(o["promised_eta_min"]))
        prep = self.prep.loc[order_id] if order_id in self.prep.index else None
        ping = self.last_ping.loc[order_id] if order_id in self.last_ping.index else None
        return {
            "order_id": order_id,
            "placed_at": placed.to_pydatetime(),
            "accepted_at": _py(prep["accepted_at"]) if prep is not None else None,
            "food_ready_at": _py(prep["food_ready_at"]) if prep is not None else None,
            "picked_up_at": _py(o["picked_up_at"]),
            "delivered_at": delivered.to_pydatetime(),
            "promised_eta_at": promised.to_pydatetime(),
            "minutes_late": round((delivered - promised).total_seconds() / 60, 1),
            "last_ping_at": _py(ping["ping_at"]) if ping is not None else None,
            "last_ping_lat": float(ping["lat"]) if ping is not None else None,
            "last_ping_lon": float(ping["lon"]) if ping is not None else None,
        }