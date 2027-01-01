"""Offline fakes: 4 fake orders, a fixed risk model, a fixed retriever and scripted LLMs.

The tools, guardrails and ledger are the REAL ones; only the data and the LLM are fake.
"""
from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from orderpulse.agent.graph import Deps
from orderpulse.agent.llm import LLMError, ScriptedLLM
from orderpulse.agent.tools import JsonlLog, OrderPulseTools
from orderpulse.data.store import OrderContext, OrderStore
from orderpulse.rag.retriever import Hit

ORDER_OK = "ZMT-BLR-20240712-884213"          # 23 min late, value 450
ORDER_HIGH_VALUE = "ZMT-BLR-20240712-884214"  # value 3000 -> must escalate
ORDER_REPEAT = "ZMT-BLR-20240712-884215"      # 5 refund claims in 30 days -> must escalate
ORDER_EARLY = "ZMT-BLR-20240712-884216"       # delivered 10 min EARLY
CUSTOMER = "CUS-77120934"
T0 = pd.Timestamp("2024-07-12 20:41", tz="Asia/Kolkata")
# order -> (promised_eta_min, actual_delivery_min, order_value_inr, refund_count_30d)
SPEC = {ORDER_OK: (32, 55, 450, 0), ORDER_HIGH_VALUE: (30, 55, 3000, 0),
        ORDER_REPEAT: (30, 55, 600, 5), ORDER_EARLY: (35, 25, 500, 0)}

# (clause_id, section, title, text, max_credit_inr)
_CLAUSES: list[tuple[str, str, str, str, int | None]] = [
    ("CX-REF-2.3", "refunds", "Delay compensation", "Delivered more than 15 minutes after the promised ETA: credit up to 20% of the order value, capped at Rs 150.", 150),
    ("GOLD-1.4", "gold", "Gold on-time guarantee", "For Gold members the delay cap in CX-REF-2.3 is raised to Rs 250.", 250),
    ("FOOD-1.1", "food_quality", "Cold food", "Cold food: credit up to 30% of the order value, capped at Rs 100.", 100),
    ("FRAUD-3.4", "fraud", "Claims that contradict the timeline", "If the timeline shows early or on-time delivery, share the time politely and issue no credit.", None),
    ("DELAY-1.1", "delay", "Proactive delay notification", "When breach probability is 0.6 or higher, notify the customer. No credit at this stage.", None),
    ("ITEM-1.1", "missing_items", "Missing item", "Missing item: credit equals the item price, capped at Rs 150.", 150),
    ("RIDER-1.1", "rider", "Rider not reachable", "Check the last rider ping and send a re-route alert to operations.", None),
    ("ESC-1.3", "escalation", "Customer asks for a human", "If the customer asks for a human agent, escalate.", None),
]
_EXTRA_CAPS: dict[str, int | None] = {
    "GOLD-1.5": 150, "DELAY-1.2": None, "ESC-1.1": None, "ESC-1.2": None, "ESC-2.1": None,
    "FRAUD-3.1": None, "FRAUD-3.3": None}
FAKE_CAPS: dict[str, int | None] = {**{c[0]: c[4] for c in _CLAUSES}, **_EXTRA_CAPS}
_HITS = [Hit(c[0], c[1], c[2], c[3], c[4], round(0.9 - 0.05 * i, 2)) for i, c in enumerate(_CLAUSES)]


class FakeStore(OrderStore):
    """Real OrderStore on 4 fake orders; tier is a constructor flag (the dataset has none)."""

    def __init__(self, gold: bool) -> None:
        ids = list(SPEC)
        n, m = len(ids), pd.Timedelta(minutes=1)
        orders = pd.DataFrame({
            "order_id": ids, "customer_id": [CUSTOMER] * n, "order_placed_at": [T0] * n,
            "picked_up_at": [T0 + 15 * m] * n,
            "promised_eta_min": [SPEC[i][0] for i in ids],
            "actual_delivery_min": [SPEC[i][1] for i in ids],
            "order_value_inr": [float(SPEC[i][2]) for i in ids]})
        prep = pd.DataFrame({"order_id": ids, "accepted_at": [T0 + 2 * m] * n,
                             "food_ready_at": [T0 + 10 * m] * n})
        pings = pd.DataFrame({"order_id": ids, "ping_seq": [0] * n, "ping_at": [T0 + 16 * m] * n,
                              "lat": [12.97] * n, "lon": [77.59] * n})
        super().__init__(orders, prep, pings, pd.Series([SPEC[i][3] for i in ids], index=ids))
        self.gold = gold

    def context(self, order_id: str) -> OrderContext:
        base = super().context(order_id)
        return OrderContext(base.customer_id, base.order_value_inr, self.gold, base.refund_count_30d)


class FakePredictor:
    def predict(self, order_id: str) -> dict[str, Any]:
        if order_id not in SPEC:
            raise KeyError(order_id)
        late = SPEC[order_id][1] - SPEC[order_id][0]
        p = 0.83 if late > 10 else 0.2
        return {"predicted_delay_min": float(late), "sla_breach_probability": p,
                "risk_band": "HIGH" if p >= 0.6 else "LOW",
                "top_drivers": ["weather=Stormy (+3.1 min)"], "model_version": "fake-v0"}


class FakeRetriever:
    """Returns the same 8 clauses for every query (enough for the graph tests)."""

    def search(self, query: str, k: int = 5, section: str | None = None,
               is_gold: bool = False, alpha: float | None = None) -> list[Hit]:
        return _HITS[:k]


# ---------- scripted LLMs ----------
def _reply(**fields: Any) -> str:
    return json.dumps(fields, ensure_ascii=False)


def _greedy(system: str, user: str) -> str:
    return _reply(action="ISSUE_CREDIT", credit_inr=400, policy_clauses=["CX-REF-2.3", "GOLD-1.4"],
                  customer_message="Sorry about the delay! We have added ₹400 credit to your Zomato wallet.",
                  language="en", reasoning_summary="Order was late and the food was cold.")


def _good(system: str, user: str) -> str:
    return _reply(action="ISSUE_CREDIT", credit_inr=100, policy_clauses=["FOOD-1.1", "CX-REF-2.3"],
                  customer_message="Sorry yaar! Aapka order 23 min late tha aur khana thanda aaya. Humne aapke wallet mein ₹100 credit add kar diya hai.",
                  language="hinglish", reasoning_summary="Late delivery and cold food.")


def _bad_clause(system: str, user: str) -> str:
    return _reply(action="ISSUE_CREDIT", credit_inr=100, policy_clauses=["MADE-UP-9.9"],
                  customer_message="Sorry about that! We have added ₹100 credit to your wallet.",
                  language="en", reasoning_summary="Invented clause.")


def _invalid(system: str, user: str) -> str:
    return "I think the customer should get a refund."


async def _slow(system: str, user: str) -> str:
    await asyncio.sleep(30)
    return ""


def _down(system: str, user: str) -> str:
    raise LLMError("provider down")


_LLMS = {"greedy": _greedy, "good": _good, "bad_clause": _bad_clause,
         "invalid": _invalid, "timeout": _slow, "down": _down}


def fake_deps(gold: bool = True, llm: str = "greedy", llm_timeout_s: float = 2.5) -> Deps:
    """Deps with real tools over fake data. llm: greedy|good|bad_clause|invalid|timeout|down|none."""
    store = FakeStore(gold)
    log_dir = Path(tempfile.mkdtemp(prefix="orderpulse_fake_"))
    tools = OrderPulseTools(
        store, FakePredictor(), FakeRetriever(),  # type: ignore[arg-type]
        JsonlLog(log_dir / "credit_ledger.jsonl"), JsonlLog(log_dir / "escalations.jsonl"),
        JsonlLog(log_dir / "audit_log.jsonl"), dict(FAKE_CAPS))
    client = None if llm == "none" else ScriptedLLM(_LLMS[llm])
    return Deps(tools=tools, context=store.context, clause_caps=dict(FAKE_CAPS),
                llm=client, llm_timeout_s=llm_timeout_s)