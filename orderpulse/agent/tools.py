"""Day 13: the four agent tools with strict Pydantic v2 schemas (PRD A.1).

The LLM can only call these functions. Facts come from tool results, and the credit ceiling
is enforced in code (guardrails.compute_final_credit), never trusted from the model.
"""
from __future__ import annotations

import asyncio
import json
import re
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from orderpulse.agent.guardrails import compute_final_credit
from orderpulse.data.store import OrderStore
from orderpulse.models.predictor import RiskPredictor
from orderpulse.rag.retriever import HybridRetriever

ORDER_ID = r"^ZMT-[A-Z]+-\d{8}-\d{6}$"
CLAUSE_ID = re.compile(r"[A-Z]+-[A-Z]*-?\d+(\.\d+)?")
Section = Literal["refunds", "delay", "food_quality", "gold", "fraud", "escalation",
                  "missing_items", "rider", "cancellation", "communication",
                  "payments", "surge"]
Action = Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
Taken = Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE", "NONE"]
Status = Literal["executed", "clamped", "escalated", "rejected"]


class ToolError(Exception):
    """A tool could not do its job (for example, unknown order). The agent should escalate."""


class UnknownToolError(ToolError):
    """The model asked for a tool that is not whitelisted."""


# ---------- argument schemas (what the LLM must send) ----------
class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PredictRiskArgs(_Args):
    order_id: str = Field(pattern=ORDER_ID)


class TimelineArgs(_Args):
    order_id: str = Field(pattern=ORDER_ID)


class SearchPolicyArgs(_Args):
    query: str = Field(min_length=3, max_length=300)
    k: int = Field(default=5, ge=1, le=10)
    section: Section | None = None
    is_gold: bool = False


class ExecuteActionArgs(_Args):
    order_id: str = Field(pattern=ORDER_ID)
    action: Action
    credit_inr: int = Field(default=0, ge=0, le=500)
    message: str = Field(min_length=5, max_length=600)
    clause_ids: list[str] = Field(min_length=1)

    @field_validator("clause_ids")
    @classmethod
    def _clause_format(cls, v: list[str]) -> list[str]:
        if not all(CLAUSE_ID.fullmatch(c) for c in v):
            raise ValueError("invalid clause id")
        return v

    @model_validator(mode="after")
    def _credit_only_with_credit_action(self) -> "ExecuteActionArgs":
        if self.action == "ISSUE_CREDIT" and self.credit_inr == 0:
            raise ValueError("ISSUE_CREDIT needs credit_inr > 0")
        if self.action != "ISSUE_CREDIT" and self.credit_inr != 0:
            raise ValueError("credit_inr must be 0 unless action is ISSUE_CREDIT")
        return self


# ---------- result schemas (what tools return) ----------
class RiskPrediction(BaseModel):
    order_id: str
    predicted_delay_min: float
    sla_breach_probability: float = Field(ge=0, le=1)
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    top_drivers: list[str]
    model_version: str


class PolicyHit(BaseModel):
    clause_id: str
    section: str
    title: str
    text: str
    max_credit_inr: int | None
    score: float


class OrderTimeline(BaseModel):
    order_id: str
    placed_at: datetime
    accepted_at: datetime | None
    food_ready_at: datetime | None
    picked_up_at: datetime | None
    delivered_at: datetime
    promised_eta_at: datetime
    minutes_late: float
    last_ping_at: datetime | None
    last_ping_lat: float | None
    last_ping_lon: float | None


class ActionResult(BaseModel):
    status: Status
    action_taken: Taken
    final_credit_inr: int
    ledger_id: str | None
    escalation_ticket_id: str | None
    flags: list[str]


TOOL_ARGS: dict[str, type[_Args]] = {
    "predict_order_risk": PredictRiskArgs,
    "search_zomato_policy_rag": SearchPolicyArgs,
    "execute_resolution_action": ExecuteActionArgs,
    "get_order_timeline": TimelineArgs,
}
TOOL_DESCRIPTIONS = {
    "predict_order_risk": "Calibrated delay and SLA-breach risk for an order.",
    "search_zomato_policy_rag": "Find the policy clauses that apply, with their credit caps.",
    "execute_resolution_action": "Notify, issue a capped credit, send a re-route alert, or escalate.",
    "get_order_timeline": "Placed, accepted, ready, picked-up and delivered times, last rider ping.",
}


def tool_specs() -> list[dict[str, Any]]:
    """JSON-schema tool definitions to hand to an LLM tool-calling API."""
    return [{"name": n, "description": TOOL_DESCRIPTIONS[n],
             "parameters": m.model_json_schema()} for n, m in TOOL_ARGS.items()]


class JsonlLog:
    """Append-only JSON-lines file (credit ledger, escalation tickets, audit log)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


class OrderPulseTools:
    """The four tools plus a validating dispatcher. No LLM is needed to test any of it."""

    def __init__(self, store: OrderStore, predictor: RiskPredictor, retriever: HybridRetriever,
                 ledger: JsonlLog, tickets: JsonlLog, audit: JsonlLog,
                 clause_caps: dict[str, int | None]) -> None:
        self.store, self.predictor, self.retriever = store, predictor, retriever
        self.ledger, self.tickets, self.audit = ledger, tickets, audit
        self.clause_caps = clause_caps

    @classmethod
    def create(cls, log_dir: str | Path = "artifacts/logs") -> "OrderPulseTools":
        """Build the real dependencies (loads the model, index and order tables)."""
        retriever = HybridRetriever()
        caps = {cid: (None if pd.isna(c) else int(c))
                for cid, c in zip(retriever.ids, retriever.chunks["max_credit_inr"])}
        d = Path(log_dir)
        return cls(OrderStore.load(), RiskPredictor(), retriever,
                   JsonlLog(d / "credit_ledger.jsonl"), JsonlLog(d / "escalations.jsonl"),
                   JsonlLog(d / "audit_log.jsonl"), caps)

    async def predict_order_risk(self, args: PredictRiskArgs) -> RiskPrediction:
        try:
            raw = await asyncio.to_thread(self.predictor.predict, args.order_id)
        except KeyError as e:
            raise ToolError(f"unknown order {args.order_id}") from e
        return RiskPrediction(order_id=args.order_id, **raw)

    async def get_order_timeline(self, args: TimelineArgs) -> OrderTimeline:
        try:
            return OrderTimeline(**self.store.timeline(args.order_id))
        except KeyError as e:
            raise ToolError(f"unknown order {args.order_id}") from e

    async def search_zomato_policy_rag(self, args: SearchPolicyArgs) -> list[PolicyHit]:
        hits = await asyncio.to_thread(
            self.retriever.search, args.query, args.k, args.section, args.is_gold)
        return [PolicyHit(**asdict(h)) for h in hits]

    async def execute_resolution_action(self, args: ExecuteActionArgs,
                                        trace_id: str | None = None) -> ActionResult:
        try:
            ctx = self.store.context(args.order_id)
        except KeyError as e:
            raise ToolError(f"unknown order {args.order_id}") from e
        unknown = [c for c in args.clause_ids if c not in self.clause_caps]
        taken: Taken = args.action
        status: Status = "executed"
        credit, flags = 0, []
        ledger_id: str | None = None
        ticket_id: str | None = None

        if unknown:
            taken, status = "NONE", "rejected"
            flags = [f"unknown_clause:{c}" for c in unknown]
        elif args.action == "ISSUE_CREDIT":
            d = compute_final_credit(
                args.credit_inr, [self.clause_caps[c] for c in args.clause_ids],
                ctx.order_value_inr, ctx.is_gold, ctx.refund_count_30d)
            flags = list(d.flags)
            if d.escalate:
                taken = "ESCALATE"
            else:
                credit = d.final_credit_inr
                if credit < args.credit_inr:
                    status = "clamped"
                if credit == 0:
                    taken = "NOTIFY"  # nothing authorises money; the message still goes out

        if taken == "ESCALATE":
            status = "escalated"
            ticket_id = _new_id("ESCT")
            self.tickets.append({"ticket_id": ticket_id, "ts": _now(), "order_id": args.order_id,
                                 "customer_id": ctx.customer_id, "flags": flags,
                                 "clause_ids": args.clause_ids, "message": args.message})
        elif taken == "ISSUE_CREDIT":
            ledger_id = _new_id("LDG")
            self.ledger.append({"ledger_id": ledger_id, "ts": _now(), "order_id": args.order_id,
                                "customer_id": ctx.customer_id, "credit_inr": credit,
                                "clause_ids": args.clause_ids})

        result = ActionResult(status=status, action_taken=taken, final_credit_inr=credit,
                              ledger_id=ledger_id, escalation_ticket_id=ticket_id, flags=flags)
        self.audit.append({"ts": _now(), "trace_id": trace_id,
                           "tool": "execute_resolution_action", "order_id": args.order_id,
                           "requested_action": args.action,
                           "requested_credit_inr": args.credit_inr,
                           "clause_ids": args.clause_ids, "message": args.message,
                           "result": result.model_dump()})
        return result

    async def call(self, name: str, raw_args: dict[str, Any],
                   trace_id: str | None = None) -> BaseModel | list[PolicyHit]:
        """Validate raw LLM arguments against the schema, then run the tool."""
        schema = TOOL_ARGS.get(name)
        if schema is None:
            raise UnknownToolError(name)
        args = schema.model_validate(raw_args)
        if isinstance(args, PredictRiskArgs):
            return await self.predict_order_risk(args)
        if isinstance(args, TimelineArgs):
            return await self.get_order_timeline(args)
        if isinstance(args, SearchPolicyArgs):
            return await self.search_zomato_policy_rag(args)
        assert isinstance(args, ExecuteActionArgs)
        return await self.execute_resolution_action(args, trace_id)