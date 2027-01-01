from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

Action = Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]


class OrderContext(BaseModel):
    order_id: str
    customer_id: str
    order_value_inr: float
    is_gold: bool
    refund_count_30d: int
    already_credited: bool = False
    delay_min: float | None = None  # None while the order is still on the way


class Risk(BaseModel):
    predicted_delay_min: float
    sla_breach_probability: float


class Clause(BaseModel):
    clause_id: str
    text: str
    max_credit_inr: float | None = None


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Action
    credit_inr: int = Field(default=0, ge=0, le=500)
    policy_clauses: list[str] = Field(min_length=1)
    customer_message: str = Field(min_length=20, max_length=600)
    language: Literal["en", "hinglish"]
    reasoning_summary: str = Field(max_length=300)


@dataclass(frozen=True)
class Deps:
    """Everything the graph needs. Wrap your Day 13 tools to match these."""

    load_context: Callable[[str], Awaitable[OrderContext]]
    predict_risk: Callable[[str], Awaitable[Risk]]
    get_timeline: Callable[[str], Awaitable[dict[str, str | None]]]
    search_policy: Callable[[str, bool], Awaitable[list[Clause]]]
    execute: Callable[[str, Decision], Awaitable[None]]
    llm: Callable[[str, str], Awaitable[str]]  # (system, user) -> JSON text
    escalation_clause: str  # a clause_id that really exists in your index


class AgentState(TypedDict, total=False):
    order_id: str
    customer_id: str
    message: str
    context: OrderContext
    risk: Risk
    timeline: dict[str, str | None]
    clauses: list[Clause]
    decision: Decision
    flags: list[str]
    tool_calls: list[str]
    steps: int