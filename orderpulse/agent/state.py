"""Agent state and the structured decision schema (PRD 6.3)."""
from __future__ import annotations

import re
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator

CLAUSE_ID = re.compile(r"[A-Z]+-[A-Z]*-?\d+(\.\d+)?")
Action = Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
Language = Literal["en", "hinglish"]


class ResolutionDecision(BaseModel):
    """What the agent decided. The LLM proposes one; the guardrail node fixes it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Action
    credit_inr: int = Field(default=0, ge=0, le=500)
    policy_clauses: list[str] = Field(min_length=1)
    customer_message: str = Field(min_length=20, max_length=600)
    language: Language
    reasoning_summary: str = Field(max_length=300)

    @field_validator("policy_clauses")
    @classmethod
    def clause_format(cls, v: list[str]) -> list[str]:
        if not all(CLAUSE_ID.fullmatch(c) for c in v):
            raise ValueError("invalid clause id")
        return v


class AgentState(TypedDict, total=False):
    """Everything the graph nodes pass to each other."""

    order_id: str
    customer_id: str
    message: str
    trace_id: str
    language: str
    flags: list[str]
    steps: int
    tool_calls: list[str]
    forced: bool          # a node already decided (injection, unknown order): skip to guardrail
    risk: Any
    timeline: Any
    ctx: Any              # OrderContext: value, tier and refund count from the order record
    hits: list[Any]
    proposal: ResolutionDecision
    used_fallback: bool
    decision: ResolutionDecision
    result: Any