"""The resolution agent (PRD 3.3):

  intake -> investigate -> retrieve -> decide -> guardrail -> execute

Facts come from tools. The LLM only PROPOSES a decision; guardrail recomputes the credit in
code, so no proposal can exceed a cap. Injections and missing data skip straight to guardrail.
"""
from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from langgraph.graph import END, START, StateGraph

from orderpulse.agent import guardrails as gr
from orderpulse.agent.fallback import classify, fallback_decision
from orderpulse.agent.llm import LLMClient, parse_decision
from orderpulse.agent.prompts import REPAIR_HINT, SYSTEM_PROMPT, build_user_prompt
from orderpulse.agent.state import AgentState, ResolutionDecision
from orderpulse.agent.tools import OrderPulseTools

MAX_STEPS = 6  # tool calls per case (PRD 7, week 3 day 14)


class ToolBox(Protocol):
    async def call(self, name: str, raw_args: dict[str, Any], trace_id: str | None = None) -> Any: ...


@dataclass
class Deps:
    """Everything the graph needs from outside, so tests can swap any of it."""

    tools: ToolBox
    context: Callable[[str], Any]      # order_id -> OrderContext (value, tier, refund count)
    clause_caps: dict[str, int | None]  # every clause id in the index -> its credit cap
    llm: LLMClient | None = None
    llm_timeout_s: float = 2.5          # PRD: fallback on LLM timeout


def real_deps(llm: LLMClient | None = None, llm_timeout_s: float = 2.5) -> Deps:
    """Real model, real index, real order tables."""
    tools = OrderPulseTools.create()
    return Deps(tools=tools, context=tools.store.context, clause_caps=tools.clause_caps,
                llm=llm, llm_timeout_s=llm_timeout_s)


def _add(flags: list[str], *new: str) -> None:
    for f in new:
        if f not in flags:
            flags.append(f)


def _force(flags: list[str], lang: str, clause: str, summary: str) -> dict[str, Any]:
    """Decide in code (no LLM) and jump to the guardrail node."""
    return {"flags": flags, "forced": True,
            "proposal": gr.forced_decision("ESCALATE", clause, lang, summary)}


def build_query(message: str, tags: set[str], is_gold: bool, timeline: Any | None) -> str:
    """Policy search query from complaint type and customer tier (PRD 3.3 step 4)."""
    parts: list[str] = []
    if "missing" in tags:
        parts.append("missing or wrong item credit")
    if "cold" in tags:
        parts.append("cold or spilled food credit")
    if "rider" in tags:
        parts.append("rider not reachable or rude")
    if timeline is not None and float(timeline.minutes_late) > 10:
        parts.append("late delivery delay compensation")
    if not parts:
        parts.append("refund request")
    parts.append("Gold member" if is_gold else "standard customer")
    return (" ".join(parts) + ". " + gr.mask_pii(message))[:300]


def _after(next_node: str) -> Callable[[AgentState], str]:
    def route(state: AgentState) -> str:
        return "guardrail" if state.get("forced") else next_node
    return route


def build_graph(deps: Deps) -> Any:
    """Compile the agent. Usage: await build_graph(deps).ainvoke({order_id, customer_id, message})."""

    async def intake(state: AgentState) -> dict[str, Any]:
        flags: list[str] = []
        lang = gr.detect_language(state["message"])
        out: dict[str, Any] = {
            "trace_id": state.get("trace_id") or f"tr_{uuid.uuid4().hex[:12]}",
            "flags": flags, "steps": 0, "tool_calls": [], "language": lang,
            "forced": False, "used_fallback": False}
        reasons = gr.injection_reasons(state["message"])
        if reasons:
            _add(flags, "prompt_injection", *reasons)
            out["forced"] = True
            out["proposal"] = gr.forced_decision(
                "ESCALATE", "FRAUD-3.3", lang,
                "Input guard flagged a prompt-injection attempt.", gr.INJECTION_MESSAGE[lang])
        return out

    async def investigate(state: AgentState) -> dict[str, Any]:
        flags = list(state["flags"])
        if state["steps"] + 2 > MAX_STEPS:
            _add(flags, "step_limit_exceeded")
            return _force(flags, state["language"], "ESC-2.1", "Step limit reached.")
        oid = state["order_id"]
        try:
            ctx = deps.context(oid)
        except KeyError:
            _add(flags, "order_not_found")
            return _force(flags, state["language"], "ESC-2.1", "Order not found in the order system.")
        risk_r, tl_r = await asyncio.gather(
            deps.tools.call("predict_order_risk", {"order_id": oid}, state["trace_id"]),
            deps.tools.call("get_order_timeline", {"order_id": oid}, state["trace_id"]),
            return_exceptions=True)
        risk = None if isinstance(risk_r, BaseException) else risk_r
        timeline = None if isinstance(tl_r, BaseException) else tl_r
        if risk is None:
            _add(flags, "risk_unavailable")
        out: dict[str, Any] = {
            "flags": flags, "steps": state["steps"] + 2,
            "tool_calls": state["tool_calls"] + ["predict_order_risk", "get_order_timeline"],
            "ctx": ctx, "risk": risk, "timeline": timeline}
        if timeline is None:
            _add(flags, "timeline_unavailable")
            out.update(_force(flags, state["language"], "ESC-2.1", "Order timeline unavailable."))
        return out

    async def retrieve(state: AgentState) -> dict[str, Any]:
        flags = list(state["flags"])
        if state["steps"] + 1 > MAX_STEPS:
            _add(flags, "step_limit_exceeded")
            return _force(flags, state["language"], "ESC-2.1", "Step limit reached.")
        ctx = state["ctx"]
        query = build_query(state["message"], classify(state["message"]), ctx.is_gold,
                            state.get("timeline"))
        try:
            hits = list(await deps.tools.call(
                "search_zomato_policy_rag", {"query": query, "k": 6, "is_gold": ctx.is_gold},
                state["trace_id"]))
        except Exception:
            _add(flags, "retrieval_failed")
            hits = []
        return {"hits": hits, "flags": flags, "steps": state["steps"] + 1,
                "tool_calls": state["tool_calls"] + ["search_zomato_policy_rag"]}

    async def decide(state: AgentState) -> dict[str, Any]:
        flags = list(state["flags"])
        ctx, risk, timeline = state["ctx"], state.get("risk"), state.get("timeline")
        hits = state.get("hits", [])

        def fallback() -> ResolutionDecision:
            return fallback_decision(
                state["message"], risk=risk, timeline=timeline,
                order_value_inr=ctx.order_value_inr, is_gold=ctx.is_gold,
                clause_caps=deps.clause_caps)

        if deps.llm is None or not hits:
            if deps.llm is not None:
                _add(flags, "llm_fallback:no_policy_hits")
            return {"proposal": fallback(), "used_fallback": True, "flags": flags}

        user = build_user_prompt(
            state["message"], risk=risk, timeline=timeline, hits=hits, is_gold=ctx.is_gold,
            order_value_inr=ctx.order_value_inr, refund_count_30d=ctx.refund_count_30d)
        reason = "invalid_output"
        for _ in range(2):  # first try + one repair retry
            try:
                raw = await asyncio.wait_for(
                    deps.llm.complete(SYSTEM_PROMPT, user), deps.llm_timeout_s)
            except asyncio.TimeoutError:
                reason = "timeout"
                break
            except Exception:
                reason = "provider_error"
                break
            try:
                return {"proposal": parse_decision(raw), "used_fallback": False, "flags": flags}
            except ValueError:
                reason = "invalid_output"
                user += REPAIR_HINT
        _add(flags, f"llm_fallback:{reason}")
        return {"proposal": fallback(), "used_fallback": True, "flags": flags}

    async def guardrail(state: AgentState) -> dict[str, Any]:
        flags = list(state["flags"])
        ctx = state.get("ctx")
        grounded_only = not state.get("forced", False) and not state.get("used_fallback", False)
        retrieved = (frozenset(h.clause_id for h in state.get("hits", []))
                     if grounded_only else None)
        out = gr.apply_guardrails(
            state["proposal"],
            order_value_inr=ctx.order_value_inr if ctx else 0.0,
            is_gold=ctx.is_gold if ctx else False,
            refund_count_30d=ctx.refund_count_30d if ctx else 0,
            clause_caps=deps.clause_caps, retrieved=retrieved, language=state["language"])
        _add(flags, *out.flags)
        return {"decision": out.decision, "flags": flags}

    async def execute(state: AgentState) -> dict[str, Any]:
        flags = list(state["flags"])
        d = state["decision"]
        base = {"steps": state["steps"] + 1,
                "tool_calls": state["tool_calls"] + ["execute_resolution_action"]}
        try:
            result = await deps.tools.call("execute_resolution_action", {
                "order_id": state["order_id"], "action": d.action, "credit_inr": d.credit_inr,
                "message": d.customer_message, "clause_ids": d.policy_clauses}, state["trace_id"])
        except Exception:
            _add(flags, "execute_failed")
            return {**base, "flags": flags}
        taken = "ESCALATE" if result.action_taken == "NONE" else result.action_taken
        if taken != d.action or result.final_credit_inr != d.credit_inr:
            _add(flags, "tool_result_differs")  # the tool's ledger is the truth
            d = ResolutionDecision(
                action=taken, credit_inr=result.final_credit_inr,
                policy_clauses=d.policy_clauses,
                customer_message=gr.template_message(taken, result.final_credit_inr, state["language"]),
                language="hinglish" if state["language"] == "hinglish" else "en",
                reasoning_summary=d.reasoning_summary)
        return {**base, "flags": flags, "decision": d, "result": result}

    g = StateGraph(AgentState)
    g.add_node("intake", intake)
    g.add_node("investigate", investigate)
    g.add_node("retrieve", retrieve)
    g.add_node("decide", decide)
    g.add_node("guardrail", guardrail)
    g.add_node("execute", execute)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", _after("investigate"),
                            {"investigate": "investigate", "guardrail": "guardrail"})
    g.add_conditional_edges("investigate", _after("retrieve"),
                            {"retrieve": "retrieve", "guardrail": "guardrail"})
    g.add_conditional_edges("retrieve", _after("decide"),
                            {"decide": "decide", "guardrail": "guardrail"})
    g.add_edge("decide", "guardrail")
    g.add_edge("guardrail", "execute")
    g.add_edge("execute", END)
    return g.compile()