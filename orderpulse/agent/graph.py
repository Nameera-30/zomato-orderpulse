from __future__ import annotations

import asyncio
from typing import Any

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from orderpulse.agent import agent_guardrails as guardrails
from orderpulse.agent.prompts import SYSTEM, build_user_prompt
from orderpulse.agent.state import AgentState, Decision, Deps

MAX_STEPS = 6
LLM_BUDGET_S = 2.5


def _step(state: AgentState) -> int:
    steps = state.get("steps", 0) + 1
    if steps > MAX_STEPS:
        raise RuntimeError("step limit exceeded")
    return steps


def build_graph(deps: Deps) -> Any:
    async def intake(state: AgentState) -> AgentState:
        context = await deps.load_context(state["order_id"])
        flags: list[str] = []
        if guardrails.is_injection(state["message"]):
            flags.append("prompt_injection")
        if context.customer_id != state["customer_id"]:
            flags.append("customer_mismatch")
        return {"context": context, "flags": flags, "tool_calls": [], "steps": _step(state)}

    async def investigate(state: AgentState) -> AgentState:
        order_id = state["order_id"]
        risk, timeline = await asyncio.gather(
            deps.predict_risk(order_id), deps.get_timeline(order_id)
        )
        calls = [*state["tool_calls"], "predict_order_risk", "get_order_timeline"]
        return {"risk": risk, "timeline": timeline, "tool_calls": calls, "steps": _step(state)}

    async def retrieve(state: AgentState) -> AgentState:
        # A flagged message never reaches the search query or the LLM.
        query = "escalation and abuse handling" if state["flags"] else state["message"][:300]
        clauses = await deps.search_policy(query, state["context"].is_gold)
        calls = [*state["tool_calls"], "search_zomato_policy_rag"]
        return {"clauses": clauses, "tool_calls": calls, "steps": _step(state)}

    async def decide(state: AgentState) -> AgentState:
        if state["flags"]:
            return {"decision": guardrails.escalation(state, deps), "steps": _step(state)}
        user = build_user_prompt(state)
        try:
            async with asyncio.timeout(LLM_BUDGET_S):
                raw = await deps.llm(SYSTEM, user)
                try:
                    decision = Decision.model_validate_json(raw)
                except ValidationError as err:  # exactly one repair attempt
                    raw = await deps.llm(SYSTEM, f"{user}\n\nYour JSON was invalid: {err}")
                    decision = Decision.model_validate_json(raw)
        except Exception:  # timeout, provider error, or second invalid output
            return {
                "decision": guardrails.fallback(state, deps),
                "flags": ["fallback_used"],
                "steps": _step(state),
            }
        return {"decision": decision, "steps": _step(state)}

    async def guardrail(state: AgentState) -> AgentState:
        decision, extra = guardrails.check(state, deps)
        return {"decision": decision, "flags": [*state["flags"], *extra], "steps": _step(state)}

    async def execute(state: AgentState) -> AgentState:
        await deps.execute(state["order_id"], state["decision"])
        calls = [*state["tool_calls"], "execute_resolution_action"]
        return {"tool_calls": calls, "steps": _step(state)}

    graph = StateGraph(AgentState)
    nodes = [intake, investigate, retrieve, decide, guardrail, execute]
    for node in nodes:
        graph.add_node(node.__name__, node)
    graph.add_edge(START, nodes[0].__name__)
    for first, second in zip(nodes, nodes[1:]):
        graph.add_edge(first.__name__, second.__name__)
    graph.add_edge(nodes[-1].__name__, END)
    return graph.compile()