"""Fake tools and fake LLM, so the graph runs with no model and no API key."""
import json

from orderpulse.agent.state import Clause, Decision, Deps, OrderContext, Risk


def fake_deps(llm_reply: str | None = None, **overrides: object) -> Deps:
    base = {
        "order_id": "ZMT-BLR-20240712-884213",
        "customer_id": "CUS-77120934",
        "order_value_inr": 600.0,
        "is_gold": True,
        "refund_count_30d": 0,
        "delay_min": 23.0,
    }
    context = OrderContext.model_validate({**base, **overrides})
    reply = llm_reply or json.dumps(
        {
            "action": "ISSUE_CREDIT",
            "credit_inr": 75,
            "policy_clauses": ["CX-REF-2.3", "GOLD-1.4"],
            "customer_message": "Sorry for the delay! We have added ₹75 credit to your wallet.",
            "language": "en",
            "reasoning_summary": "23 min late, Gold member",
        }
    )

    async def load_context(order_id: str) -> OrderContext:
        return context

    async def predict_risk(order_id: str) -> Risk:
        return Risk(predicted_delay_min=17.4, sla_breach_probability=0.83)

    async def get_timeline(order_id: str) -> dict[str, str | None]:
        return {"placed_at": "2024-07-12T20:41:00+05:30", "delivered_at": None}

    async def search_policy(query: str, is_gold: bool) -> list[Clause]:
        return [
            Clause(clause_id="CX-REF-2.3", text="Delay over 15 min", max_credit_inr=150),
            Clause(clause_id="GOLD-1.4", text="Gold delay cap", max_credit_inr=250),
            Clause(clause_id="FRAUD-3.1", text="Repeat claims go to a human"),
        ]

    async def execute(order_id: str, decision: Decision) -> None:
        return None

    async def llm(system: str, user: str) -> str:
        return reply

    return Deps(load_context, predict_risk, get_timeline, search_policy, execute, llm, "FRAUD-3.1")