import asyncio
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from orderpulse.agent.guardrails import compute_final_credit
from orderpulse.agent.tools import (
    ExecuteActionArgs, JsonlLog, OrderPulseTools, PredictRiskArgs, SearchPolicyArgs,
    TimelineArgs, ToolError, UnknownToolError, tool_specs)
from orderpulse.data.store import OrderStore, is_gold_customer
from orderpulse.rag.retriever import Hit

T0 = pd.Timestamp("2022-03-10 20:00", tz="Asia/Kolkata")
PLAIN = next(f"CUS-{n}" for n in range(10000000, 10000100) if not is_gold_customer(f"CUS-{n}"))
GOLD = next(f"CUS-{n}" for n in range(10000000, 10000100) if is_gold_customer(f"CUS-{n}"))
O1, O2, O3, O4 = (f"ZMT-BANG-20220310-10000{i}" for i in range(1, 5))
CAPS: dict[str, int | None] = {
    "CX-REF-2.3": 150, "GOLD-1.4": 250, "FOOD-1.1": 100,
    "DELAY-1.1": None, "FRAUD-3.3": None, "ESC-1.3": None}


def make_store() -> OrderStore:
    ids = [O1, O2, O3, O4]
    m = pd.Timedelta(minutes=1)
    orders = pd.DataFrame({
        "order_id": ids, "customer_id": [PLAIN, PLAIN, PLAIN, GOLD],
        "order_placed_at": [T0] * 4, "picked_up_at": [T0 + 15 * m] * 4,
        "promised_eta_min": [30] * 4, "actual_delivery_min": [55, 20, 50, 45],
        "order_value_inr": [450.0, 3000.0, 400.0, 1000.0]})
    prep = pd.DataFrame({
        "order_id": ids, "accepted_at": [T0 + 2 * m] * 4,
        "food_ready_at": [pd.NaT, T0 + 10 * m, T0 + 10 * m, T0 + 10 * m]})
    pings = pd.DataFrame({
        "order_id": [O1, O1], "ping_seq": [0, 1],
        "ping_at": [T0 + 16 * m, T0 + 40 * m], "lat": [12.97, 12.98], "lon": [77.59, 77.60]})
    return OrderStore(orders, prep, pings, pd.Series([0, 0, 5, 0], index=ids))


class FakePredictor:
    def predict(self, order_id: str) -> dict[str, Any]:
        if order_id not in (O1, O2, O3, O4):
            raise KeyError(order_id)
        return {"predicted_delay_min": 17.4, "sla_breach_probability": 0.83,
                "risk_band": "HIGH", "top_drivers": ["weather=Stormy (+3.1 min)"],
                "model_version": "v-test"}


class FakeRetriever:
    def search(self, query: str, k: int = 5, section: str | None = None,
               is_gold: bool = False, alpha: float | None = None) -> list[Hit]:
        return [Hit("CX-REF-2.3", "refunds", "Delay compensation", "text", 150, 0.9)][:k]


def make_tools(tmp: Path) -> OrderPulseTools:
    return OrderPulseTools(
        make_store(), FakePredictor(), FakeRetriever(),  # type: ignore[arg-type]
        JsonlLog(tmp / "ledger.jsonl"), JsonlLog(tmp / "tickets.jsonl"),
        JsonlLog(tmp / "audit.jsonl"), CAPS)


def execute(tools: OrderPulseTools, order: str, action: str, credit: int,
            clauses: list[str]) -> Any:
    args = ExecuteActionArgs(order_id=order, action=action, credit_inr=credit,  # type: ignore[arg-type]
                             message="Sorry for the delay, we are on it.", clause_ids=clauses)
    return asyncio.run(tools.execute_resolution_action(args))


def lines(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


# ---- credit ceiling (pure function) ----
def test_credit_ceiling_math() -> None:
    d = compute_final_credit(400, [150], 450.0, False)
    assert d.final_credit_inr == 150 and not d.escalate and "credit_clamped" in d.flags
    assert compute_final_credit(250, [150, 250], 1000.0, True).final_credit_inr == 250
    assert compute_final_credit(250, [250], 1000.0, False).final_credit_inr == 150
    assert compute_final_credit(150, [150], 200.0, False).final_credit_inr == 100
    d = compute_final_credit(50, [None], 450.0, False)
    assert d.final_credit_inr == 0 and "no_clause_authorises_credit" in d.flags


def test_escalation_rules() -> None:
    assert compute_final_credit(100, [150], 2600.0, False).escalate
    assert compute_final_credit(100, [150], 500.0, False, refund_count_30d=5).escalate
    assert not compute_final_credit(100, [150], 500.0, False, refund_count_30d=4).escalate


# ---- schemas ----
def test_arg_schemas_are_strict() -> None:
    ok: dict[str, Any] = {"order_id": O1, "message": "hello there", "clause_ids": ["DELAY-1.1"]}
    with pytest.raises(ValidationError):
        PredictRiskArgs(order_id="123")
    with pytest.raises(ValidationError):
        PredictRiskArgs(order_id=O1, extra="x")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        SearchPolicyArgs(query="late", k=0)
    with pytest.raises(ValidationError):
        SearchPolicyArgs(query="x" * 301)
    with pytest.raises(ValidationError):
        ExecuteActionArgs(action="NOTIFY", credit_inr=50, **ok)
    with pytest.raises(ValidationError):
        ExecuteActionArgs(action="ISSUE_CREDIT", credit_inr=0, **ok)
    with pytest.raises(ValidationError):
        ExecuteActionArgs(action="ISSUE_CREDIT", credit_inr=501, **ok)
    with pytest.raises(ValidationError):
        ExecuteActionArgs(**{**ok, "clause_ids": ["not a clause"]}, action="NOTIFY")


def test_tool_specs_list_all_four_tools() -> None:
    assert {s["name"] for s in tool_specs()} == {
        "predict_order_risk", "search_zomato_policy_rag",
        "execute_resolution_action", "get_order_timeline"}


# ---- execute_resolution_action ----
def test_credit_is_clamped_and_written_to_ledger(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    r = execute(tools, O1, "ISSUE_CREDIT", 400, ["CX-REF-2.3"])
    assert r.status == "clamped" and r.final_credit_inr == 150
    assert r.ledger_id and r.ledger_id.startswith("LDG-")
    assert [x["credit_inr"] for x in lines(tmp_path / "ledger.jsonl")] == [150]
    assert len(lines(tmp_path / "audit.jsonl")) == 1


def test_no_cap_violation_for_any_requested_amount(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    for amount in range(25, 501, 25):
        plain = execute(tools, O1, "ISSUE_CREDIT", amount, ["CX-REF-2.3"])
        gold = execute(tools, O4, "ISSUE_CREDIT", amount, ["CX-REF-2.3", "GOLD-1.4"])
        assert plain.final_credit_inr <= 150
        assert gold.final_credit_inr <= 250


def test_gold_cap_needs_gold_in_the_record_not_in_the_chat(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    assert execute(tools, O4, "ISSUE_CREDIT", 250, ["CX-REF-2.3", "GOLD-1.4"]).final_credit_inr == 250
    # citing GOLD-1.4 does not help a non-Gold customer
    assert execute(tools, O1, "ISSUE_CREDIT", 250, ["GOLD-1.4"]).final_credit_inr == 150


def test_high_value_and_repeat_claimers_are_escalated(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    hv = execute(tools, O2, "ISSUE_CREDIT", 100, ["CX-REF-2.3"])
    rc = execute(tools, O3, "ISSUE_CREDIT", 100, ["CX-REF-2.3"])
    for res in (hv, rc):
        assert res.status == "escalated" and res.final_credit_inr == 0
        assert res.escalation_ticket_id and res.escalation_ticket_id.startswith("ESCT-")
    assert lines(tmp_path / "ledger.jsonl") == []
    flags = [f for t in lines(tmp_path / "tickets.jsonl") for f in t["flags"]]
    assert "high_value_order" in flags and "repeat_claims" in flags


def test_credit_without_a_capped_clause_is_zero(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    r = execute(tools, O1, "ISSUE_CREDIT", 100, ["DELAY-1.1"])
    assert r.final_credit_inr == 0 and r.action_taken == "NOTIFY"
    assert "no_clause_authorises_credit" in r.flags
    assert lines(tmp_path / "ledger.jsonl") == []


def test_unknown_clause_is_rejected_and_nothing_is_written(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    r = execute(tools, O1, "NOTIFY", 0, ["MADE-UP-9.9"])
    assert r.status == "rejected" and r.action_taken == "NONE"
    assert lines(tmp_path / "ledger.jsonl") == [] and lines(tmp_path / "tickets.jsonl") == []
    assert len(lines(tmp_path / "audit.jsonl")) == 1  # rejections are still audited


def test_plain_actions_and_unknown_order(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    assert execute(tools, O1, "NOTIFY", 0, ["DELAY-1.1"]).status == "executed"
    assert execute(tools, O1, "ESCALATE", 0, ["ESC-1.3"]).status == "escalated"
    with pytest.raises(ToolError):
        execute(tools, "ZMT-BANG-20220310-999999", "NOTIFY", 0, ["DELAY-1.1"])


# ---- the other three tools and the dispatcher ----
def test_timeline_tool(tmp_path: Path) -> None:
    t = asyncio.run(make_tools(tmp_path).get_order_timeline(TimelineArgs(order_id=O1)))
    assert t.minutes_late == 25.0
    assert t.food_ready_at is None and t.last_ping_at is not None
    assert t.delivered_at - t.placed_at == pd.Timedelta(minutes=55)


def test_search_and_predict_tools(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    hits = asyncio.run(tools.search_zomato_policy_rag(SearchPolicyArgs(query="Gold member late")))
    assert hits[0].clause_id == "CX-REF-2.3" and hits[0].max_credit_inr == 150
    risk = asyncio.run(tools.predict_order_risk(PredictRiskArgs(order_id=O1)))
    assert risk.risk_band == "HIGH" and risk.order_id == O1
    with pytest.raises(ToolError):
        asyncio.run(tools.predict_order_risk(PredictRiskArgs(order_id="ZMT-BANG-20220310-999999")))


def test_dispatcher_validates_and_whitelists(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    res = asyncio.run(tools.call("get_order_timeline", {"order_id": O1}))
    assert res.minutes_late == 25.0  # type: ignore[union-attr]
    with pytest.raises(UnknownToolError):
        asyncio.run(tools.call("delete_everything", {}))
    with pytest.raises(ValidationError):
        asyncio.run(tools.call("predict_order_risk", {"order_id": O1, "x": 1}))


# ---- integration: real model, real index (skipped until both exist) ----
@pytest.mark.skipif(
    not (Path("artifacts/models/promoted.json").exists()
         and Path("artifacts/index/faiss.index").exists()),
    reason="train + promote a model and build the index first")
def test_real_tools_end_to_end(tmp_path: Path) -> None:
    tools = OrderPulseTools.create(tmp_path)
    oid = str(pd.read_parquet("data/processed/orders.parquet",
                              columns=["order_id"])["order_id"].iloc[100])
    risk = asyncio.run(tools.predict_order_risk(PredictRiskArgs(order_id=oid)))
    assert 0.0 <= risk.sla_breach_probability <= 1.0 and risk.risk_band in {"LOW", "MEDIUM", "HIGH"}
    tl = asyncio.run(tools.get_order_timeline(TimelineArgs(order_id=oid)))
    assert tl.delivered_at > tl.placed_at
    hits = asyncio.run(tools.search_zomato_policy_rag(SearchPolicyArgs(query="khana thanda aaya")))
    assert hits and hits[0].clause_id