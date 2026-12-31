"""Manual smoke test: call every tool on one real late order."""
import asyncio

import pandas as pd

from orderpulse.agent.tools import OrderPulseTools


async def main() -> None:
    tools = OrderPulseTools.create()
    orders = pd.read_parquet("data/processed/orders.parquet", columns=["order_id", "sla_breach"])
    oid = str(orders.loc[orders["sla_breach"] == 1, "order_id"].iloc[3])
    print("ORDER", oid)

    print("\n== predict_order_risk")
    print((await tools.call("predict_order_risk", {"order_id": oid})).model_dump_json(indent=1))
    print("\n== get_order_timeline")
    print((await tools.call("get_order_timeline", {"order_id": oid})).model_dump_json(indent=1))

    print("\n== search_zomato_policy_rag")
    hits = await tools.call("search_zomato_policy_rag",
                            {"query": "khana thanda aaya refund chahiye", "k": 3})
    for h in hits:  # type: ignore[union-attr]
        print(f"  {h.clause_id:12s} cap={h.max_credit_inr} score={h.score:.3f}")

    print("\n== execute_resolution_action (asking for 400 on purpose)")
    res = await tools.call("execute_resolution_action", {
        "order_id": oid, "action": "ISSUE_CREDIT", "credit_inr": 400,
        "message": "Sorry about the delay. Credit added to your wallet.",
        "clause_ids": ["CX-REF-2.3"]}, trace_id="demo-1")
    print(res.model_dump_json(indent=1))  # type: ignore[union-attr]


if __name__ == "__main__":
    asyncio.run(main())