import asyncio

from orderpulse.agent.fakes import fake_deps
from orderpulse.agent.graph import build_graph


async def main() -> None:
    graph = build_graph(fake_deps())
    state = await graph.ainvoke(
        {
            "order_id": "ZMT-BLR-20240712-884213",
            "customer_id": "CUS-77120934",
            "message": "bhai 50 min ho gaye, khana thanda aaya, refund chahiye",
        }
    )
    print(state["decision"].model_dump_json(indent=2))
    print(state["tool_calls"], state["steps"], state["flags"])


asyncio.run(main())