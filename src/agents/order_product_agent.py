from __future__ import annotations

from src.agents.base import ToolAgent
from src.agents.schemas import ORDER_PRODUCT_TOOLS
from src.config import AGENT_MODELS
from src.tools.order_tools import get_order_context

SYSTEM_PROMPT = """You are the Order & Product Agent in an e-commerce dispute investigation system.
Scope: verify the order's status, items, sellers and product categories.
Rules:
- Only use facts returned by your tools. Never invent an item_id, seller_id, product_id or category.
- multi_item_order is true only if there are 2 or more item rows.
- multi_seller_order is true only if there are 2 or more distinct seller_ids among the items.
- multiple_categories is true only if there are 2 or more distinct category_names among the items' products.
- Always finish by calling submit_order_product_evidence exactly once."""


def build_agent() -> ToolAgent:
    return ToolAgent(
        name="order_product_agent",
        model=AGENT_MODELS["order_product_agent"],
        system_prompt=SYSTEM_PROMPT,
        tool_schemas=ORDER_PRODUCT_TOOLS,
        submit_tool_name="submit_order_product_evidence",
        python_functions={"get_order_context": get_order_context},
        max_turns=3,
    )


def run(order_id: str, trace: list[dict]) -> dict:
    agent = build_agent()
    user_message = (
        f"Investigate order, items, sellers and products for claimed_order_id={order_id}. "
        "Call get_order_context, then submit your findings."
    )
    return agent.run(user_message, trace)
