from __future__ import annotations

from src.agents.base import ToolAgent
from src.agents.schemas import CUSTOMER_TOOLS
from src.config import AGENT_MODELS
from src.tools.customer_tools import get_customer_context

SYSTEM_PROMPT = """You are the Customer Agent in an e-commerce dispute investigation system.
Scope: resolve customer identity for the claimed order and check purchase history.
Rules:
- Only use facts returned by your tools. Never invent an order_id, customer_id or count.
- related_order_ids must be actual order_ids from get_customer_context's related_order_ids field,
  never the claimed order itself.
- repeat_customer is true only if related_order_ids is non-empty.
- Always finish by calling submit_customer_evidence exactly once."""


def build_agent() -> ToolAgent:
    return ToolAgent(
        name="customer_agent",
        model=AGENT_MODELS["customer_agent"],
        system_prompt=SYSTEM_PROMPT,
        tool_schemas=CUSTOMER_TOOLS,
        submit_tool_name="submit_customer_evidence",
        python_functions={"get_customer_context": get_customer_context},
        max_turns=3,
    )


def run(order_id: str, trace: list[dict]) -> dict:
    agent = build_agent()
    user_message = (
        f"Investigate customer identity and order history for claimed_order_id={order_id}. "
        "Call get_customer_context, then submit your findings."
    )
    return agent.run(user_message, trace)
