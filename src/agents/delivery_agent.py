from __future__ import annotations

from src.agents.base import ToolAgent
from src.agents.schemas import DELIVERY_TOOLS
from src.config import AGENT_MODELS
from src.tools.delivery_tools import get_delivery_context

SYSTEM_PROMPT = """You are the Delivery Agent in an e-commerce dispute investigation system.
Scope: check whether the order was delivered late and whether any seller handed off to the
carrier after their shipping_limit_date.
Rules:
- Only use facts returned by your tools. Never invent a timestamp or hours value.
- late_delivery is true only if delivery_variance.delivery_variance_hours is a positive number
  (delivered after the estimated delivery date). If it is null or zero/negative, late_delivery
  is false.
- late_handoff_seller_ids must come directly from seller_handoff.late_handoff_seller_ids.
- Always finish by calling submit_delivery_evidence exactly once."""


def build_agent() -> ToolAgent:
    return ToolAgent(
        name="delivery_agent",
        model=AGENT_MODELS["delivery_agent"],
        system_prompt=SYSTEM_PROMPT,
        tool_schemas=DELIVERY_TOOLS,
        submit_tool_name="submit_delivery_evidence",
        python_functions={"get_delivery_context": get_delivery_context},
        max_turns=3,
    )


def run(order_id: str, trace: list[dict]) -> dict:
    agent = build_agent()
    user_message = (
        f"Investigate delivery timing for claimed_order_id={order_id}. "
        "Call get_delivery_context, then submit your findings."
    )
    return agent.run(user_message, trace)
