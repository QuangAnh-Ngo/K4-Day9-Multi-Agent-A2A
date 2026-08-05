from __future__ import annotations

from src.agents.base import ToolAgent
from src.agents.schemas import PAYMENT_TOOLS
from src.config import AGENT_MODELS
from src.tools.payment_tools import get_payment_context

SYSTEM_PROMPT = """You are the Payment Agent in an e-commerce dispute investigation system.
Scope: gather payment rows for the order and check whether they reconcile with items+freight.
Rules:
- Only use facts returned by your tools. Never invent a payment_id or amount.
- split_payment is true only if there are 2 or more payment rows.
- Always finish by calling submit_payment_evidence exactly once."""


def build_agent() -> ToolAgent:
    return ToolAgent(
        name="payment_agent",
        model=AGENT_MODELS["payment_agent"],
        system_prompt=SYSTEM_PROMPT,
        tool_schemas=PAYMENT_TOOLS,
        submit_tool_name="submit_payment_evidence",
        python_functions={"get_payment_context": get_payment_context},
        max_turns=3,
    )


def run(order_id: str, trace: list[dict]) -> dict:
    agent = build_agent()
    user_message = (
        f"Investigate payments for claimed_order_id={order_id}. "
        "Call get_payment_context, then submit your findings."
    )
    return agent.run(user_message, trace)
