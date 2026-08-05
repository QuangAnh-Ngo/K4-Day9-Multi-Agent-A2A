from __future__ import annotations

import json
import time

from src.agents.groq_utils import create_with_backoff
from src.agents.schemas import POLICY_TOOLS
from src.config import AGENT_MODELS, LLM_TEMPERATURE
from src.policy_rules import derive_policy_output

_MODEL = AGENT_MODELS["policy_agent"]

# Two-phase prompting: a small model reliably reasons over each condition
# only if it is forced to quote every evidence value explicitly before
# concluding (single-shot tool calls were observed to skip rows and
# misread list emptiness -- see trace from the earlier single-call design).
_REASONING_SYSTEM_PROMPT = """You are the Policy Agent in an e-commerce dispute investigation
system. You receive verified evidence as JSON and must decide which ONE row of the
EC_POLICY_V2 primary issue table applies. Trust the evidence exactly as given, never invent
or assume a value.

Check the rows in this exact order, and for EACH row, quote the exact evidence value(s) it
depends on before writing MATCH or NO MATCH. Stop at the first MATCH.

Row 1 canceled_order_paid: order_status == "canceled" AND payment_reconciliation.payment_total_brl > 0
Row 2 unavailable_order_paid: order_status == "unavailable" AND payment_reconciliation.payment_total_brl > 0
Row 3 late_delivery_seller: late_delivery == true AND late_handoff_seller_ids is NOT empty
Row 4 late_delivery_logistics: late_delivery == true AND late_handoff_seller_ids IS empty
Row 5 valid_split_payment: split_payment == true AND payment_reconciliation.reconciled == true
Row 6 unsupported_late_claim: late_delivery == false AND payment_reconciliation.reconciled == true

Format, one line per row, e.g.:
Row 1 canceled_order_paid: order_status="delivered" (not "canceled") -> NO MATCH
Row 2 unavailable_order_paid: order_status="delivered" (not "unavailable") -> NO MATCH
Row 3 late_delivery_seller: late_delivery=true, late_handoff_seller_ids=["S1"] (not empty) -> MATCH

End with a final line exactly: CONCLUSION: <primary_issue_name>"""


def run(evidence_bundle: dict, trace: list[dict]) -> dict:
    evidence_json = json.dumps(evidence_bundle, ensure_ascii=False, default=str)

    reasoning_messages = [
        {"role": "system", "content": _REASONING_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Evidence:\n{evidence_json}\n\nWalk through rows 1-6 in order as instructed.",
        },
    ]

    start = time.time()
    reasoning_resp = create_with_backoff(
        trace, "policy_agent", model=_MODEL, messages=reasoning_messages, temperature=LLM_TEMPERATURE
    )
    reasoning_text = reasoning_resp.choices[0].message.content or ""
    trace.append(
        {
            "agent": "policy_agent",
            "phase": "reasoning",
            "model": _MODEL,
            "latency_ms": round((time.time() - start) * 1000, 1),
            "content": reasoning_text,
        }
    )

    submit_messages = reasoning_messages + [
        {"role": "assistant", "content": reasoning_text},
        {
            "role": "user",
            "content": (
                "Now call submit_policy_decision with the primary_issue from your CONCLUSION "
                "line, your confidence, and a one-sentence rationale."
            ),
        },
    ]

    start = time.time()
    submit_resp = create_with_backoff(
        trace,
        "policy_agent",
        model=_MODEL,
        messages=submit_messages,
        tools=POLICY_TOOLS,
        tool_choice={"type": "function", "function": {"name": "submit_policy_decision"}},
        temperature=LLM_TEMPERATURE,
        parallel_tool_calls=False,
    )
    msg = submit_resp.choices[0].message
    tool_call = msg.tool_calls[0]
    decision = json.loads(tool_call.function.arguments)
    trace.append(
        {
            "agent": "policy_agent",
            "phase": "submit",
            "model": _MODEL,
            "latency_ms": round((time.time() - start) * 1000, 1),
            "tool_call": decision,
        }
    )

    return derive_policy_output(
        primary_issue=decision["primary_issue"],
        confidence=decision["confidence"],
        evidence=evidence_bundle,
    )
