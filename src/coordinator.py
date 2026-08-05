"""Coordinator: calls every domain agent for handoff/trace, then re-derives every
authoritative fact directly via the same deterministic tool functions (README section
4 formulas) so LLM transcription of numbers/booleans never reaches the final output.
Assembles the full per-case output matching README section 6's schema, including
array-limit truncation and evidence_id construction (README section 5).
"""
from __future__ import annotations

from src.agents import customer_agent, delivery_agent, order_product_agent, payment_agent, policy_agent
from src.tools.customer_tools import get_customer_for_order, get_related_order_ids
from src.tools.delivery_tools import compute_delivery_variance, compute_seller_handoff
from src.tools.order_tools import get_items, get_order, get_products
from src.tools.payment_tools import compute_payment_reconciliation, get_payments

_ORDER_ID_LIMIT = 5
_ITEM_ID_LIMIT = 5
_SELLER_ID_LIMIT = 3
_PAYMENT_ID_LIMIT = 5
_RELATED_ORDER_LIMIT = 5
_PRODUCT_ID_LIMIT = 5
_CATEGORY_LIMIT = 5
_EVIDENCE_LIMIT = 20


def _ordered_unique(values: list[str]) -> list[str]:
    seen: list[str] = []
    for v in values:
        if v not in seen:
            seen.append(v)
    return seen


def run_case(case_input: dict, trace: list[dict]) -> dict:
    case_id = case_input["case_id"]
    order_id = case_input["customer_request"]["claimed_order_id"]

    # 1. Handoff: every domain agent investigates via real tool calls, logged to trace.
    customer_agent.run(order_id, trace)
    order_product_agent.run(order_id, trace)
    payment_agent.run(order_id, trace)
    delivery_agent.run(order_id, trace)

    # 2. Coordinator re-derives authoritative facts directly from the deterministic
    # tools (same functions the agents called) -- avoids trusting LLM-transcribed
    # numbers/booleans in the final output.
    order = get_order(order_id)
    items = get_items(order_id)
    payments = get_payments(order_id)
    payment_reconciliation = compute_payment_reconciliation(order_id)
    delivery = compute_delivery_variance(order_id)
    handoff = compute_seller_handoff(order_id)

    seller_ids = _ordered_unique([item["seller_id"] for item in items])
    product_ids = _ordered_unique([item["product_id"] for item in items])
    products = get_products(product_ids)
    product_category = {p["product_id"]: p["category_name"] for p in products}
    category_names = _ordered_unique(
        [product_category[pid] for pid in product_ids if product_category.get(pid)]
    )

    customer = get_customer_for_order(order_id)
    customer_unique_id = customer["customer_unique_id"] if customer else None
    related_order_ids = (
        get_related_order_ids(customer_unique_id, order_id) if customer_unique_id else []
    )

    multi_item_order = len(items) >= 2
    multi_seller_order = len(seller_ids) >= 2
    multiple_categories = len(category_names) >= 2
    repeat_customer = len(related_order_ids) > 0
    split_payment = len(payments) >= 2
    variance_hours = delivery["delivery_variance_hours"]
    late_delivery = variance_hours is not None and variance_hours > 0
    late_handoff_seller_ids = handoff["late_handoff_seller_ids"]

    trace.append(
        {
            "agent": "coordinator",
            "phase": "deterministic_recompute",
            "order_id": order_id,
            "recomputed": {
                "multi_item_order": multi_item_order,
                "multi_seller_order": multi_seller_order,
                "multiple_categories": multiple_categories,
                "repeat_customer": repeat_customer,
                "split_payment": split_payment,
                "late_delivery": late_delivery,
                "late_handoff_seller_ids": late_handoff_seller_ids,
            },
        }
    )

    # 3. Policy Agent decides primary_issue (LLM); everything downstream is a
    # deterministic lookup (src/policy_rules.py) over this evidence bundle.
    evidence_bundle = {
        "order_status": order["order_status"] if order else None,
        "late_delivery": late_delivery,
        "late_handoff_seller_ids": late_handoff_seller_ids,
        "split_payment": split_payment,
        "multi_item_order": multi_item_order,
        "multi_seller_order": multi_seller_order,
        "repeat_customer": repeat_customer,
        "multiple_categories": multiple_categories,
        "payment_reconciliation": payment_reconciliation,
    }
    policy_output = policy_agent.run(evidence_bundle, trace)

    # 4. Assemble final output per README section 6, applying array limits.
    item_ids = [item["item_id"] for item in items][:_ITEM_ID_LIMIT]
    payment_ids = [p["payment_id"] for p in payments][:_PAYMENT_ID_LIMIT]
    limited_seller_ids = seller_ids[:_SELLER_ID_LIMIT]
    limited_related_order_ids = related_order_ids[:_RELATED_ORDER_LIMIT]
    limited_product_ids = product_ids[:_PRODUCT_ID_LIMIT]
    limited_category_names = category_names[:_CATEGORY_LIMIT]
    seller_handoff_analysis = handoff["seller_handoff_analysis"][:_SELLER_ID_LIMIT]
    limited_late_handoff_seller_ids = late_handoff_seller_ids[:_SELLER_ID_LIMIT]

    root_cause_analysis = policy_output["root_cause_analysis"]

    evidence_ids: list[str] = [f"order:{order_id}"]
    evidence_ids += [f"item:{item_id}" for item_id in item_ids]
    evidence_ids += [f"payment:{payment_id}" for payment_id in payment_ids]
    evidence_ids += [
        f"seller:{party['party_id']}"
        for party in root_cause_analysis["responsible_parties"]
        if party["party_type"] == "seller"
    ]
    evidence_ids += [f"policy:{cause['cause_code']}" for cause in root_cause_analysis["ranked_causes"]]
    evidence_ids = evidence_ids[:_EVIDENCE_LIMIT]

    return {
        "case_id": case_id,
        "case_assessment": policy_output["case_assessment"],
        "affected_entities": {
            "order_ids": [order_id][:_ORDER_ID_LIMIT],
            "item_ids": item_ids,
            "seller_ids": limited_seller_ids,
            "payment_ids": payment_ids,
        },
        "customer_context": {
            "customer_unique_id": customer_unique_id,
            "related_order_ids": limited_related_order_ids,
        },
        "product_context": {
            "product_ids": limited_product_ids,
            "category_names": limited_category_names,
        },
        "delivery_analysis": {
            "delivered_at": delivery["delivered_at"],
            "estimated_delivery_at": delivery["estimated_delivery_at"],
            "carrier_handoff_at": delivery["carrier_handoff_at"],
            "delivery_variance_hours": delivery["delivery_variance_hours"],
            "seller_handoff_analysis": seller_handoff_analysis,
            "late_handoff_seller_ids": limited_late_handoff_seller_ids,
        },
        "payment_reconciliation": payment_reconciliation,
        "root_cause_analysis": root_cause_analysis,
        "evidence_ids": evidence_ids,
        "financial_resolution": policy_output["financial_resolution"],
        "resolution_actions": policy_output["resolution_actions"],
    }
