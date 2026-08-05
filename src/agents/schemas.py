"""OpenAI-style tool schemas for every agent (fetch tools + one submit tool each).

Design choice: submit tools stay lean (IDs + booleans), never asking the
model to retype floats it already saw from a tool result. The Coordinator
re-derives every numeric field (delivery variance, payment reconciliation,
refund amount) by calling the exact same deterministic tool functions again
directly in Python -- so LLM transcription errors on numbers cannot affect
the final output. Agents still must call the real data tools and reason
over the results; only free-typing of numbers is avoided.
"""
from __future__ import annotations


def _fn(name: str, description: str, parameters: dict) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


_STRING_ARRAY = {"type": "array", "items": {"type": "string"}}

CUSTOMER_TOOLS = [
    _fn(
        "get_customer_context",
        "Look up the customer identity (customer_id, customer_unique_id, location) and every "
        "other order_id from the same customer_unique_id, for an order_id.",
        {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    ),
    _fn(
        "submit_customer_evidence",
        "Finish the investigation and report customer identity/history findings.",
        {
            "type": "object",
            "properties": {
                "customer_unique_id": {"type": ["string", "null"]},
                "related_order_ids": _STRING_ARRAY,
                "repeat_customer": {"type": "boolean"},
            },
            "required": ["customer_unique_id", "related_order_ids", "repeat_customer"],
        },
    ),
]

ORDER_PRODUCT_TOOLS = [
    _fn(
        "get_order_context",
        "Look up the order's status/timestamps plus every item, seller and product "
        "(with English category name) for an order_id, in one call.",
        {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    ),
    _fn(
        "submit_order_product_evidence",
        "Finish the investigation and report order/item/seller/product findings.",
        {
            "type": "object",
            "properties": {
                "order_status": {"type": ["string", "null"]},
                "item_ids": _STRING_ARRAY,
                "seller_ids": _STRING_ARRAY,
                "product_ids": _STRING_ARRAY,
                "category_names": _STRING_ARRAY,
                "multi_item_order": {"type": "boolean"},
                "multi_seller_order": {"type": "boolean"},
                "multiple_categories": {"type": "boolean"},
            },
            "required": [
                "order_status",
                "item_ids",
                "seller_ids",
                "product_ids",
                "category_names",
                "multi_item_order",
                "multi_seller_order",
                "multiple_categories",
            ],
        },
    ),
]

PAYMENT_TOOLS = [
    _fn(
        "get_payment_context",
        "List every payment row and the item+freight vs payment reconciliation "
        "(per EC_POLICY_V2 formulas) for an order_id, in one call.",
        {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    ),
    _fn(
        "submit_payment_evidence",
        "Finish the investigation and report payment findings.",
        {
            "type": "object",
            "properties": {
                "payment_ids": _STRING_ARRAY,
                "split_payment": {"type": "boolean"},
            },
            "required": ["payment_ids", "split_payment"],
        },
    ),
]

DELIVERY_TOOLS = [
    _fn(
        "get_delivery_context",
        "Compute delivered_at vs estimated_delivery_at variance (hours) and per-seller carrier "
        "handoff variance against shipping_limit_date, for an order_id, in one call.",
        {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    ),
    _fn(
        "submit_delivery_evidence",
        "Finish the investigation and report delivery findings.",
        {
            "type": "object",
            "properties": {
                "late_delivery": {"type": "boolean"},
                "late_handoff_seller_ids": _STRING_ARRAY,
            },
            "required": ["late_delivery", "late_handoff_seller_ids"],
        },
    ),
]

POLICY_TOOLS = [
    _fn(
        "submit_policy_decision",
        "Report which EC_POLICY_V2 primary issue applies to this case.",
        {
            "type": "object",
            "properties": {
                "primary_issue": {
                    "type": "string",
                    "enum": [
                        "canceled_order_paid",
                        "unavailable_order_paid",
                        "late_delivery_seller",
                        "late_delivery_logistics",
                        "valid_split_payment",
                        "unsupported_late_claim",
                    ],
                },
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "rationale": {
                    "type": "string",
                    "description": "One sentence: which condition in the table matched and why.",
                },
            },
            "required": ["primary_issue", "confidence", "rationale"],
        },
    ),
]
