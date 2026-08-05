"""Deterministic consequences of a primary_issue classification (README section 4).

Design (per explicit decision, Option B): the Policy Agent LLM is the ONLY
place that decides *which* primary_issue applies -- that is the one genuine
judgment call, weighing the six EC_POLICY_V2 conditions against evidence.
Everything that follows from that single label (refund source, case_status,
action list, root cause, responsible party, secondary issue ordering) is a
fixed 1:1 lookup already fully specified in the README table, so it is
derived here as data lookups rather than being re-derived by the LLM.
"""
from __future__ import annotations

_PRIMARY_ISSUE_RULES = {
    "canceled_order_paid": {
        "case_status": "action_required",
        "refund_source": "payment_total_brl",
        "primary_action": "issue_full_refund",
        "root_cause": "ORDER_CANCELED_AFTER_PAYMENT",
        "party_type": "platform",
    },
    "unavailable_order_paid": {
        "case_status": "action_required",
        "refund_source": "payment_total_brl",
        "primary_action": "issue_full_refund",
        "root_cause": "ORDER_UNAVAILABLE_AFTER_PAYMENT",
        "party_type": "platform",
    },
    "late_delivery_seller": {
        "case_status": "action_required",
        "refund_source": "freight_total_brl",
        "primary_action": "refund_freight",
        "root_cause": "SELLER_HANDOFF_AFTER_LIMIT",
        "party_type": "seller",
    },
    "late_delivery_logistics": {
        "case_status": "action_required",
        "refund_source": "freight_total_brl",
        "primary_action": "refund_freight",
        "root_cause": "CARRIER_DELIVERED_AFTER_ESTIMATE",
        "party_type": "logistics_provider",
    },
    "valid_split_payment": {
        "case_status": "no_action",
        "refund_source": None,
        "primary_action": "explain_valid_split_payment",
        "root_cause": "MULTIPLE_PAYMENTS_RECONCILED",
        "party_type": None,
    },
    "unsupported_late_claim": {
        "case_status": "no_action",
        "refund_source": None,
        "primary_action": "reject_late_refund",
        "root_cause": "DELIVERY_WITHIN_ESTIMATE",
        "party_type": None,
    },
}

_SECONDARY_ISSUE_ORDER = [
    "multi_item_order",
    "multi_seller_order",
    "split_payment",
    "repeat_customer",
    "multiple_categories",
]

_PLATFORM_ID = "OLIST_PLATFORM"
_LOGISTICS_ID = "LOGISTICS_PROVIDER"


def derive_secondary_issues(evidence: dict) -> list[str]:
    return [flag for flag in _SECONDARY_ISSUE_ORDER if evidence.get(flag)]


def derive_refund(primary_issue: str, payment_reconciliation: dict) -> float:
    source = _PRIMARY_ISSUE_RULES[primary_issue]["refund_source"]
    if source is None:
        return 0.0
    value = payment_reconciliation.get(source)
    return round(value, 2) if value is not None else 0.0


def derive_root_cause(primary_issue: str) -> list[dict]:
    return [{"cause_code": _PRIMARY_ISSUE_RULES[primary_issue]["root_cause"], "rank": 1}]


def derive_responsible_parties(primary_issue: str, late_handoff_seller_ids: list[str]) -> list[dict]:
    party_type = _PRIMARY_ISSUE_RULES[primary_issue]["party_type"]
    if party_type == "platform":
        return [{"party_type": "platform", "party_id": _PLATFORM_ID}]
    if party_type == "logistics_provider":
        return [{"party_type": "logistics_provider", "party_id": _LOGISTICS_ID}]
    if party_type == "seller":
        return [{"party_type": "seller", "party_id": sid} for sid in late_handoff_seller_ids[:3]]
    return []


def derive_resolution_actions(primary_issue: str, evidence: dict, case_status: str) -> list[str]:
    actions = [_PRIMARY_ISSUE_RULES[primary_issue]["primary_action"]]

    if primary_issue == "late_delivery_seller":
        actions.append("review_seller_handoff")
    elif primary_issue == "late_delivery_logistics":
        actions.append("review_carrier_delay")

    # README's worked example (section 6, order eb09635680fadffb33358e40b05c9029,
    # late_delivery_seller/action_required) omits verify_refund_completion, so it is
    # scoped to full-payment refunds (canceled/unavailable) rather than every
    # action_required case.
    if (
        case_status == "action_required"
        and _PRIMARY_ISSUE_RULES[primary_issue]["refund_source"] == "payment_total_brl"
    ):
        actions.append("verify_refund_completion")

    if evidence.get("multi_seller_order"):
        actions.append("coordinate_multi_seller_case")

    if evidence.get("split_payment") and primary_issue != "valid_split_payment":
        actions.append("verify_payment_allocation")

    return actions[:5]


def derive_policy_output(primary_issue: str, confidence: float, evidence: dict) -> dict:
    """evidence must contain: multi_item_order, multi_seller_order, split_payment,
    repeat_customer, multiple_categories, late_handoff_seller_ids, payment_reconciliation."""
    payment_reconciliation = evidence.get("payment_reconciliation") or {}
    case_status = _PRIMARY_ISSUE_RULES[primary_issue]["case_status"]

    return {
        "case_assessment": {
            "primary_issue": primary_issue,
            "secondary_issues": derive_secondary_issues(evidence),
            "case_status": case_status,
            "confidence": confidence,
        },
        "root_cause_analysis": {
            "ranked_causes": derive_root_cause(primary_issue),
            "responsible_parties": derive_responsible_parties(
                primary_issue, evidence.get("late_handoff_seller_ids", [])
            ),
        },
        "financial_resolution": {
            "currency": "BRL",
            "recommended_refund_brl": derive_refund(primary_issue, payment_reconciliation),
        },
        "resolution_actions": derive_resolution_actions(primary_issue, evidence, case_status),
    }
