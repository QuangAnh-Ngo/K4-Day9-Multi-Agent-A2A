"""Pure-code Verifier (README section 7): checks IDs, amounts, null-handling,
array limits and schema shape on a Coordinator output before it is written to
disk. No LLM judgment call is involved here -- every check is a fixed rule
from README sections 4-6, so this stays deterministic code by design (same
reasoning as src/policy_rules.py).
"""
from __future__ import annotations

import re

from src.data_loader import get_table

_VALID_PRIMARY_ISSUES = {
    "canceled_order_paid",
    "unavailable_order_paid",
    "late_delivery_seller",
    "late_delivery_logistics",
    "valid_split_payment",
    "unsupported_late_claim",
}
_VALID_SECONDARY_ORDER = [
    "multi_item_order",
    "multi_seller_order",
    "split_payment",
    "repeat_customer",
    "multiple_categories",
]
_VALID_CASE_STATUS = {"action_required", "no_action"}
_VALID_PARTY_TYPES = {"platform", "seller", "logistics_provider"}

_ARRAY_LIMITS = {
    ("affected_entities", "order_ids"): 5,
    ("affected_entities", "item_ids"): 5,
    ("affected_entities", "seller_ids"): 3,
    ("affected_entities", "payment_ids"): 5,
    ("customer_context", "related_order_ids"): 5,
    ("product_context", "product_ids"): 5,
    ("product_context", "category_names"): 5,
}

_EVIDENCE_ID_RE = re.compile(
    r"^(order:[^:]+|item:[^:]+:\d+|payment:[^:]+:\d+|seller:[^:]+|policy:[A-Z_]+)$"
)


def _get(d: dict, *path):
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def verify(output: dict, trace: list[dict] | None = None) -> list[str]:
    issues: list[str] = []

    for path, limit in _ARRAY_LIMITS.items():
        value = _get(output, *path)
        if isinstance(value, list) and len(value) > limit:
            issues.append(f"{'.'.join(path)} exceeds limit {limit}: {len(value)} items")

    ranked_causes = _get(output, "root_cause_analysis", "ranked_causes") or []
    if len(ranked_causes) > 3:
        issues.append(f"root_cause_analysis.ranked_causes exceeds limit 3: {len(ranked_causes)}")
    responsible_parties = _get(output, "root_cause_analysis", "responsible_parties") or []
    if len(responsible_parties) > 3:
        issues.append(
            f"root_cause_analysis.responsible_parties exceeds limit 3: {len(responsible_parties)}"
        )
    evidence_ids = output.get("evidence_ids") or []
    if len(evidence_ids) > 20:
        issues.append(f"evidence_ids exceeds limit 20: {len(evidence_ids)}")
    resolution_actions = output.get("resolution_actions") or []
    if len(resolution_actions) > 5:
        issues.append(f"resolution_actions exceeds limit 5: {len(resolution_actions)}")

    primary_issue = _get(output, "case_assessment", "primary_issue")
    if primary_issue not in _VALID_PRIMARY_ISSUES:
        issues.append(f"invalid primary_issue: {primary_issue!r}")

    secondary_issues = _get(output, "case_assessment", "secondary_issues") or []
    if any(s not in _VALID_SECONDARY_ORDER for s in secondary_issues):
        issues.append(f"invalid secondary_issue in {secondary_issues!r}")
    expected_order = [s for s in _VALID_SECONDARY_ORDER if s in secondary_issues]
    if secondary_issues != expected_order:
        issues.append(f"secondary_issues not in business order: {secondary_issues!r}")

    case_status = _get(output, "case_assessment", "case_status")
    if case_status not in _VALID_CASE_STATUS:
        issues.append(f"invalid case_status: {case_status!r}")

    confidence = _get(output, "case_assessment", "confidence")
    if not isinstance(confidence, (int, float)) or not (0 <= confidence <= 1):
        issues.append(f"confidence out of [0,1]: {confidence!r}")

    for party in responsible_parties:
        if party.get("party_type") not in _VALID_PARTY_TYPES:
            issues.append(f"invalid responsible party_type: {party!r}")

    recon = output.get("payment_reconciliation") or {}
    item_ids = _get(output, "affected_entities", "item_ids") or []
    if not item_ids:
        for field in ("expected_total_brl", "difference_brl", "reconciled"):
            if recon.get(field) is not None:
                issues.append(f"payment_reconciliation.{field} should be null with no items")

    refund = _get(output, "financial_resolution", "recommended_refund_brl")
    if not isinstance(refund, (int, float)) or refund < 0:
        issues.append(f"invalid recommended_refund_brl: {refund!r}")

    for eid in evidence_ids:
        if not _EVIDENCE_ID_RE.match(eid):
            issues.append(f"malformed evidence_id: {eid!r}")

    issues.extend(_verify_entities_exist(output))

    if trace is not None:
        trace.append(
            {
                "agent": "verifier",
                "phase": "validate",
                "case_id": output.get("case_id"),
                "issues": issues,
            }
        )
    return issues


def _verify_entities_exist(output: dict) -> list[str]:
    issues: list[str] = []
    orders = get_table("orders")
    items = get_table("order_items")
    payments = get_table("order_payments")
    sellers = get_table("sellers")

    order_ids = _get(output, "affected_entities", "order_ids") or []
    known_order_ids = set(orders["order_id"])
    for oid in order_ids:
        if oid not in known_order_ids:
            issues.append(f"order_id not found in orders.csv: {oid!r}")

    known_item_keys = {
        (r["order_id"], int(r["order_item_id"])) for _, r in items.iterrows()
    } if not items.empty else set()
    for item_id in _get(output, "affected_entities", "item_ids") or []:
        oid, _, seq = item_id.rpartition(":")
        if not seq.isdigit() or (oid, int(seq)) not in known_item_keys:
            issues.append(f"item_id not found in order_items.csv: {item_id!r}")

    known_payment_keys = {
        (r["order_id"], int(r["payment_sequential"])) for _, r in payments.iterrows()
    } if not payments.empty else set()
    for payment_id in _get(output, "affected_entities", "payment_ids") or []:
        oid, _, seq = payment_id.rpartition(":")
        if not seq.isdigit() or (oid, int(seq)) not in known_payment_keys:
            issues.append(f"payment_id not found in order_payments.csv: {payment_id!r}")

    known_seller_ids = set(sellers["seller_id"])
    for seller_id in _get(output, "affected_entities", "seller_ids") or []:
        if seller_id not in known_seller_ids:
            issues.append(f"seller_id not found in sellers.csv: {seller_id!r}")

    return issues
