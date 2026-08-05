"""Payment domain tools: payment rows + reconciliation formula from README section 4."""
from __future__ import annotations

from src.data_loader import get_table
from src.tools.common import round2
from src.tools.order_tools import get_items


def get_payments(order_id: str) -> list[dict]:
    payments = get_table("order_payments")
    rows = payments.loc[payments["order_id"] == order_id].sort_values("payment_sequential")
    result = []
    for _, r in rows.iterrows():
        result.append(
            {
                "payment_id": f"{order_id}:{int(r['payment_sequential'])}",
                "payment_sequential": int(r["payment_sequential"]),
                "payment_type": r["payment_type"],
                "payment_value": float(r["payment_value"]),
            }
        )
    return result


def compute_payment_reconciliation(order_id: str) -> dict:
    """expected_total = sum(price)+sum(freight); reconciled = |payment - expected| <= 0.10 BRL.

    Per README: order with no item rows => expected_total_brl, difference_brl,
    reconciled must be null. Re-fetches items/payments internally so the agent
    only needs to pass order_id (no float transcription through the model).
    """
    items = get_items(order_id)
    payments = get_payments(order_id)
    payment_total = round2(sum(p["payment_value"] for p in payments))

    if items:
        item_total = round2(sum(i["price"] for i in items))
        freight_total = round2(sum(i["freight_value"] for i in items))
        expected_total = round2(item_total + freight_total)
        difference = round2(payment_total - expected_total)
        reconciled = abs(difference) <= 0.10
    else:
        item_total = None
        freight_total = None
        expected_total = None
        difference = None
        reconciled = None

    payment_types = []
    for p in payments:
        if p["payment_type"] not in payment_types:
            payment_types.append(p["payment_type"])

    return {
        "currency": "BRL",
        "item_total_brl": item_total,
        "freight_total_brl": freight_total,
        "expected_total_brl": expected_total,
        "payment_total_brl": payment_total,
        "difference_brl": difference,
        "reconciled": reconciled,
        "payment_types": payment_types,
    }


def get_payment_context(order_id: str) -> dict:
    """One-call domain fetch combining get_payments + compute_payment_reconciliation,
    so the Payment Agent can reason over rows + reconciliation in a single tool-calling
    turn instead of 2 sequential round trips."""
    return {
        "payments": get_payments(order_id),
        "reconciliation": compute_payment_reconciliation(order_id),
    }
