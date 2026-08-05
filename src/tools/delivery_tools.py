"""Delivery domain tools: delivery variance + per-seller handoff variance formulas."""
from __future__ import annotations

from src.data_loader import get_table
from src.tools.common import fmt_ts, hours_between


def compute_delivery_variance(order_id: str) -> dict:
    orders = get_table("orders")
    row = orders.loc[orders["order_id"] == order_id]
    if row.empty:
        return {
            "delivered_at": None,
            "estimated_delivery_at": None,
            "carrier_handoff_at": None,
            "delivery_variance_hours": None,
        }
    r = row.iloc[0]
    delivered = r["order_delivered_customer_date"]
    estimated = r["order_estimated_delivery_date"]
    carrier = r["order_delivered_carrier_date"]
    return {
        "delivered_at": fmt_ts(delivered),
        "estimated_delivery_at": fmt_ts(estimated),
        "carrier_handoff_at": fmt_ts(carrier),
        "delivery_variance_hours": hours_between(delivered, estimated),
    }


def compute_seller_handoff(order_id: str) -> dict:
    """handoff_variance_hours = carrier_handoff - earliest shipping_limit_date per seller.

    late_handoff = handoff_variance_hours > 0 (carrier picked up after the seller's limit).
    Sellers are kept in first-appearance order among the order's item rows.
    """
    orders = get_table("orders")
    items = get_table("order_items")
    order_row = orders.loc[orders["order_id"] == order_id]
    if order_row.empty:
        return {"seller_handoff_analysis": [], "late_handoff_seller_ids": []}

    carrier = order_row.iloc[0]["order_delivered_carrier_date"]
    item_rows = items.loc[items["order_id"] == order_id]

    seen_sellers: list[str] = []
    for seller_id in item_rows["seller_id"]:
        if seller_id not in seen_sellers:
            seen_sellers.append(seller_id)

    analysis = []
    late_ids = []
    for seller_id in seen_sellers:
        seller_items = item_rows.loc[item_rows["seller_id"] == seller_id]
        earliest_limit = seller_items["shipping_limit_date"].min()
        variance = hours_between(carrier, earliest_limit)
        late = bool(variance is not None and variance > 0)
        analysis.append(
            {
                "seller_id": seller_id,
                "shipping_limit_at": fmt_ts(earliest_limit),
                "handoff_variance_hours": variance,
                "late_handoff": late,
            }
        )
        if late:
            late_ids.append(seller_id)

    return {"seller_handoff_analysis": analysis, "late_handoff_seller_ids": late_ids}


def get_delivery_context(order_id: str) -> dict:
    """One-call domain fetch combining compute_delivery_variance + compute_seller_handoff,
    so the Delivery Agent can reason over both in a single tool-calling turn instead of
    2 sequential round trips."""
    return {
        "delivery_variance": compute_delivery_variance(order_id),
        "seller_handoff": compute_seller_handoff(order_id),
    }
