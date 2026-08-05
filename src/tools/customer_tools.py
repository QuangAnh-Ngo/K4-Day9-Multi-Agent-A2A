"""Customer domain tools: identity resolution and cross-order history."""
from __future__ import annotations

from src.data_loader import get_table


def get_customer_for_order(order_id: str) -> dict | None:
    orders = get_table("orders")
    customers = get_table("customers")
    order_row = orders.loc[orders["order_id"] == order_id]
    if order_row.empty:
        return None
    customer_id = order_row.iloc[0]["customer_id"]
    cust_row = customers.loc[customers["customer_id"] == customer_id]
    if cust_row.empty:
        return None
    r = cust_row.iloc[0]
    return {
        "customer_id": r["customer_id"],
        "customer_unique_id": r["customer_unique_id"],
        "customer_zip_code_prefix": int(r["customer_zip_code_prefix"]),
        "customer_city": r["customer_city"],
        "customer_state": r["customer_state"],
    }


def get_related_order_ids(customer_unique_id: str, exclude_order_id: str) -> list[str]:
    """All other order_ids sharing the same customer_unique_id, oldest purchase first."""
    orders = get_table("orders")
    customers = get_table("customers")
    cust_ids = customers.loc[
        customers["customer_unique_id"] == customer_unique_id, "customer_id"
    ]
    related = orders.loc[orders["customer_id"].isin(cust_ids)]
    related = related.loc[related["order_id"] != exclude_order_id]
    related = related.sort_values("order_purchase_timestamp")
    return related["order_id"].tolist()


def get_customer_context(order_id: str) -> dict:
    """One-call domain fetch combining get_customer_for_order + get_related_order_ids,
    so the Customer Agent can reason over identity + history in a single tool-calling
    turn instead of 2 sequential dependent round trips."""
    customer = get_customer_for_order(order_id)
    related_order_ids = (
        get_related_order_ids(customer["customer_unique_id"], order_id) if customer else []
    )
    return {"customer": customer, "related_order_ids": related_order_ids}
