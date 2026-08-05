"""Order & Product domain tools: order, items, sellers, products/category lookups."""
from __future__ import annotations

from src.data_loader import get_table
from src.tools.common import fmt_ts, ordered_unique


def get_order(order_id: str) -> dict | None:
    orders = get_table("orders")
    row = orders.loc[orders["order_id"] == order_id]
    if row.empty:
        return None
    r = row.iloc[0]
    return {
        "order_id": r["order_id"],
        "customer_id": r["customer_id"],
        "order_status": r["order_status"],
        "order_purchase_timestamp": fmt_ts(r["order_purchase_timestamp"]),
        "order_approved_at": fmt_ts(r["order_approved_at"]),
        "order_delivered_carrier_date": fmt_ts(r["order_delivered_carrier_date"]),
        "order_delivered_customer_date": fmt_ts(r["order_delivered_customer_date"]),
        "order_estimated_delivery_date": fmt_ts(r["order_estimated_delivery_date"]),
    }


def get_items(order_id: str) -> list[dict]:
    items = get_table("order_items")
    rows = items.loc[items["order_id"] == order_id].sort_values("order_item_id")
    result = []
    for _, r in rows.iterrows():
        result.append(
            {
                "item_id": f"{order_id}:{int(r['order_item_id'])}",
                "order_item_id": int(r["order_item_id"]),
                "product_id": r["product_id"],
                "seller_id": r["seller_id"],
                "price": float(r["price"]),
                "freight_value": float(r["freight_value"]),
                "shipping_limit_date": fmt_ts(r["shipping_limit_date"]),
            }
        )
    return result


def get_sellers(seller_ids: list[str]) -> list[dict]:
    sellers = get_table("sellers")
    rows = sellers.loc[sellers["seller_id"].isin(seller_ids)]
    return [
        {
            "seller_id": r["seller_id"],
            "seller_zip_code_prefix": int(r["seller_zip_code_prefix"]),
            "seller_city": r["seller_city"],
            "seller_state": r["seller_state"],
        }
        for _, r in rows.iterrows()
    ]


def get_products(product_ids: list[str]) -> list[dict]:
    products = get_table("products")
    translation = get_table("category_translation")
    trans_map = dict(
        zip(translation["product_category_name"], translation["product_category_name_english"])
    )
    rows = products.loc[products["product_id"].isin(product_ids)]
    result = []
    for _, r in rows.iterrows():
        pt_name = r["product_category_name"]
        has_name = isinstance(pt_name, str)
        result.append(
            {
                "product_id": r["product_id"],
                "product_category_name": pt_name if has_name else None,
                "category_name": trans_map.get(pt_name, pt_name) if has_name else None,
            }
        )
    return result


def get_order_context(order_id: str) -> dict:
    """One-call domain fetch combining get_order + get_items + get_sellers + get_products,
    so the Order & Product Agent can reason over everything in a single tool-calling turn
    instead of 4 sequential dependent round trips (keeps token/latency cost per case low
    without changing what real data the agent reasons over)."""
    order = get_order(order_id)
    items = get_items(order_id)
    seller_ids = ordered_unique([item["seller_id"] for item in items])
    product_ids = ordered_unique([item["product_id"] for item in items])
    sellers = get_sellers(seller_ids)
    products = get_products(product_ids)
    product_category = {p["product_id"]: p["category_name"] for p in products}
    category_names = ordered_unique(
        [product_category[pid] for pid in product_ids if product_category.get(pid)]
    )
    return {
        "order": order,
        "items": items,
        "sellers": sellers,
        "products": products,
        "category_names": category_names,
    }
