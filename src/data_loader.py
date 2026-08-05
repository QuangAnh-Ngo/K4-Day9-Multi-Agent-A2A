"""Loads the 9 Olist CSVs once and caches them in memory as DataFrames.

Timestamp columns are parsed to pandas Timestamp for arithmetic; tool
functions are responsible for formatting them back to the original
'YYYY-MM-DD HH:MM:SS' string shape expected in output JSON.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src.config import DATA_DIR

_FILES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

_TIMESTAMP_COLUMNS = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_items": ["shipping_limit_date"],
    "order_reviews": ["review_creation_date", "review_answer_timestamp"],
}


@lru_cache(maxsize=1)
def _load_all() -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for key, filename in _FILES.items():
        df = pd.read_csv(DATA_DIR / filename)
        for col in _TIMESTAMP_COLUMNS.get(key, []):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        frames[key] = df
    return frames


def get_table(name: str) -> pd.DataFrame:
    """Return a cached DataFrame by logical name (see _FILES keys)."""
    return _load_all()[name]
