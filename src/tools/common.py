"""Shared numeric/timestamp helpers used by every deterministic tool."""
from __future__ import annotations

import math

import pandas as pd


def round2(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return round(float(value), 2)


def fmt_ts(ts) -> str | None:
    if ts is None or pd.isna(ts):
        return None
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def hours_between(later, earlier) -> float | None:
    """(later - earlier) in hours, rounded to 2 decimals; None if either side is missing."""
    if later is None or earlier is None or pd.isna(later) or pd.isna(earlier):
        return None
    delta = later - earlier
    return round2(delta.total_seconds() / 3600)


def ordered_unique(values: list) -> list:
    seen = []
    for v in values:
        if v not in seen:
            seen.append(v)
    return seen
