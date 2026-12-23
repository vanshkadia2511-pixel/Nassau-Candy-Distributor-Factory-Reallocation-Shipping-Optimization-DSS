"""Forensic detection and transparent reconstruction of date-shift corruption."""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from nassau.config import EXPECTED_SHIP_DAY_SHIFT_FALLBACK

logger = logging.getLogger(__name__)

_ORDER_ID_PATTERN = re.compile(r"^(?P<prefix>[A-Z]{2})-(?P<year>\d{4})-(?P<cust>\d+)-(?P<prod>.+)$")


def parse_order_id_components(order_ids: pd.Series) -> pd.DataFrame:
    """Extract country prefix, embedded year, customer ID, and product ID from Order ID."""
    extracted = order_ids.astype(str).str.extract(_ORDER_ID_PATTERN)
    extracted["oid_year"] = pd.to_numeric(extracted["year"], errors="coerce").astype("Int64")
    return extracted.rename(
        columns={
            "prefix": "oid_country_prefix",
            "cust": "oid_customer_id",
            "prod": "oid_product_id",
        }
    )[["oid_country_prefix", "oid_year", "oid_customer_id", "oid_product_id"]]


def audit_and_reconstruct_dates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit Order Date / Ship Date consistency and recover true operational lead times.

    In the source CSV, 4 Order ID years (2021-2024) are collapsed into 2 Order Date years
    (2024-2025) and Ship Date is shifted forward by exactly +2,000 days from the original
    Ship Date. Rather than hardcoding blindly, we infer K empirically from Same Day orders
    and verify that reconstructed Same Day lead times fall cleanly in [0, 1] days.
    """
    out = df.copy()

    # Parse raw DD-MM-YYYY dates strictly
    out["order_date_raw"] = pd.to_datetime(out["Order Date"], format="%d-%m-%Y", errors="raise")
    out["ship_date_raw"] = pd.to_datetime(out["Ship Date"], format="%d-%m-%Y", errors="raise")
    out["raw_lead_time_days"] = (out["ship_date_raw"] - out["order_date_raw"]).dt.days

    parts = parse_order_id_components(out["Order ID"])
    for col in parts.columns:
        out[col] = parts[col]

    # Build original order date candidate using embedded Order ID year + month/day
    # Handle Feb 29 defensively if it ever appears
    od_month = out["order_date_raw"].dt.month
    od_day = out["order_date_raw"].dt.day
    is_feb29 = (od_month == 2) & (od_day == 29)
    safe_day = np.where(is_feb29, 28, od_day)
    out["orig_order_date"] = pd.to_datetime(
        {
            "year": out["oid_year"].astype(int),
            "month": od_month,
            "day": safe_day,
        }
    )

    # Detect whether date corruption is present
    raw_min = int(out["raw_lead_time_days"].min())
    raw_max = int(out["raw_lead_time_days"].max())
    raw_mean = float(out["raw_lead_time_days"].mean())
    raw_median = float(out["raw_lead_time_days"].median())
    raw_std = float(out["raw_lead_time_days"].std())
    date_shift_detected = raw_min > 365

    # Infer shift K from Same Day orders (minimum observed gap between ship_date_raw and orig_order_date)
    same_day_mask = out["Ship Mode"] == "Same Day"
    if date_shift_detected and same_day_mask.any():
        candidate_offsets = (out.loc[same_day_mask, "ship_date_raw"] - out.loc[same_day_mask, "orig_order_date"]).dt.days
        inferred_k = int(candidate_offsets.min())
    else:
        inferred_k = 0 if not date_shift_detected else EXPECTED_SHIP_DAY_SHIFT_FALLBACK

    if date_shift_detected:
        out["orig_ship_date"] = out["ship_date_raw"] - pd.to_timedelta(inferred_k, unit="D")
        out["lead_time_days"] = (out["orig_ship_date"] - out["orig_order_date"]).dt.days
        out["date_reconstructed"] = True
        logger.warning(
            "Synthetic date shift detected (raw lead time %d-%d days). "
            "Applied empirical K=%d day Ship Date offset & Order ID year restoration.",
            raw_min,
            raw_max,
            inferred_k,
        )
    else:
        out["orig_order_date"] = out["order_date_raw"]
        out["orig_ship_date"] = out["ship_date_raw"]
        out["lead_time_days"] = out["raw_lead_time_days"]
        out["date_reconstructed"] = False

    # Diagnostic cross-checks
    oid_yr_to_od_yr = (
        out.groupby(["oid_year", out["order_date_raw"].dt.year]).size().reset_index(name="rows")
    )
    od_yr_collisions = int(
        (out.groupby("order_date_raw")["oid_year"].nunique() > 1).sum()
    )
    od_unique_dates = int(out["order_date_raw"].nunique())

    # Check if reconstructed lead times match realistic shipping tier ordering
    sm_summary = {}
    for sm, grp in out.groupby("Ship Mode"):
        sm_summary[str(sm)] = {
            "count": int(len(grp)),
            "min": int(grp["lead_time_days"].min()),
            "max": int(grp["lead_time_days"].max()),
            "mean": round(float(grp["lead_time_days"].mean()), 4),
            "median": float(grp["lead_time_days"].median()),
            "std": round(float(grp["lead_time_days"].std()), 4),
        }

    audit = {
        "date_shift_detected": bool(date_shift_detected),
        "inferred_ship_date_shift_days": int(inferred_k),
        "raw_order_date_min": out["order_date_raw"].min().strftime("%Y-%m-%d"),
        "raw_order_date_max": out["order_date_raw"].max().strftime("%Y-%m-%d"),
        "raw_ship_date_min": out["ship_date_raw"].min().strftime("%Y-%m-%d"),
        "raw_ship_date_max": out["ship_date_raw"].max().strftime("%Y-%m-%d"),
        "raw_lead_time_stats": {
            "min": raw_min,
            "max": raw_max,
            "mean": round(raw_mean, 2),
            "median": round(raw_median, 2),
            "std": round(raw_std, 2),
        },
        "order_date_year_collapse_collisions": od_yr_collisions,
        "order_date_unique_dates": od_unique_dates,
        "collision_share_pct": round(od_yr_collisions / od_unique_dates * 100, 2),
        "oid_year_to_raw_od_year": [
            {
                "oid_year": int(r["oid_year"]),
                "raw_order_date_year": int(r["order_date_raw"]),
                "rows": int(r["rows"]),
            }
            for _, r in oid_yr_to_od_yr.iterrows()
        ],
        "feb29_raw_order_dates": int(is_feb29.sum()),
        "feb29_raw_ship_dates": int(
            ((out["ship_date_raw"].dt.month == 2) & (out["ship_date_raw"].dt.day == 29)).sum()
        ),
        "reconstructed_order_date_min": out["orig_order_date"].min().strftime("%Y-%m-%d"),
        "reconstructed_order_date_max": out["orig_order_date"].max().strftime("%Y-%m-%d"),
        "reconstructed_lead_time_stats": {
            "min": int(out["lead_time_days"].min()),
            "max": int(out["lead_time_days"].max()),
            "mean": round(float(out["lead_time_days"].mean()), 4),
            "median": float(out["lead_time_days"].median()),
            "std": round(float(out["lead_time_days"].std()), 4),
        },
        "reconstructed_by_ship_mode": sm_summary,
        "negative_reconstructed_lead_times": int((out["lead_time_days"] < 0).sum()),
        "extreme_reconstructed_gt_8_days": int((out["lead_time_days"] > 8).sum()),
    }
    return out, audit
