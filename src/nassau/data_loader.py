"""Strict data ingestion, validation, normalization, and data quality reporting."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nassau.config import (
    CLEAN_PARQUET_PATH,
    DEFAULT_DETOUR_FACTOR,
    FACTORY_COORDS_PATH,
    MIN_SAMPLE_HIGH_CONFIDENCE,
    PROCESSED_DIR,
    PRODUCT_FACTORY_MAP_PATH,
    QUALITY_REPORT_PATH,
    RAW_CSV_PATH,
)
from nassau.date_audit import audit_and_reconstruct_dates
from nassau.geo import attach_coordinates_and_distances

logger = logging.getLogger(__name__)


def load_reference_tables(
    factory_path: Path = FACTORY_COORDS_PATH,
    product_map_path: Path = PRODUCT_FACTORY_MAP_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load factory coordinates and Product ID -> Factory reference mapping."""
    factory_coords = pd.read_csv(factory_path)
    product_map = pd.read_csv(product_map_path)
    return factory_coords, product_map


def normalize_product_name(name: str) -> str:
    """Normalize hyphen spacing (e.g. 'Wonka Bar -Scrum...' -> 'Wonka Bar - Scrum...')."""
    return re.sub(r"\s*-\s*", " - ", str(name).strip())


def clean_postal_code(series: pd.Series, country: pd.Series) -> pd.Series:
    """Preserve Canadian 3-char FSAs and zero-pad US postal codes to 5 digits."""
    s = series.astype(str).str.strip()
    is_us = country.astype(str).str.strip() == "United States"
    return s.where(~is_us, s.str.zfill(5))


def build_clean_dataset(
    raw_path: Path = RAW_CSV_PATH,
    factory_path: Path = FACTORY_COORDS_PATH,
    product_map_path: Path = PRODUCT_FACTORY_MAP_PATH,
    detour_factor: float = DEFAULT_DETOUR_FACTOR,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full ingestion, schema validation, date audit, join, and geo enrichment."""
    raw = pd.read_csv(raw_path, dtype={"Postal Code": str, "Customer ID": str})
    factory_coords, product_map = load_reference_tables(factory_path, product_map_path)

    # Check raw data quality before transformations
    null_counts = {k: int(v) for k, v in raw.isna().sum().items()}
    non_id_cols = [c for c in raw.columns if c != "Row ID"]
    exact_dups_excl_id = int(raw.duplicated(subset=non_id_cols).sum())
    exact_dups_all = int(raw.duplicated().sum())
    dup_order_ids = int(raw.duplicated(subset=["Order ID"]).sum())

    # Preserve raw US short postal code count for report
    raw_us_short_pc = int(
        ((raw["Country/Region"] == "United States") & (raw["Postal Code"].str.len() < 5)).sum()
    )

    # Date corruption audit & reconstruction
    df, date_audit = audit_and_reconstruct_dates(raw)

    # Extract base order ID (CC-YYYY-NNNNNN) for multi-factory & group-leakage checks
    df["base_order_id"] = df["Order ID"].str.extract(r"^([A-Z]{2}-\d{4}-\d+)")[0]

    # Postal code cleaning
    df["postal_code_clean"] = clean_postal_code(df["Postal Code"], df["Country/Region"])

    # Product name whitespace mismatch audit & strict Product ID join
    df["product_name_norm"] = df["Product Name"].map(normalize_product_name)
    raw_name_mismatches = (
        df.merge(
            product_map[["product_id", "canonical_product_name"]],
            left_on="Product ID",
            right_on="product_id",
            how="left",
        )
    )
    mismatch_rows = raw_name_mismatches[
        raw_name_mismatches["Product Name"] != raw_name_mismatches["canonical_product_name"]
    ]
    name_mismatch_summary = [
        {
            "product_id": pid,
            "raw_name": rn,
            "canonical_name": cn,
            "rows": int(cnt),
        }
        for (pid, rn, cn), cnt in mismatch_rows.groupby(
            ["Product ID", "Product Name", "canonical_product_name"]
        )
        .size()
        .items()
    ]

    # Strict join on Product ID (NOT fragile string matching on Product Name!)
    df = df.merge(
        product_map[
            [
                "product_id",
                "canonical_product_name",
                "current_factory",
                "compatibility_group",
            ]
        ],
        how="left",
        left_on="Product ID",
        right_on="product_id",
    ).drop(columns=["product_id"])

    unmapped_count = int(df["current_factory"].isna().sum())
    if unmapped_count > 0:
        missing_pids = df.loc[df["current_factory"].isna(), "Product ID"].unique().tolist()
        raise ValueError(f"Found {unmapped_count} unmapped rows for Product IDs: {missing_pids}")

    # Derived commercial & calendar columns
    df["unit_price"] = (df["Sales"] / df["Units"]).round(4)
    df["unit_cost"] = (df["Cost"] / df["Units"]).round(4)
    df["gross_margin_pct"] = np.where(df["Sales"] > 0, df["Gross Profit"] / df["Sales"] * 100.0, 0.0)
    df["gp_diff"] = (df["Gross Profit"] - (df["Sales"] - df["Cost"])).abs()

    df["order_year"] = df["orig_order_date"].dt.year
    df["order_month"] = df["orig_order_date"].dt.month
    df["order_quarter"] = df["orig_order_date"].dt.quarter
    df["order_dow"] = df["orig_order_date"].dt.dayofweek
    df["order_is_weekend"] = (df["order_dow"] >= 5).astype(int)
    df["is_holiday_peak"] = df["order_month"].isin([9, 11, 12]).astype(int)

    # Tukey 1.5x IQR extreme lead-time outlier flag (flagged, NOT dropped from accounting totals)
    q1_lt = float(df["lead_time_days"].quantile(0.25))
    q3_lt = float(df["lead_time_days"].quantile(0.75))
    iqr_lt = q3_lt - q1_lt
    lt_iqr_low = q1_lt - 1.5 * iqr_lt
    lt_iqr_high = q3_lt + 1.5 * iqr_lt
    df["is_lead_time_outlier"] = (df["lead_time_days"] < lt_iqr_low) | (df["lead_time_days"] > lt_iqr_high)
    outlier_rows_df = df[df["is_lead_time_outlier"]]

    # Geospatial enrichment
    df = attach_coordinates_and_distances(df, factory_coords, detour_factor=detour_factor)

    # Duplicate flag (marked, NOT silently deleted — preserves accounting totals)
    df["is_exact_dup_excl_rowid"] = df.duplicated(subset=non_id_cols, keep="first")

    # Multi-factory base orders sharing exact same Ship Date (critical causal finding!)
    base_grp = df.groupby("base_order_id").agg(
        n_factories=("current_factory", "nunique"),
        n_ship_dates=("ship_date_raw", "nunique"),
        n_city_states=("State/Province", "nunique"),
        n_cities=("City", "nunique"),
    )
    multi_factory_orders = int((base_grp["n_factories"] > 1).sum())
    multi_factory_same_sd = int(
        ((base_grp["n_factories"] > 1) & (base_grp["n_ship_dates"] == 1)).sum()
    )
    multi_city_base_orders = base_grp[base_grp["n_cities"] > 1].index.tolist()

    # Product ID prefix vs Division mismatch
    pid_prefix = df["Product ID"].str.split("-").str[0]
    prefix_div_mismatch = df[
        ((pid_prefix == "OTH") & (df["Division"] != "Other"))
        | ((pid_prefix == "SUG") & (df["Division"] != "Sugar"))
        | ((pid_prefix == "CHO") & (df["Division"] != "Chocolate"))
    ]
    prefix_mismatch_list = [
        {
            "product_id": pid,
            "product_name": pn,
            "division": div,
            "rows": int(cnt),
        }
        for (pid, pn, div), cnt in prefix_div_mismatch.groupby(
            ["Product ID", "canonical_product_name", "Division"]
        )
        .size()
        .items()
    ]

    # Unit price & cost constancy check
    constant_pricing = bool(
        (df.groupby("Product ID")["unit_price"].nunique().max() == 1)
        and (df.groupby("Product ID")["unit_cost"].nunique().max() == 1)
    )

    # Positivity matrix check: Product x Factory observed cells
    n_products = int(df["Product ID"].nunique())
    n_factories = int(factory_coords["factory"].nunique())
    observed_pf_cells = int(df.groupby(["Product ID", "current_factory"]).ngroups)
    total_pf_cells = n_products * n_factories

    # Sparse SKU check
    sku_counts = df.groupby(["Product ID", "canonical_product_name"]).size()
    sparse_skus = [
        {"product_id": pid, "product_name": pn, "rows": int(cnt)}
        for (pid, pn), cnt in sku_counts.items()
        if cnt < MIN_SAMPLE_HIGH_CONFIDENCE
    ]

    quality_report: dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count_raw": int(len(raw.columns)),
        "column_count_clean": int(len(df.columns)),
        "null_counts_raw": null_counts,
        "total_nulls_raw": int(sum(null_counts.values())),
        "exact_duplicates_all_cols": exact_dups_all,
        "exact_duplicates_excl_row_id": exact_dups_excl_id,
        "duplicate_order_id_rows": dup_order_ids,
        "unique_order_ids": int(df["Order ID"].nunique()),
        "unique_base_orders": int(df["base_order_id"].nunique()),
        "unique_customers": int(df["Customer ID"].nunique()),
        "countries": {k: int(v) for k, v in df["Country/Region"].value_counts().items()},
        "us_short_postal_codes_padded": raw_us_short_pc,
        "unmapped_product_rows": unmapped_count,
        "product_name_mismatches_fixed": name_mismatch_summary,
        "prefix_division_mismatches": prefix_mismatch_list,
        "multi_city_base_orders": multi_city_base_orders,
        "financial_integrity": {
            "total_sales": round(float(df["Sales"].sum()), 2),
            "total_cost": round(float(df["Cost"].sum()), 2),
            "total_gross_profit": round(float(df["Gross Profit"].sum()), 2),
            "overall_gross_margin_pct": round(
                float(df["Gross Profit"].sum() / df["Sales"].sum() * 100), 2
            ),
            "total_units": int(df["Units"].sum()),
            "max_abs_gp_discrepancy": float(df["gp_diff"].max()),
            "negative_sales_rows": int((df["Sales"] <= 0).sum()),
            "negative_profit_rows": int((df["Gross Profit"] < 0).sum()),
            "constant_unit_price_and_cost_per_sku": constant_pricing,
        },
        "causal_identifiability": {
            "observed_product_factory_cells": observed_pf_cells,
            "total_product_factory_cells": total_pf_cells,
            "missing_cells_pct": round(
                (1 - observed_pf_cells / total_pf_cells) * 100, 1
            ),
            "multi_factory_base_orders": multi_factory_orders,
            "multi_factory_same_ship_date": multi_factory_same_sd,
            "multi_factory_same_ship_date_pct": round(
                multi_factory_same_sd / multi_factory_orders * 100, 2
            )
            if multi_factory_orders
            else 0.0,
        },
        "sparse_skus_below_30_rows": sorted(sparse_skus, key=lambda x: x["rows"]),
        "coord_precision_counts": {
            k: int(v) for k, v in df["coord_precision"].value_counts().items()
        },
        "date_audit": date_audit,
        "outlier_audit": {
            "method": "Tukey 1.5x IQR on reconstructed lead_time_days",
            "q1_days": round(q1_lt, 2),
            "q3_days": round(q3_lt, 2),
            "iqr_days": round(iqr_lt, 2),
            "lower_bound_days": round(lt_iqr_low, 2),
            "upper_bound_days": round(lt_iqr_high, 2),
            "lead_time_outlier_count": int(len(outlier_rows_df)),
            "lead_time_outlier_row_ids": [int(x) for x in outlier_rows_df["Row ID"].tolist()],
            "note": (
                "Extreme lead-time outliers are flagged in orders_clean.parquet to preserve exact "
                "accounting totals and excluded from the ML training-ready feature matrix."
            ),
        },
        "detour_factor_default": detour_factor,
    }

    if save_outputs:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(CLEAN_PARQUET_PATH, index=False)
        QUALITY_REPORT_PATH.write_text(json.dumps(quality_report, indent=2), encoding="utf-8")
        logger.info("Saved clean dataset (%d rows) to %s", len(df), CLEAN_PARQUET_PATH)

    return df, quality_report
