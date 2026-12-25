"""Exploratory Data Analysis & inferential statistical diagnostics."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from scipy import stats

from nassau.config import EDA_SUMMARY_PATH, PROCESSED_DIR, SHIP_MODE_ORDER
from nassau.geo import (
    evaluate_demand_zone_clustering,
    evaluate_region_product_congestion,
    evaluate_route_performance_clustering,
)


def _one_way_anova_eta2(df: pd.DataFrame, group_col: str | list[str], target_col: str) -> dict[str, Any]:
    """Compute one-way ANOVA F-stat, p-value, eta-squared, and Kruskal-Wallis H-stat."""
    if isinstance(group_col, list):
        grp_key = df[group_col].astype(str).agg(" | ".join, axis=1)
        label = " + ".join(group_col)
    else:
        grp_key = df[group_col].astype(str)
        label = group_col

    groups = [g[target_col].to_numpy(dtype=float) for _, g in df.groupby(grp_key) if len(g) >= 1]
    all_vals = df[target_col].to_numpy(dtype=float)
    grand_mean = float(all_vals.mean())
    ss_between = sum(len(g) * (float(g.mean()) - grand_mean) ** 2 for g in groups)
    ss_total = float(((all_vals - grand_mean) ** 2).sum())
    eta2 = ss_between / ss_total if ss_total > 0 else 0.0

    non_empty = [g for g in groups if len(g) >= 2]
    f_stat, p_val = stats.f_oneway(*non_empty) if len(non_empty) >= 2 else (0.0, 1.0)
    kw_stat, kw_p = stats.kruskal(*non_empty) if len(non_empty) >= 2 else (0.0, 1.0)

    return {
        "feature": label,
        "n_groups": len(groups),
        "eta_squared": round(float(eta2), 5),
        "eta_squared_pct": round(float(eta2 * 100), 3),
        "f_stat": round(float(f_stat), 3),
        "p_value": float(p_val),
        "kruskal_h": round(float(kw_stat), 3),
        "kruskal_p": float(kw_p),
    }


def compute_eda_summary(df: pd.DataFrame, save_outputs: bool = True) -> dict[str, Any]:
    """Generate comprehensive EDA tables, statistical tests, and clustering evaluation."""
    target = "lead_time_days"

    # ANOVA / Kruskal-Wallis variance-explained battery
    anova_tests = [
        _one_way_anova_eta2(df, "Ship Mode", target),
        _one_way_anova_eta2(df, "order_month", target),
        _one_way_anova_eta2(df, "order_dow", target),
        _one_way_anova_eta2(df, "canonical_product_name", target),
        _one_way_anova_eta2(df, "current_factory", target),
        _one_way_anova_eta2(df, "Region", target),
        _one_way_anova_eta2(df, "Division", target),
        _one_way_anova_eta2(df, "order_year", target),
        _one_way_anova_eta2(df, ["Ship Mode", "current_factory"], target),
        _one_way_anova_eta2(df, ["Ship Mode", "Region"], target),
        _one_way_anova_eta2(df, ["Ship Mode", "State/Province"], target),
    ]

    # Distance & numeric correlations vs lead time
    valid_geo = df.dropna(subset=["haversine_km", target])
    r_raw, p_raw = stats.pearsonr(valid_geo["haversine_km"], valid_geo["raw_lead_time_days"])
    r_rec, p_rec = stats.pearsonr(valid_geo["haversine_km"], valid_geo[target])
    rho_rec, prho_rec = stats.spearmanr(valid_geo["haversine_km"], valid_geo[target])
    r_units, p_units = stats.pearsonr(df["Units"], df[target])
    r_sales, p_sales = stats.pearsonr(df["Sales"], df[target])

    within_mode_corr = {}
    for sm in SHIP_MODE_ORDER:
        sub = valid_geo[valid_geo["Ship Mode"] == sm]
        r_m, p_m = stats.pearsonr(sub["haversine_km"], sub[target])
        within_mode_corr[sm] = {
            "n": int(len(sub)),
            "pearson_r": round(float(r_m), 5),
            "p_value": round(float(p_m), 4),
        }

    # Aggregations
    def _agg(col: str) -> list[dict[str, Any]]:
        g = (
            df.groupby(col, as_index=False)
            .agg(
                rows=("Row ID", "count"),
                units=("Units", "sum"),
                sales=("Sales", "sum"),
                cost=("Cost", "sum"),
                gross_profit=("Gross Profit", "sum"),
                mean_lead_time=(target, "mean"),
                std_lead_time=(target, "std"),
                mean_haversine_km=("haversine_km", "mean"),
            )
            .sort_values("gross_profit", ascending=False)
        )
        g["gross_margin_pct"] = (g["gross_profit"] / g["sales"] * 100.0).round(2)
        g["profit_share_pct"] = (g["gross_profit"] / df["Gross Profit"].sum() * 100.0).round(2)
        for c in ["sales", "cost", "gross_profit", "mean_lead_time", "std_lead_time", "mean_haversine_km"]:
            g[c] = g[c].round(2)
        return g.to_dict(orient="records")

    # Product summary with unit economics
    prod_summary = (
        df.groupby(["Product ID", "canonical_product_name", "Division", "current_factory"], as_index=False)
        .agg(
            rows=("Row ID", "count"),
            units=("Units", "sum"),
            unit_price=("unit_price", "first"),
            unit_cost=("unit_cost", "first"),
            sales=("Sales", "sum"),
            cost=("Cost", "sum"),
            gross_profit=("Gross Profit", "sum"),
            mean_lead_time=(target, "mean"),
            mean_haversine_km=("haversine_km", "mean"),
        )
        .sort_values("gross_profit", ascending=False)
    )
    prod_summary["gross_margin_pct"] = (prod_summary["gross_profit"] / prod_summary["sales"] * 100).round(2)
    prod_summary["profit_share_pct"] = (prod_summary["gross_profit"] / df["Gross Profit"].sum() * 100).round(2)
    prod_summary["cumulative_profit_pct"] = prod_summary["profit_share_pct"].cumsum().round(2)
    prod_summary["low_sample_flag"] = prod_summary["rows"] < 30

    # Monthly seasonality (using restored order_year / order_month)
    monthly = (
        df.groupby("order_month", as_index=False)
        .agg(
            rows=("Row ID", "count"),
            units=("Units", "sum"),
            sales=("Sales", "sum"),
            gross_profit=("Gross Profit", "sum"),
            mean_lead_time=(target, "mean"),
        )
        .sort_values("order_month")
    )
    monthly["sales"] = monthly["sales"].round(2)
    monthly["gross_profit"] = monthly["gross_profit"].round(2)
    monthly["mean_lead_time"] = monthly["mean_lead_time"].round(3)

    yearly = (
        df.groupby("order_year", as_index=False)
        .agg(
            rows=("Row ID", "count"),
            units=("Units", "sum"),
            sales=("Sales", "sum"),
            gross_profit=("Gross Profit", "sum"),
            mean_lead_time=(target, "mean"),
        )
        .sort_values("order_year")
    )
    yearly["sales"] = yearly["sales"].round(2)
    yearly["gross_profit"] = yearly["gross_profit"].round(2)
    yearly["mean_lead_time"] = yearly["mean_lead_time"].round(3)

    # Top inefficient / longest-distance lanes (Factory x Region x State with n >= 20)
    lanes = (
        df.groupby(["current_factory", "Region", "State/Province"], as_index=False)
        .agg(
            rows=("Row ID", "count"),
            units=("Units", "sum"),
            sales=("Sales", "sum"),
            gross_profit=("Gross Profit", "sum"),
            mean_haversine_km=("haversine_km", "mean"),
            mean_road_km=("est_road_km", "mean"),
            mean_lead_time=(target, "mean"),
        )
    )
    lanes["unit_km"] = lanes["units"] * lanes["mean_road_km"]
    slow_lanes = (
        lanes[lanes["rows"] >= 20]
        .sort_values("unit_km", ascending=False)
        .head(15)
        .round(2)
        .to_dict(orient="records")
    )

    # Route performance & Region-Product congestion clustering (client brief requirement)
    route_clustering = evaluate_route_performance_clustering(df)
    rp_congestion = evaluate_region_product_congestion(df)

    # Geospatial demand-zone clustering evaluation
    clustering = evaluate_demand_zone_clustering(df)

    # Overall summary metrics
    summary: dict[str, Any] = {
        "headline_totals": {
            "rows": int(len(df)),
            "unique_base_orders": int(df["base_order_id"].nunique()),
            "unique_customers": int(df["Customer ID"].nunique()),
            "total_units": int(df["Units"].sum()),
            "total_sales": round(float(df["Sales"].sum()), 2),
            "total_cost": round(float(df["Cost"].sum()), 2),
            "total_gross_profit": round(float(df["Gross Profit"].sum()), 2),
            "gross_margin_pct": round(float(df["Gross Profit"].sum() / df["Sales"].sum() * 100), 2),
            "mean_lead_time_days": round(float(df[target].mean()), 4),
            "std_lead_time_days": round(float(df[target].std()), 4),
            "mean_haversine_km": round(float(df["haversine_km"].mean()), 1),
            "mean_est_road_km": round(float(df["est_road_km"].mean()), 1),
            "total_demand_weighted_road_km": round(float((df["Units"] * df["est_road_km"]).sum()), 1),
        },
        "anova_variance_explained": anova_tests,
        "correlations": {
            "haversine_vs_raw_lead_time": {
                "pearson_r": round(float(r_raw), 5),
                "p_value": float(p_raw),
            },
            "haversine_vs_reconstructed_lead_time": {
                "pearson_r": round(float(r_rec), 5),
                "p_value": float(p_rec),
                "spearman_rho": round(float(rho_rec), 5),
                "spearman_p": float(prho_rec),
            },
            "units_vs_reconstructed_lead_time": {
                "pearson_r": round(float(r_units), 5),
                "p_value": float(p_units),
            },
            "sales_vs_reconstructed_lead_time": {
                "pearson_r": round(float(r_sales), 5),
                "p_value": float(p_sales),
            },
            "within_ship_mode_distance_corr": within_mode_corr,
        },
        "by_division": _agg("Division"),
        "by_region": _agg("Region"),
        "by_factory": _agg("current_factory"),
        "by_ship_mode": _agg("Ship Mode"),
        "by_product": prod_summary.round(2).to_dict(orient="records"),
        "by_month": monthly.to_dict(orient="records"),
        "by_year": yearly.to_dict(orient="records"),
        "top_inefficient_lanes": slow_lanes,
        "route_performance_clustering": route_clustering,
        "region_product_congestion": rp_congestion,
        "demand_zone_clustering": clustering,
    }

    if save_outputs:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        EDA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
