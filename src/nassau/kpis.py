"""Transparent, auditable KPI definitions aligned with ASCM SCOR principles."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from nassau.config import MIN_SAMPLE_HIGH_CONFIDENCE


def compute_kpi_bundle(
    df_all: pd.DataFrame,
    opt_result: dict[str, Any],
    mc_result: dict[str, Any],
    model_q90_abs_error: float,
    pred_lt_summary: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute the audited KPIs with explicit evidence tiers and zero fabricated claims."""
    if opt_result.get("status") not in ("OPTIMAL", "FEASIBLE"):
        return {
            "lead_time_reduction_pct": 0.0,
            "pred_lt_current_days": 0.0,
            "pred_lt_optimized_days": 0.0,
            "distance_reduction_pct": 0.0,
            "avg_km_saved_per_unit": 0.0,
            "profit_impact_stability_pct": 0.0,
            "break_even_penalty_per_unit": 0.0,
            "scenario_confidence_score": 0.0,
            "confidence_breakdown": {
                "sample_support_pts_of_40": 0.0,
                "observational_support_pts_of_40": 0.0,
                "predictive_precision_pts_of_20": 0.0,
            },
            "recommendation_coverage_sku_pct": 0.0,
            "recommendation_coverage_demand_pct": 0.0,
            "high_evidence_sku_pct": 0.0,
            "high_evidence_demand_pct": 0.0,
            "covered_skus": 0,
            "total_skus": int(df_all["Product ID"].nunique()) if not df_all.empty else 0,
            "covered_units": 0.0,
            "total_units": round(float(df_all["Units"].sum()), 1) if not df_all.empty else 0.0,
        }

    adf = pd.DataFrame(opt_result["assignments"])
    total_skus = int(df_all["Product ID"].nunique())
    total_units = float(df_all["Units"].sum())

    # 1. Modeled Distance Reduction (%) — HONEST replacement for causal Lead-Time Reduction (%)
    distance_reduction_pct = float(opt_result["optimized"]["distance_reduction_pct"])

    # 2. Profit Impact Stability (%) — % of Monte Carlo cost scenarios remaining net-positive
    profit_stability_pct = float(mc_result.get("prob_net_positive_pct", 0.0))

    # 3. Scenario Confidence Score (0-100) — transparent 3-component formula:
    #    - Sample Support (40 pts): fraction of assigned units in SKUs with >= 30 orders
    #    - Observational Support (40 pts): 1.0 if factory-product observed historically, 0.0 if extrapolated
    #    - Predictive Precision (20 pts): scaled inverse of holdout 90% abs residual width
    sku_order_counts = df_all.groupby("Product ID").size().to_dict()
    adf["sample_support"] = adf["Product ID"].map(
        lambda pid: min(1.0, sku_order_counts.get(pid, 0) / MIN_SAMPLE_HIGH_CONFIDENCE)
    )
    adf["obs_support"] = np.where(adf["reassigned"], 0.0, 1.0)
    w = adf["units"].to_numpy(dtype=float)
    w_sum = float(w.sum())

    sample_component = float(np.average(adf["sample_support"], weights=w)) * 40.0 if w_sum > 0 else 0.0
    obs_component = float(np.average(adf["obs_support"], weights=w)) * 40.0 if w_sum > 0 else 0.0
    # 0.0 days error = 20 pts, >= 4.0 days error = 0 pts
    precision_component = max(0.0, 1.0 - model_q90_abs_error / 4.0) * 20.0
    confidence_score = round(sample_component + obs_component + precision_component, 1)

    # 4. Recommendation Coverage (BOTH SKU-level AND Demand-weighted!)
    covered_skus = int(adf["Product ID"].nunique())
    covered_units = float(adf["units"].sum())
    # Eligible = SKUs with >= 30 orders (high statistical support)
    eligible_skus = sum(1 for pid in adf["Product ID"].unique() if sku_order_counts.get(pid, 0) >= MIN_SAMPLE_HIGH_CONFIDENCE)
    eligible_units = float(
        adf.loc[
            adf["Product ID"].map(lambda p: sku_order_counts.get(p, 0) >= MIN_SAMPLE_HIGH_CONFIDENCE),
            "units",
        ].sum()
    )

    lt_info = pred_lt_summary or {}
    return {
        "lead_time_reduction_pct": round(float(lt_info.get("pred_lt_reduction_pct", 0.0)), 2),
        "pred_lt_current_days": round(float(lt_info.get("pred_lt_current_days", 0.0)), 3),
        "pred_lt_optimized_days": round(float(lt_info.get("pred_lt_optimized_days", 0.0)), 3),
        "distance_reduction_pct": round(distance_reduction_pct, 2),
        "avg_km_saved_per_unit": round(
            opt_result["baseline"]["avg_road_km_per_unit"]
            - opt_result["optimized"]["avg_road_km_per_unit"],
            1,
        ),
        "profit_impact_stability_pct": round(profit_stability_pct, 1),
        "break_even_penalty_per_unit": mc_result.get("break_even_penalty_per_reassigned_unit", 0.0),
        "scenario_confidence_score": confidence_score,
        "confidence_breakdown": {
            "sample_support_pts_of_40": round(sample_component, 1),
            "observational_support_pts_of_40": round(obs_component, 1),
            "predictive_precision_pts_of_20": round(precision_component, 1),
        },
        "recommendation_coverage_sku_pct": round(covered_skus / total_skus * 100, 1) if total_skus else 0.0,
        "recommendation_coverage_demand_pct": round(covered_units / total_units * 100, 1) if total_units else 0.0,
        "high_evidence_sku_pct": round(eligible_skus / total_skus * 100, 1) if total_skus else 0.0,
        "high_evidence_demand_pct": round(eligible_units / total_units * 100, 1) if total_units else 0.0,
        "covered_skus": covered_skus,
        "total_skus": total_skus,
        "covered_units": round(covered_units, 1),
        "total_units": round(total_units, 1),
    }
