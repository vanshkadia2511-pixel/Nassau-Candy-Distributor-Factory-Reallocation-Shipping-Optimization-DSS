"""Page 4: Ranked Recommendations, Audited KPIs, Monte Carlo Risk & Export."""
# ruff: noqa: E402

from __future__ import annotations

import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parents[1]
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from ui_helpers import (
    BRAND_COLORS,
    cached_solve_mip,
    fmt_usd,
    inject_custom_css,
    load_all_summaries,
    load_ml_pipeline,
    load_orders_data,
    load_ref_tables,
    render_data_trust_banner,
    render_global_sidebar,
    sanitize_csv_for_excel,
)

from nassau.kpis import compute_kpi_bundle
from nassau.optimization import (
    build_top_n_recommendations,
    evaluate_optimization_lead_times,
    run_monte_carlo_profit_stability,
)

st.set_page_config(page_title="Recommendations & Risk | Nassau Candy DSS", page_icon="🛡️", layout="wide")
inject_custom_css()

df_all = load_orders_data()
fac_coords, pmap = load_ref_tables()
df, cfg, meta = render_global_sidebar(df_all)
_, eda, ml, _ = load_all_summaries()
r_dist_lt = (
    eda.get("correlations", {}).get("haversine_vs_reconstructed_lead_time", {}).get("pearson_r", 0.00316)
    if eda
    else 0.00316
)

st.title("Recommendations, Risk Assessment & Audited KPIs")
render_data_trust_banner()

if df.empty:
    st.warning("No order lines match your filters.")
    st.stop()

filter_key = (
    tuple(sorted(meta["selected_products"])),
    tuple(sorted(meta["selected_regions"])),
    tuple(sorted(meta["selected_modes"])),
)
res = cached_solve_mip(*filter_key, cfg)
if res["status"] not in ("OPTIMAL", "FEASIBLE"):
    st.error(f"Solver status: {res['status']}. Relax constraints in the Assumptions Drawer.")
    st.stop()

mc = run_monte_carlo_profit_stability(
    res["baseline"]["total_unit_road_km"],
    res["optimized"]["total_unit_road_km"],
    res["optimized"]["reassigned_units"],
    cfg,
    n_sims=1000,
)
best_ml_name = ml.get("best_ml_model_holdout", "Linear Regression") if ml else "Linear Regression"
ml_pipe = load_ml_pipeline(best_ml_name)
pred_lt_summary = evaluate_optimization_lead_times(df, res, fac_coords, ml_pipe) if ml_pipe is not None else None
best_q90 = ml["models"][ml["best_model_holdout"]]["q90_abs_error_days"] if ml else 1.8
kpis = compute_kpi_bundle(df_all, res, mc, best_q90, pred_lt_summary=pred_lt_summary)

is_filtered = len(df) < len(df_all)

# 4 Client KPIs (+ Distance Reduction Proxy)
st.subheader("Audited Project KPIs (Client Brief & Evidence-Based Definitions)")
if is_filtered:
    st.info(
        f"**Filtered View Active (`{len(df):,}` / `{len(df_all):,}` order lines · "
        f"`{int(df['Units'].sum()):,}` / `{int(df_all['Units'].sum()):,}` units):** "
        "Lead-time, distance, Monte Carlo, and Top-N lane metrics reflect the **filtered selection**; "
        "**Recommendation Coverage (%)** uses the **full catalog** denominator "
        f"(`{kpis['total_skus']}` SKUs / `{kpis['total_units']:,.0f}` units), and "
        "historical `sku_orders` / `gross_margin_pct` evidence depth always uses full-history SKU totals."
    )
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Lead Time Reduction (%)",
    f"{kpis['lead_time_reduction_pct']:+.2f}%",
    f"{kpis['pred_lt_current_days']:.3f}→{kpis['pred_lt_optimized_days']:.3f}d ({best_ml_name})" if pred_lt_summary else "ML unavailable",
    help="Computed on the active selection (filtered view if sidebar filters are applied) using unit-weighted ML predictions.",
)
k2.metric(
    "Modeled Distance Reduction",
    f"{kpis['distance_reduction_pct']:.2f}%",
    f"{kpis['avg_km_saved_per_unit']:,.0f} km/unit saved",
)
k3.metric(
    "Profit Impact Stability",
    f"{kpis['profit_impact_stability_pct']:.1f}%",
    f"Break-even pen: ${kpis['break_even_penalty_per_unit']:.3f}/u",
)
k4.metric(
    "Scenario Confidence Score",
    f"{kpis['scenario_confidence_score']:.1f} / 100",
    "Obs + Sample + Precision",
)
k5_label = "Catalog Coverage (Filtered)" if is_filtered else "Recommendation Coverage"
k5_delta = (
    f"{kpis['covered_skus']}/{kpis['total_skus']} total SKUs ({kpis['high_evidence_sku_pct']:.0f}% n≥30)"
    if is_filtered
    else f"{kpis['covered_skus']}/{kpis['total_skus']} SKUs ({kpis['high_evidence_sku_pct']:.0f}% n≥30)"
)
k5.metric(
    k5_label,
    f"{kpis['recommendation_coverage_demand_pct']:.1f}% vol",
    k5_delta,
    help=f"Denominator is full dataset ({kpis['total_skus']} SKUs, {kpis['total_units']:,.0f} units). High-evidence SKUs have ≥30 historical orders across the full dataset.",
)

with st.expander("View Exact KPI Formulas & Confidence Score Breakdown"):
    cb = kpis["confidence_breakdown"]
    st.markdown(
        f"""
        - **Lead Time Reduction (%)** = `(ML Pred Current LT − ML Pred Optimized LT) / ML Pred Current LT × 100` using `{best_ml_name}` on the active selection. Near-zero on full data because historical dates show `r = {r_dist_lt:.5f}` with distance.
        - **Modeled Distance Reduction (%)** = `(Baseline Unit·km − Optimized Unit·km) / Baseline Unit·km × 100` *(operational proxy for unidentifiable causal lead-time gain)*.
        - **Profit Impact Stability (%)** = `% of 1,000 Monte Carlo runs with ΔNet Profit > $0` across freight-rate (`0.5–1.8×`), detour (`±8%`), and transfer-penalty uncertainty.
        - **Scenario Confidence Score** = Sample Support (`{cb['sample_support_pts_of_40']}/40`, full-history SKU counts) + Observational Support (`{cb['observational_support_pts_of_40']}/40`, **0 if reassigned/extrapolated**) + Model Precision (`{cb['predictive_precision_pts_of_20']}/20`).
        - **Recommendation Coverage** = SKU count (`{kpis['recommendation_coverage_sku_pct']}%`, `{kpis['covered_skus']}/{kpis['total_skus']}`) AND demand-weighted (`{kpis['recommendation_coverage_demand_pct']}%`, `{kpis['covered_units']:,.0f}/{kpis['total_units']:,.0f}` units) against the **full catalog**; high-evidence (`n≥30` full-history orders): `{kpis['high_evidence_sku_pct']}%` SKUs / `{kpis['high_evidence_demand_pct']}%` full-catalog units.
        """
    )

# Dynamic Risk & Impact Panel (Client Requirement)
st.subheader("Risk & Impact Panel — Dynamic Alerts")
adf = pd.DataFrame(res["assignments"])
sku_stats = (
    df_all.groupby("Product ID", as_index=False)
    .agg(sku_orders=("Row ID", "count"), sku_sales=("Sales", "sum"), sku_gp=("Gross Profit", "sum"))
)
sku_stats["gross_margin_pct"] = np.where(
    sku_stats["sku_sales"] > 0, sku_stats["sku_gp"] / sku_stats["sku_sales"] * 100.0, 0.0
)
re_check = adf[adf["reassigned"]].merge(sku_stats[["Product ID", "sku_orders", "gross_margin_pct"]], on="Product ID", how="left")

profit_alerts: list[str] = []
risk_warnings: list[str] = []

neg_saving_rows = re_check[re_check["freight_saved_usd"] <= 0] if not re_check.empty else pd.DataFrame()
low_margin_rows = re_check[re_check["gross_margin_pct"] < 20.0] if not re_check.empty else pd.DataFrame()
sparse_rows = re_check[re_check["sku_orders"] < 30] if not re_check.empty else pd.DataFrame()

if not neg_saving_rows.empty:
    profit_alerts.append(
        f"**{len(neg_saving_rows)} reassigned lane(s)** show **non-positive modeled freight savings** "
        f"(total Δ = `{fmt_usd(neg_saving_rows['freight_saved_usd'].sum(), 2)}`) under the current transfer penalty (`${cfg.allow_cross_factory_penalty_usd:.2f}/u`)."
    )
if mc["p5_net_impact_usd"] < 0 or mc["prob_net_positive_pct"] < 90.0:
    profit_alerts.append(
        f"**Downside risk detected:** P5 net impact is **`{fmt_usd(mc['p5_net_impact_usd'], 2)}`** "
        f"({mc['prob_net_positive_pct']:.1f}% net-positive across 1,000 Monte Carlo scenarios)."
    )
if cfg.allow_cross_factory_penalty_usd >= kpis["break_even_penalty_per_unit"] and res["optimized"]["reassigned_units"] > 0:
    profit_alerts.append(
        f"**Penalty exceeds break-even:** Transfer penalty (`${cfg.allow_cross_factory_penalty_usd:.2f}/u`) ≥ "
        f"break-even (`${kpis['break_even_penalty_per_unit']:.4f}/u`)."
    )
if not low_margin_rows.empty:
    low_skus = ", ".join(sorted(low_margin_rows["product_name"].unique().tolist()))
    profit_alerts.append(
        f"**Low-margin SKU(s) reassigned (<20% margin):** {low_skus} ({len(low_margin_rows)} lane(s)) — protect unit economics before moving tooling."
    )

if not sparse_rows.empty:
    sparse_skus = ", ".join(sorted(sparse_rows["product_name"].unique().tolist()))
    risk_warnings.append(
        f"**Sparse SKU Warning (`n < 30` orders):** {len(sparse_rows)} reassigned lane(s) belong to low-sample SKUs ({sparse_skus})."
    )
if res["optimized"]["reassigned_share_pct"] > 0:
    risk_warnings.append(
        f"**Extrapolation Exposure (Positivity Gap):** `{res['optimized']['reassigned_share_pct']:.1f}%` of volume "
        f"({res['optimized']['reassigned_units']:,.0f} units) is assigned to factory–product pairs with **0 historical observations** (60/75 cells unobserved)."
    )
if pred_lt_summary is not None and abs(pred_lt_summary["pred_lt_reduction_pct"]) < 1.0:
    risk_warnings.append(
        f"**Weak Causal Lead-Time Signal:** `{best_ml_name}` predicts only **{pred_lt_summary['pred_lt_reduction_pct']:+.2f}%** "
        "lead-time change across recommended factories — validate physical transit SLAs via carrier pilot before committing CapEx."
    )

pa_col, rw_col = st.columns(2)
with pa_col:
    st.markdown("#### Profit Impact Alerts")
    if profit_alerts:
        for msg in profit_alerts:
            st.error(msg)
    else:
        st.success(
            f"No negative-saving or downside alerts under current assumptions "
            f"(P5 = `{fmt_usd(mc['p5_net_impact_usd'], 0)}`, Break-even = `${kpis['break_even_penalty_per_unit']:.3f}/u`)."
        )
with rw_col:
    st.markdown("#### High-Risk Reassignment Warnings")
    if risk_warnings:
        for msg in risk_warnings:
            st.warning(msg)
    else:
        st.success("No high-risk reassignment warnings triggered under current filter/constraints.")

# Monte Carlo Distribution & Evidence Tier Chart
r1, r2 = st.columns([1.2, 1.0])
with r1:
    st.subheader("Monte Carlo Net Financial Impact (1,000 Cost Scenarios)")
    fig_mc = px.histogram(mc["samples"], nbins=40, color_discrete_sequence=[BRAND_COLORS["primary"]])
    fig_mc.add_vline(x=0, line_dash="dash", line_color=BRAND_COLORS["danger"], annotation_text="Break-even ($0)")
    fig_mc.update_layout(
        height=320, showlegend=False,
        xaxis_title="Modeled Net Annualized Impact ($ USD)", yaxis_title="Simulation Count",
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_mc, width="stretch")
    st.caption(
        f"P5 = **{fmt_usd(mc['p5_net_impact_usd'], 0)}** · Median = **{fmt_usd(mc['p50_net_impact_usd'], 0)}** · "
        f"P95 = **{fmt_usd(mc['p95_net_impact_usd'], 0)}** · P(ΔProfit > 0) = **{mc['prob_net_positive_pct']:.1f}%**"
    )

with r2:
    st.subheader("Two-Track Decision Matrix")
    st.success(
        "**Track 1 — Immediately Actionable (Observed Data)**\n"
        "- **Review `Kazookles` margin (7.7%)**: `$3.25` price vs. `$3.00` cost drives weak returns.\n"
        "- **Audit Ship Mode SLAs**: `Ship Mode` explains **67.4%** of lead-time variance; standardizing pick-pack cutoffs offers reliable speed gains.\n"
        "- **Plan Q4 seasonal surge**: Sep/Nov/Dec demand is **4–5× February**.\n"
        "- **Fix ERP product master**: Resolve `'Wonka Bar -Scrumdiddlyumptious'` typo & `OTH-FIZ-56000` prefix."
    )
    st.warning(
        "**Track 2 — Exploratory Hypotheses (Needs Real Data)**\n"
        "- Cross-factory reallocation candidates below rely on **0 historical cross-factory obs**.\n"
        "- Validate actual carrier tariffs, tooling transfer cost, line compatibility & capacity before piloting."
    )

# Top-N Ranked Reassignment Recommendations (Composite Score: Lead-Time/Distance + Risk + Profit)
st.subheader("Top-N Ranked Factory Reassignment Recommendations")
st.caption(
    "Composite ranking weights **Distance/Speed Gain** (scales with α), **Modeled Freight Saving / Profit Impact** (scales with 1−α), "
    "and **Risk Safety** (20% fixed: sample depth, SKU gross margin, and positive saving)."
    + (
        " *Lane units, distance, and ML lead-time columns reflect the active filter; "
        "`sku_orders` and `gross_margin_pct` reflect full-history SKU totals.*"
        if is_filtered
        else ""
    )
)

re_count = int(adf["reassigned"].sum()) if not adf.empty else 0
if re_count == 0:
    st.info("No lanes were reassigned under the current constraints (try increasing Capacity Cap or lowering Reassignment Penalty).")
else:
    top_n_options = sorted({n for n in (5, 10, 15, 25, 50) if n < re_count} | {re_count})
    default_top_idx = top_n_options.index(10) if 10 in top_n_options else len(top_n_options) - 1
    top_n_choice = st.selectbox(
        "Show Top-N Recommendations",
        options=top_n_options,
        index=default_top_idx,
        format_func=lambda v: f"All ({v})" if v == re_count else f"Top {v}",
    )
    ranked = build_top_n_recommendations(
        df_all, res, fac_coords, cfg, model_pipeline=ml_pipe, top_n=int(top_n_choice), df_lanes=df
    )
    disp_cols = [
        "rank", "composite_score", "product_name", "State/Province", "Region",
        "current_factory", "recommended_factory", "units", "dist_reduction_pct",
        "freight_saved_usd", "gross_margin_pct", "sku_orders", "risk_tier",
    ]
    if "pred_lt_reduction_pct" in ranked.columns:
        insert_idx = disp_cols.index("freight_saved_usd")
        disp_cols[insert_idx:insert_idx] = ["pred_lt_current_d", "pred_lt_recommended_d", "pred_lt_reduction_pct"]
    st.dataframe(ranked[disp_cols].round(2), width="stretch", hide_index=True)

    dl_label = (
        "⬇️ Download Filtered Optimization Assignments (CSV)"
        if is_filtered
        else "⬇️ Download Full Optimization Assignments (CSV)"
    )
    st.download_button(
        label=dl_label,
        data=sanitize_csv_for_excel(adf).to_csv(index=False).encode("utf-8"),
        file_name="nassau_optimized_assignments.csv",
        mime="text/csv",
    )
