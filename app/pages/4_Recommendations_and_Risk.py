"""Page 4: Ranked Recommendations, Audited KPIs, Monte Carlo Risk & Export."""
# ruff: noqa: E402

from __future__ import annotations

import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parents[1]
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st
from ui_helpers import (
    BRAND_COLORS,
    cached_solve_mip,
    inject_custom_css,
    load_all_summaries,
    load_orders_data,
    load_ref_tables,
    render_data_trust_banner,
    render_global_sidebar,
    sanitize_csv_for_excel,
)

from nassau.kpis import compute_kpi_bundle
from nassau.optimization import run_monte_carlo_profit_stability

st.set_page_config(page_title="Recommendations & Risk | Nassau Candy DSS", page_icon="🛡️", layout="wide")
inject_custom_css()

df_all = load_orders_data()
fac_coords, pmap = load_ref_tables()
df, cfg, meta = render_global_sidebar(df_all)
_, _, ml, _ = load_all_summaries()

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
best_q90 = ml["models"][ml["best_model_holdout"]]["q90_abs_error_days"] if ml else 1.8
kpis = compute_kpi_bundle(df_all, res, mc, best_q90)

# 4 Audited KPIs
st.subheader("Audited Project KPIs (Transparent Evidence-Based Definitions)")
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Modeled Distance Reduction",
    f"{kpis['distance_reduction_pct']:.2f}%",
    f"{kpis['avg_km_saved_per_unit']:,.0f} km/unit saved",
)
k2.metric(
    "Profit Impact Stability",
    f"{kpis['profit_impact_stability_pct']:.1f}%",
    f"Break-even pen: ${kpis['break_even_penalty_per_unit']:.3f}/u",
)
k3.metric(
    "Scenario Confidence Score",
    f"{kpis['scenario_confidence_score']:.1f} / 100",
    "Obs + Sample + Precision",
)
k4.metric(
    "Recommendation Coverage",
    f"{kpis['recommendation_coverage_demand_pct']:.1f}% vol",
    f"{kpis['covered_skus']}/{kpis['total_skus']} SKUs ({kpis['high_evidence_sku_pct']:.0f}% n≥30)",
)

with st.expander("View Exact KPI Formulas & Confidence Score Breakdown"):
    cb = kpis["confidence_breakdown"]
    st.markdown(
        f"""
        - **Modeled Distance Reduction (%)** = `(Baseline Unit·km − Optimized Unit·km) / Baseline Unit·km × 100` *(replaces unidentifiable causal lead-time claim)*.
        - **Profit Impact Stability (%)** = `% of 1,000 Monte Carlo runs with ΔNet Profit > $0` across freight-rate (`0.5–1.8×`), detour (`±8%`), and transfer-penalty uncertainty.
        - **Scenario Confidence Score** = Sample Support (`{cb['sample_support_pts_of_40']}/40`) + Observational Support (`{cb['observational_support_pts_of_40']}/40`, **0 if reassigned/extrapolated**) + Model Precision (`{cb['predictive_precision_pts_of_20']}/20`).
        - **Recommendation Coverage** = SKU count (`{kpis['recommendation_coverage_sku_pct']}%`) AND demand-weighted (`{kpis['recommendation_coverage_demand_pct']}%`); high-evidence (`n≥30` orders): `{kpis['high_evidence_sku_pct']}%` SKUs / `{kpis['high_evidence_demand_pct']}%` units.
        """
    )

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
        f"P5 = **${mc['p5_net_impact_usd']:,.0f}** · Median = **${mc['p50_net_impact_usd']:,.0f}** · "
        f"P95 = **${mc['p95_net_impact_usd']:,.0f}** · P(ΔProfit > 0) = **{mc['prob_net_positive_pct']:.1f}%**"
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

# Ranked Reassignment Table with Risk Flags
st.subheader("Ranked Reallocation Opportunities (Filtered & Sorted by Modeled Impact)")
adf = pd.DataFrame(res["assignments"])
sku_counts = df_all.groupby("Product ID").size().to_dict()
re_only = adf[adf["reassigned"]].copy()

if re_only.empty:
    st.info("No lanes were reassigned under the current constraints (try increasing Capacity Cap or lowering Reassignment Penalty).")
else:
    re_only["sku_orders"] = re_only["Product ID"].map(sku_counts)
    re_only["risk_tier"] = re_only.apply(
        lambda r: "High Risk (Sparse SKU)" if r["sku_orders"] < 30 else (
            "Medium Risk (Extrapolated)" if r["freight_saved_usd"] > 0 else "Negative Net Saving"
        ),
        axis=1,
    )
    re_only = re_only.sort_values("freight_saved_usd", ascending=False)
    disp_cols = [
        "product_name", "State/Province", "Region", "current_factory",
        "recommended_factory", "units", "current_road_km", "recommended_road_km",
        "freight_saved_usd", "sku_orders", "risk_tier",
    ]
    st.dataframe(re_only[disp_cols].round(2).head(100), width="stretch", hide_index=True)

    st.download_button(
        label="⬇️ Download Full Optimization Assignments (CSV)",
        data=sanitize_csv_for_excel(adf).to_csv(index=False).encode("utf-8"),
        file_name="nassau_optimized_assignments.csv",
        mime="text/csv",
    )
