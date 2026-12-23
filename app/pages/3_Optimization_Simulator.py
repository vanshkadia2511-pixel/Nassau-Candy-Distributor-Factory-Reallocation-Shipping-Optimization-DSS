"""Page 3: Live Google OR-Tools Factory Optimization Simulator & What-If Analysis."""
# ruff: noqa: E402

from __future__ import annotations

import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parents[1]
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from ui_helpers import (
    BRAND_COLORS,
    FACTORY_PALETTE,
    cached_pareto_frontier,
    cached_solve_mip,
    inject_custom_css,
    load_orders_data,
    load_ref_tables,
    render_data_trust_banner,
    render_global_sidebar,
)

from nassau.optimization import simulate_single_product_reassignment

st.set_page_config(page_title="Optimization Simulator | Nassau Candy DSS", page_icon="⚙️", layout="wide")
inject_custom_css()

df_all = load_orders_data()
fac_coords, pmap = load_ref_tables()
df, cfg, meta = render_global_sidebar(df_all)

st.title("Factory Optimization Simulator & What-If Analysis")
st.caption("Genuine Mathematical Optimization via Google OR-Tools (`GLOP` LP / `SCIP` Binary MIP)")
render_data_trust_banner()

if df.empty:
    st.warning("No order lines match your filters.")
    st.stop()

filter_key = (
    tuple(sorted(meta["selected_products"])),
    tuple(sorted(meta["selected_regions"])),
    tuple(sorted(meta["selected_modes"])),
)

# Solve cached OR-Tools model for current sidebar controls & Assumptions Drawer
with st.spinner("Solving Google OR-Tools optimization problem..."):
    res = cached_solve_mip(*filter_key, cfg)

if res["status"] not in ("OPTIMAL", "FEASIBLE"):
    st.error(
        f"Solver returned **{res['status']}**. {res.get('message', 'Try relaxing Capacity Cap or Compatibility constraints in the Assumptions Drawer.')}"
    )
    st.stop()

base = res["baseline"]
opt = res["optimized"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Solver Status", f"{res['status']}", f"Backend: {res['solver']}")
c2.metric(
    "Avg Road Dist / Unit",
    f"{opt['avg_road_km_per_unit']:,.0f} km",
    f"-{opt['distance_reduction_pct']:.1f}% vs. {base['avg_road_km_per_unit']:,.0f} km",
    delta_color="normal",
)
c3.metric(
    "Modeled Cost Saving",
    f"${opt['modeled_cost_saving_usd']:,.0f}",
    f"Freight base: ${base['total_freight_cost']:,.0f}",
)
c4.metric(
    "Reassigned Units",
    f"{opt['reassigned_units']:,.0f}",
    f"{opt['reassigned_share_pct']:.1f}% of demand",
)
c5.metric(
    "Modeled Net Profit",
    f"${opt['modeled_net_profit']:,.0f}",
    f"Base: ${base['modeled_net_profit']:,.0f}",
)

st.divider()

# Section A: Factory Utilization & Pareto Frontier
col_u, col_p = st.columns([1.0, 1.1])
with col_u:
    st.subheader("Factory Capacity Utilization (Before vs. After)")
    util_rows = []
    for f, u in res["factory_utilization"].items():
        util_rows.append({
            "factory": f,
            "Baseline Units": u["baseline_units"],
            "Optimized Units": u["optimized_units"],
            "Capacity Limit": u["capacity_units"],
            "Utilization %": u["utilization_pct"],
        })
    udf = pd.DataFrame(util_rows)
    fig_u = go.Figure()
    fig_u.add_bar(x=udf["factory"], y=udf["Baseline Units"], name="Baseline", marker_color="#94A3B8")
    fig_u.add_bar(x=udf["factory"], y=udf["Optimized Units"], name="Optimized", marker_color=BRAND_COLORS["primary"])
    fig_u.add_scatter(
        x=udf["factory"], y=udf["Capacity Limit"],
        name="Capacity Cap", mode="markers+lines",
        line=dict(color=BRAND_COLORS["danger"], dash="dash"),
        marker=dict(size=9, symbol="diamond"),
    )
    fig_u.update_layout(
        height=350, barmode="group", margin=dict(l=20, r=20, t=15, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis_title="Units",
    )
    st.plotly_chart(fig_u, width="stretch")

with col_p:
    st.subheader("Speed-vs-Cost Pareto Frontier (Sweep α ∈ [0, 1])")
    pareto = cached_pareto_frontier(*filter_key, cfg)
    if pareto:
        pdf = pd.DataFrame(pareto)
        fig_pf = px.line(
            pdf, x="avg_road_km_per_unit", y="total_landed_cost",
            markers=True, text=pdf["alpha_speed"].map(lambda a: f"α={a:.1f}"),
            hover_data={"distance_reduction_pct": ":.1f%", "modeled_cost_saving_usd": ":$.0f", "reassigned_share_pct": ":.1f%"},
            labels={
                "avg_road_km_per_unit": "Avg Modeled Road Distance / Unit (km)",
                "total_landed_cost": "Total Modeled Landed Cost ($)",
            },
        )
        fig_pf.update_traces(textposition="top center", line=dict(color=BRAND_COLORS["primary"], width=3))
        fig_pf.add_scatter(
            x=[opt["avg_road_km_per_unit"]], y=[opt["total_landed_cost"]],
            mode="markers", name="Current α",
            marker=dict(size=14, color=BRAND_COLORS["success"], symbol="star"),
        )
        fig_pf.update_layout(height=350, margin=dict(l=20, r=20, t=15, b=20))
        st.plotly_chart(fig_pf, width="stretch")
        if cfg.allow_cross_factory_penalty_usd == 0:
            st.caption("Tip: With Reassignment Penalty = `$0.00/u`, freight cost scales strictly with road km — all α converge. Increase **Reassignment Penalty** in the Assumptions Drawer to reveal a sloped Speed-vs-Cost tradeoff.")
    else:
        st.info("Pareto sweep could not find feasible points under current constraints.")

st.divider()

# Section B: Single-Product What-If Analyzer (isolated via @st.fragment for instant reruns)
@st.fragment
def _render_single_product_what_if(
    filtered_df: pd.DataFrame,
    fac_df: pd.DataFrame,
    scenario_cfg,
) -> None:
    st.subheader("What-If Analyzer: Single-Product Reassignment Across All 5 Factories")
    prod_map_dict = dict(zip(filtered_df["canonical_product_name"], filtered_df["Product ID"], strict=True))
    sel_prod_name = st.selectbox("Select a Product to Test Across Every Factory", sorted(prod_map_dict.keys()))
    sel_pid = prod_map_dict[sel_prod_name]

    sim_df = simulate_single_product_reassignment(filtered_df, fac_df, sel_pid, scenario_cfg)
    if not sim_df.empty:
        s1, s2 = st.columns([1.2, 1.0])
        with s1:
            st.dataframe(sim_df, width="stretch", hide_index=True)
        with s2:
            fig_sim = px.bar(
                sim_df, x="factory", y="avg_road_km_per_unit",
                color="is_current",
                color_discrete_map={True: "#94A3B8", False: BRAND_COLORS["primary"]},
                text=sim_df["distance_reduction_pct"].map(lambda v: f"{v:+.1f}%"),
                labels={"avg_road_km_per_unit": "Avg Road km / Unit", "factory": ""},
            )
            fig_sim.update_traces(textposition="outside", showlegend=False)
            fig_sim.update_layout(height=280, margin=dict(l=15, r=15, t=15, b=15))
            st.plotly_chart(fig_sim, width="stretch")


_render_single_product_what_if(df, fac_coords, cfg)

# Section C: Optimized Flow Map Preview
st.subheader("Optimized Network Route Map (Reassigned Lanes Highlighted)")
adf = pd.DataFrame(res["assignments"])
st_geo = df.groupby("State/Province", as_index=False).agg(lat=("dest_lat", "mean"), lon=("dest_lon", "mean"))
adf_geo = adf.merge(st_geo, on="State/Province", how="left").merge(
    fac_coords[["factory", "latitude", "longitude"]].rename(
        columns={"factory": "recommended_factory", "latitude": "rec_lat", "longitude": "rec_lon"}
    ),
    on="recommended_factory",
    how="left",
)
re_lanes = (
    adf_geo.groupby(["recommended_factory", "State/Province", "reassigned"], as_index=False)
    .agg(units=("units", "sum"), lat=("lat", "first"), lon=("lon", "first"), rec_lat=("rec_lat", "first"), rec_lon=("rec_lon", "first"))
    .sort_values("units", ascending=False)
    .head(45)
)

fig_opt_map = go.Figure()
for is_reassigned, color, opacity, name in [
    (False, "#94A3B8", 0.30, "Unchanged lanes"),
    (True, BRAND_COLORS["success"], 0.65, "Reassigned lanes"),
]:
    grp = re_lanes[re_lanes["reassigned"] == is_reassigned]
    if grp.empty:
        continue
    lons: list[float | None] = []
    lats: list[float | None] = []
    texts: list[str] = []
    for _, r in grp.iterrows():
        lons.extend([r["rec_lon"], r["lon"], None])
        lats.extend([r["rec_lat"], r["lat"], None])
        lbl = f"{r['recommended_factory']} → {r['State/Province']} ({'Reassigned' if is_reassigned else 'Unchanged'})<br>Units: {r['units']:,.0f}"
        texts.extend([lbl, lbl, ""])
    fig_opt_map.add_trace(
        go.Scattergeo(
            lon=lons, lat=lats, mode="lines",
            line=dict(width=2.0 if is_reassigned else 1.2, color=color),
            opacity=opacity, hoverinfo="text", text=texts, name=name,
        )
    )
fig_opt_map.add_trace(
    go.Scattergeo(
        lon=fac_coords["longitude"], lat=fac_coords["latitude"],
        mode="markers+text",
        marker=dict(size=14, symbol="star", color=[FACTORY_PALETTE.get(f, "#000") for f in fac_coords["factory"]]),
        text=fac_coords["factory"], textposition="top center", name="Factories",
    )
)
fig_opt_map.update_geos(
    scope="north america", projection_type="natural earth",
    showland=True, landcolor="#F1F5F9", showsubunits=True, subunitcolor="#E2E8F0",
    lonaxis_range=[-130, -52], lataxis_range=[24, 56],
)
fig_opt_map.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig_opt_map, width="stretch")
st.caption("Green arcs = **reassigned** demand lanes · Gray arcs = unchanged lanes (scenario model).")
