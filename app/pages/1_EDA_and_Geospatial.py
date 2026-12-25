"""Page 1: EDA, Statistical Diagnostics, Geospatial Flow Map & Demand-Zone Clustering."""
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
    inject_custom_css,
    load_all_summaries,
    load_orders_data,
    load_ref_tables,
    render_data_trust_banner,
    render_global_sidebar,
)

from nassau.config import SHIP_MODE_ORDER

st.set_page_config(page_title="EDA & Geospatial | Nassau Candy DSS", page_icon="🗺️", layout="wide")
inject_custom_css()

df_all = load_orders_data()
fac_coords, _ = load_ref_tables()
df, cfg, _ = render_global_sidebar(df_all)
_, eda, _, _ = load_all_summaries()

st.title("EDA, Statistical Tests & Geospatial Network Diagnostics")
render_data_trust_banner()

if df.empty:
    st.warning("No order lines match your filters.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Variance & Ship Modes",
    "🗺️ Geospatial Route Map",
    "🧩 Demand-Zone Clustering",
    "🚦 Route & Congestion Clustering",
    "🐢 Long-Haul Lanes & Trends",
])

with tab1:
    c1, c2 = st.columns([1.1, 1.0])
    with c1:
        st.subheader("Why Ship Mode Dominates Lead Time (One-Way ANOVA η²)")
        if eda:
            anova_df = pd.DataFrame(eda["anova_variance_explained"])
            fig_a = px.bar(
                anova_df.sort_values("eta_squared_pct"),
                x="eta_squared_pct", y="feature", orientation="h",
                color="eta_squared_pct",
                color_continuous_scale=["#E0E7FF", BRAND_COLORS["primary"]],
                text=anova_df.sort_values("eta_squared_pct")["eta_squared_pct"].map(lambda v: f"{v:.2f}%"),
            )
            fig_a.update_traces(textposition="outside", cliponaxis=False)
            max_eta = float(anova_df["eta_squared_pct"].max()) if not anova_df.empty else 100.0
            fig_a.update_layout(
                height=390, showlegend=False, coloraxis_showscale=False,
                xaxis_title="Variance Explained (η² %)", yaxis_title="",
                xaxis_range=[0, max_eta * 1.28],
                margin=dict(l=10, r=20, t=15, b=20),
            )
            st.plotly_chart(fig_a, width="stretch")
            st.caption(
                "**Key Statistical Finding (Full Dataset — independent of sidebar filters):** `Ship Mode` alone explains **67.37%** of reconstructed lead-time variance. "
                "Adding `current_factory` adds only **+0.06 pp**; `Region` adds **+0.10 pp**."
            )
    with c2:
        st.subheader("Reconstructed Lead Time by Ship Mode")
        fig_b = px.box(
            df, x="Ship Mode", y="lead_time_days",
            category_orders={"Ship Mode": SHIP_MODE_ORDER},
            color="Ship Mode",
            color_discrete_sequence=[BRAND_COLORS["success"], BRAND_COLORS["secondary"], BRAND_COLORS["warning"], BRAND_COLORS["primary"]],
        )
        fig_b.update_layout(
            height=390, showlegend=False,
            yaxis_title="Lead Time (days, K=2,000 reconstructed)",
            margin=dict(l=20, r=20, t=15, b=20),
        )
        st.plotly_chart(fig_b, width="stretch")

    st.subheader("Haversine Distance vs. Reconstructed Lead Time (Correlation Check)")
    sample_df = df.sample(min(2000, len(df)), random_state=42)
    fig_s = px.scatter(
        sample_df, x="haversine_km", y="lead_time_days",
        color="Ship Mode", opacity=0.45,
        category_orders={"Ship Mode": SHIP_MODE_ORDER},
        trendline=None,
        labels={"haversine_km": "Great-Circle Distance (km)", "lead_time_days": "Reconstructed Lead Time (days)"},
    )
    fig_s.update_layout(height=320, margin=dict(l=20, r=20, t=15, b=20))
    st.plotly_chart(fig_s, width="stretch")
    if eda:
        cinfo = eda["correlations"]["haversine_vs_reconstructed_lead_time"]
        st.info(
            f"Overall Pearson **r = {cinfo['pearson_r']:.5f}** (Spearman ρ = {cinfo['spearman_rho']:.5f}, "
            f"full dataset — scatter sample shown: {len(sample_df):,} rows). Distance does **not** drive historical `Ship Date − Order Date`."
        )

with tab2:
    st.subheader("Current Factory-to-State Distribution Flows (US & Canada)")
    lanes = (
        df.groupby(["current_factory", "State/Province"], as_index=False)
        .agg(
            dest_lat=("dest_lat", "mean"),
            dest_lon=("dest_lon", "mean"),
            fac_lat=("factory_lat", "first"),
            fac_lon=("factory_lon", "first"),
            units=("Units", "sum"),
            sales=("Sales", "sum"),
            mean_km=("haversine_km", "mean"),
        )
        .sort_values("units", ascending=False)
    )
    top_n = st.slider("Max Route Arcs Displayed (by volume)", 10, 100, 35, 5)
    fig_map = go.Figure()
    for fac_name, grp in lanes.head(top_n).groupby("current_factory"):
        lons: list[float | None] = []
        lats: list[float | None] = []
        texts: list[str] = []
        for _, r in grp.iterrows():
            lons.extend([r["fac_lon"], r["dest_lon"], None])
            lats.extend([r["fac_lat"], r["dest_lat"], None])
            lbl = f"{r['current_factory']} → {r['State/Province']}<br>Units: {int(r['units']):,}<br>Dist: {r['mean_km']:,.0f} km"
            texts.extend([lbl, lbl, ""])
        fig_map.add_trace(
            go.Scattergeo(
                lon=lons, lat=lats, mode="lines",
                line=dict(width=1.8, color=FACTORY_PALETTE.get(fac_name, "#6B7280")),
                opacity=0.50, hoverinfo="text", text=texts, name=f"{fac_name} lanes",
            )
        )
    # Destination bubbles
    st_agg = df.groupby("State/Province", as_index=False).agg(
        lat=("dest_lat", "mean"), lon=("dest_lon", "mean"), units=("Units", "sum"), profit=("Gross Profit", "sum")
    )
    fig_map.add_trace(
        go.Scattergeo(
            lon=st_agg["lon"], lat=st_agg["lat"],
            mode="markers",
            marker=dict(
                size=st_agg["units"].clip(lower=10).pow(0.45) * 1.4,
                color="#334155", opacity=0.65,
            ),
            text=st_agg.apply(lambda r: f"{r['State/Province']}<br>Units: {int(r['units']):,}<br>Profit: ${r['profit']:,.0f}", axis=1),
            hoverinfo="text",
            name="Customer States/Provinces",
        )
    )
    # Factory pins
    fig_map.add_trace(
        go.Scattergeo(
            lon=fac_coords["longitude"], lat=fac_coords["latitude"],
            mode="markers+text",
            marker=dict(
                size=15, symbol="star",
                color=[FACTORY_PALETTE.get(f, "#000") for f in fac_coords["factory"]],
                line=dict(width=1.5, color="#FFFFFF"),
            ),
            text=fac_coords["factory"],
            textposition="top center",
            name="Factories (5)",
        )
    )
    fig_map.update_geos(
        scope="north america", projection_type="natural earth",
        showland=True, landcolor="#F1F5F9", showcountries=True, countrycolor="#CBD5E1",
        showsubunits=True, subunitcolor="#E2E8F0",
        lonaxis_range=[-130, -52], lataxis_range=[24, 56],
    )
    fig_map.update_layout(height=540, margin=dict(l=0, r=0, t=10, b=10))
    st.plotly_chart(fig_map, width="stretch")

with tab3:
    st.subheader("Geospatial Demand-Zone Clustering Audit (K-Means)")
    st.markdown(
        "> **Methodology Decision:** *Product clustering* is intentionally omitted because 15 SKUs "
        "(5 having ≤10 rows) lack sample depth or transit differentiation. Instead, we audit "
        "**demand-weighted geospatial clustering** of states/provinces to test regional hub structure "
        "(computed on the full dataset; independent of sidebar filters)."
    )
    if eda and "demand_zone_clustering" in eda:
        cl = eda["demand_zone_clustering"]
        ev_df = pd.DataFrame(cl["evaluations"])
        c1, c2 = st.columns(2)
        with c1:
            fig_cl = px.line(
                ev_df, x="k", y="silhouette_score", markers=True,
                title=f"Silhouette Score by k (best k = {cl['best_k']}, score = {cl['best_silhouette']})",
            )
            fig_cl.update_layout(height=300)
            st.plotly_chart(fig_cl, width="stretch")
        with c2:
            fig_db = px.line(
                ev_df, x="k", y="davies_bouldin_index", markers=True,
                title="Davies-Bouldin Index by k (lower is better)",
            )
            fig_db.update_traces(line_color=BRAND_COLORS["warning"])
            fig_db.update_layout(height=300)
            st.plotly_chart(fig_db, width="stretch")

        sa = pd.DataFrame(cl["state_assignments"])
        sa["cluster"] = sa["cluster"].astype(str)
        fig_cm = px.scatter_geo(
            sa, lat="dest_lat", lon="dest_lon", size="units", color="cluster",
            hover_name="State/Province", hover_data={"units": True, "profit": ":$.0f", "Region": True},
            scope="north america", title=f"Optimal Demand-Weighted Zones (k = {cl['best_k']})",
        )
        fig_cm.update_geos(lonaxis_range=[-130, -52], lataxis_range=[24, 56], showsubunits=True)
        fig_cm.update_layout(height=420, margin=dict(l=0, r=0, t=35, b=0))
        st.plotly_chart(fig_cm, width="stretch")
        st.dataframe(pd.DataFrame(cl["cluster_summary"]).round(2), width="stretch", hide_index=True)

with tab4:
    st.subheader("Route Performance Clustering & Congested Region–Product Combinations")
    st.caption(
        "K-Means clustering of `Factory → State/Province` routes (`n ≥ 10` orders) plus composite congestion profiling "
        "for `Region × Product` pairs (`n ≥ 10` orders). Computed on the full dataset (`10,194` rows; independent of sidebar filters)."
    )
    if eda and "route_performance_clustering" in eda:
        rc = eda["route_performance_clustering"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Routes Clustered (n≥10)", f"{rc['routes_clustered']}", f"{rc['routes_excluded_sparse']} sparse excluded")
        m2.metric("Optimal k (K-Means)", f"{rc['best_k']}", f"Silhouette = {rc['best_silhouette']:.4f}")
        slow_cnt = len(rc.get("consistently_slow_routes", []))
        m3.metric("Slowest-Cluster Routes Shown", f"{slow_cnt}", "Top 15 sorted by latency")
        rpc = eda.get("region_product_congestion", {})
        m4.metric("Region×Product Combos", f"{rpc.get('combos_analyzed', 0)}", f"{rpc.get('combos_excluded_sparse', 0)} sparse excluded")

        if rc["best_silhouette"] < 0.35:
            st.info(
                f"**Honest Separation Note:** Best Silhouette score is **{rc['best_silhouette']:.4f}** (weak geographic cluster separation). "
                "This reinforces the ANOVA proof that reconstructed lead time varies mostly by `Ship Mode`, not physical route distance."
            )

        if rc.get("cluster_summary"):
            st.markdown("#### Route Cluster Summary")
            st.dataframe(pd.DataFrame(rc["cluster_summary"]), width="stretch", hide_index=True)

            ra_df = pd.DataFrame(rc["route_assignments"])
            fig_rc = px.scatter(
                ra_df, x="mean_road_km", y="mean_lead_time",
                size="orders", color="cluster_label",
                hover_name="State/Province",
                hover_data={"current_factory": True, "Region": True, "p90_lead_time": ":.2f", "slow_order_pct": ":.1f%", "orders": True},
                labels={"mean_road_km": "Mean Est. Road Distance (km)", "mean_lead_time": "Mean Lead Time (days)", "cluster_label": "Cluster"},
                title="Route Performance Clusters (Factory → State/Province)",
            )
            fig_rc.update_layout(height=360, margin=dict(l=20, r=20, t=35, b=20))
            st.plotly_chart(fig_rc, width="stretch")

        if rc.get("consistently_slow_routes"):
            st.markdown("#### Consistently Slow Routes (Slowest Cluster, Top 15)")
            sr_cols = ["current_factory", "Region", "State/Province", "orders", "units", "mean_lead_time", "p90_lead_time", "slow_order_pct", "mean_road_km"]
            st.dataframe(pd.DataFrame(rc["consistently_slow_routes"])[sr_cols], width="stretch", hide_index=True)
    else:
        st.info("Run `python scripts/run_pipeline.py` to generate route performance clustering artifacts.")

    st.divider()
    if eda and "region_product_congestion" in eda:
        rpc = eda["region_product_congestion"]
        if rpc.get("top_congested"):
            st.markdown("#### Congested Region × Product Combinations (Top 15)")
            cg_df = pd.DataFrame(rpc["top_congested"]).copy()
            cg_df["label"] = cg_df["Region"] + " · " + cg_df["canonical_product_name"]
            fig_cg = px.bar(
                cg_df.sort_values("congestion_score"),
                x="congestion_score", y="label", orientation="h",
                color="congestion_tier",
                color_discrete_map={"High Congestion": BRAND_COLORS["danger"], "Moderate": BRAND_COLORS["warning"], "Low": BRAND_COLORS["success"]},
                hover_data={"orders": True, "mean_lead_time": ":.2f", "p90_lead_time": ":.2f", "slow_order_pct": ":.1f%", "current_factory": True},
                labels={"congestion_score": "Composite Congestion Score (0–100)", "label": ""},
            )
            fig_cg.update_layout(height=420, margin=dict(l=10, r=20, t=20, b=20))
            st.plotly_chart(fig_cg, width="stretch")
            cg_cols = ["Region", "canonical_product_name", "current_factory", "orders", "mean_lead_time", "p90_lead_time", "slow_order_pct", "mean_road_km", "congestion_score", "congestion_tier", "low_sample_flag"]
            st.dataframe(cg_df[cg_cols], width="stretch", hide_index=True)
            st.caption(
                "Congestion Score weights mean lead time (30%), P90 lead time (20%), % orders ≥ 6 days (25%), and log order volume (25%). "
                "Top scores reflect high-volume Standard Class corridors rather than proven route bottlenecks."
            )

with tab5:
    st.subheader("Top 15 Longest Demand-Weighted Lanes (Unit × Est. Road km, n ≥ 20)")
    lane_tbl = (
        df.groupby(["current_factory", "Region", "State/Province"], as_index=False)
        .agg(
            rows=("Row ID", "count"),
            units=("Units", "sum"),
            sales=("Sales", "sum"),
            gross_profit=("Gross Profit", "sum"),
            mean_haversine_km=("haversine_km", "mean"),
            mean_lead_time=("lead_time_days", "mean"),
        )
    )
    lane_tbl["mean_road_km"] = lane_tbl["mean_haversine_km"] * cfg.detour_factor
    lane_tbl["unit_road_km"] = lane_tbl["units"] * lane_tbl["mean_road_km"]
    top_lanes = lane_tbl[lane_tbl["rows"] >= 20].sort_values("unit_road_km", ascending=False).head(15)
    if top_lanes.empty:
        top_lanes = lane_tbl.sort_values("unit_road_km", ascending=False).head(15)
    st.dataframe(top_lanes.round(2), width="stretch", hide_index=True)

    st.subheader("Yearly Growth Trend (Restored Order ID Years 2021–2024)")
    yr = (
        df.groupby("order_year", as_index=False)
        .agg(rows=("Row ID", "count"), units=("Units", "sum"), sales=("Sales", "sum"), profit=("Gross Profit", "sum"), mean_lt=("lead_time_days", "mean"))
    )
    fig_y = px.bar(yr, x="order_year", y=["sales", "profit"], barmode="group",
                   color_discrete_sequence=[BRAND_COLORS["primary"], BRAND_COLORS["success"]])
    fig_y.update_layout(height=300, xaxis_title="Restored Order Year", yaxis_title="USD ($)")
    st.plotly_chart(fig_y, width="stretch")
