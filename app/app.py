"""Main Streamlit Entry Point — Executive Overview & Data Quality Summary."""

from __future__ import annotations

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
    render_data_trust_banner,
    render_global_sidebar,
)

st.set_page_config(
    page_title="Nassau Candy | Factory & Shipping DSS",
    page_icon="🍬",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()

df_all = load_orders_data()
df, cfg, _ = render_global_sidebar(df_all)
qr, eda, ml, opt_sum = load_all_summaries()

st.title("Nassau Candy Distributor — Executive Overview")
st.caption(
    "Decision-Support System for Factory Reallocation & Shipping Optimization · "
    "Private-Sector Commercial Operations Analytics"
)
render_data_trust_banner()

if df.empty:
    st.warning("No order lines match the selected filters. Adjust the sidebar filters to continue.")
    st.stop()

# Headline KPI row
total_sales = float(df["Sales"].sum())
total_profit = float(df["Gross Profit"].sum())
margin_pct = total_profit / total_sales * 100 if total_sales else 0.0
mean_lt = float(df["lead_time_days"].mean())
mean_road_km = float(df["est_road_km"].mean())
total_units = int(df["Units"].sum())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Sales", f"${total_sales:,.0f}", f"{len(df):,} lines")
c2.metric("Gross Profit", f"${total_profit:,.0f}", f"{margin_pct:.1f}% margin")
c3.metric("Total Units", f"{total_units:,}", f"{df['base_order_id'].nunique():,} orders")
c4.metric("Reconstructed Lead Time", f"{mean_lt:.2f} d", "K = 2,000d recovery")
c5.metric("Avg Est. Road Dist.", f"{mean_road_km:,.0f} km", f"{cfg.detour_factor:.2f}× Haversine")

# Row 1: Seasonality (restored Order ID years) & Factory Volume/Profit
col_left, col_right = st.columns([1.3, 1.0])

with col_left:
    st.subheader("Monthly Demand & Seasonality (Restored 2021–2024 Timeline)")
    monthly = (
        df.groupby("order_month", as_index=False)
        .agg(sales=("Sales", "sum"), profit=("Gross Profit", "sum"), rows=("Row ID", "count"))
    )
    month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                   7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
    monthly["month_label"] = monthly["order_month"].map(month_names)
    fig_m = go.Figure()
    fig_m.add_bar(
        x=monthly["month_label"], y=monthly["sales"],
        name="Sales ($)", marker_color=BRAND_COLORS["primary"],
    )
    fig_m.add_scatter(
        x=monthly["month_label"], y=monthly["profit"],
        name="Gross Profit ($)", mode="lines+markers",
        line=dict(color=BRAND_COLORS["success"], width=3),
    )
    fig_m.update_layout(
        height=350, margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis_title="USD ($)",
    )
    st.plotly_chart(fig_m, width="stretch")
    st.caption("Peak volume occurs in **Sep, Nov & Dec** (~4–5× February) — critical for seasonal capacity planning.")

with col_right:
    st.subheader("Profit & Volume by Current Factory")
    fac = (
        df.groupby("current_factory", as_index=False)
        .agg(profit=("Gross Profit", "sum"), sales=("Sales", "sum"), units=("Units", "sum"), skus=("Product ID", "nunique"))
        .sort_values("profit", ascending=True)
    )
    fac["margin_pct"] = (fac["profit"] / fac["sales"] * 100).round(1)
    fig_f = px.bar(
        fac, x="profit", y="current_factory", orientation="h",
        color="current_factory", color_discrete_map=FACTORY_PALETTE,
        text=fac.apply(lambda r: f"${r['profit']:,.0f} ({r['margin_pct']:.1f}%)", axis=1),
    )
    fig_f.update_traces(textposition="outside", showlegend=False)
    fig_f.update_layout(
        height=350, margin=dict(l=10, r=60, t=20, b=20),
        xaxis_title="Gross Profit ($)", yaxis_title="",
    )
    st.plotly_chart(fig_f, width="stretch")
    st.caption("Chocolate factories (**Lot's O' Nuts** & **Wicked Choccy's**) drive **95.1%** of gross profit.")

# Row 2: Product Margin Concentration & Forensic Data Quality Summary
p_left, p_right = st.columns([1.25, 1.0])

with p_left:
    st.subheader("SKU Profitability vs. Margin Anomaly")
    prod = (
        df.groupby(["canonical_product_name", "current_factory"], as_index=False)
        .agg(rows=("Row ID", "count"), sales=("Sales", "sum"), profit=("Gross Profit", "sum"), units=("Units", "sum"))
        .sort_values("profit", ascending=False)
    )
    prod["margin_pct"] = (prod["profit"] / prod["sales"] * 100).round(1)
    prod["evidence"] = prod["rows"].apply(lambda n: "High (n≥30)" if n >= 30 else "Low (n<30)")
    fig_p = px.scatter(
        prod, x="sales", y="margin_pct", size="units",
        color="current_factory", color_discrete_map=FACTORY_PALETTE,
        symbol="evidence", hover_name="canonical_product_name",
        hover_data={"rows": True, "profit": ":$.2f", "units": True, "margin_pct": ":.1f%"},
        size_max=45,
    )
    fig_p.update_layout(
        height=340, margin=dict(l=20, r=20, t=20, b=20),
        xaxis_title="Total Sales ($)", yaxis_title="Gross Margin (%)",
        legend=dict(orientation="h", yanchor="top", y=-0.22),
    )
    st.plotly_chart(fig_p, width="stretch")
    st.caption("**Kazookles** stands out at **7.7% gross margin** ($3.25 price / $3.00 cost) — an immediate pricing/cost review target.")

with p_right:
    st.subheader("Forensic Data Quality Audit Snapshot")
    if qr:
        da = qr["date_audit"]
        ci = qr["causal_identifiability"]
        fi = qr["financial_integrity"]
        audit_rows = [
            {"Check": "Null Values (raw)", "Result": f"{qr['total_nulls_raw']}", "Status": "PASS"},
            {"Check": "Exact GP = Sales − Cost", "Result": f"max Δ = {fi['max_abs_gp_discrepancy']:.6f}", "Status": "PASS"},
            {"Check": "Product-ID Mapping", "Result": f"{qr['unmapped_product_rows']} unmapped (fixed Scrum... typo)", "Status": "FIXED"},
            {"Check": "US Postal Leading Zeros", "Result": f"{qr['us_short_postal_codes_padded']} padded; 200 CA FSAs kept", "Status": "FIXED"},
            {"Check": "Raw Lead Time Anomaly", "Result": f"{da['raw_lead_time_stats']['min']}–{da['raw_lead_time_stats']['max']}d → K=2,000d", "Status": "RECOVERED"},
            {"Check": "Order-Year Collapse", "Result": f"{da['order_date_year_collapse_collisions']}/{da['order_date_unique_dates']} dates collided", "Status": "RECOVERED"},
            {"Check": "Exact Dup Rows (excl. ID)", "Result": f"{qr['exact_duplicates_excl_row_id']} flagged", "Status": "FLAGGED"},
            {"Check": "Product×Factory Positivity", "Result": f"{ci['observed_product_factory_cells']}/{ci['total_product_factory_cells']} cells observed", "Status": "LIMITATION"},
            {"Check": "Multi-Factory Same ShipDt", "Result": f"{ci['multi_factory_same_ship_date']}/{ci['multi_factory_base_orders']} (100%)", "Status": "LIMITATION"},
        ]
        st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True, height=340)
    else:
        st.info("Run `python scripts/run_pipeline.py` to generate full audit artifacts.")

# Footer navigation hint
st.info(
    "**Explore the Left Sidebar Pages:**  "
    "1️⃣ **EDA & Geospatial** (ANOVA proof & route map) · "
    "2️⃣ **ML Lead-Time Lab** (temporal validation & residuals) · "
    "3️⃣ **Optimization Simulator** (live OR-Tools MIP & Pareto curve) · "
    "4️⃣ **Recommendations & Risk** (Monte Carlo stability & CSV export)"
)
