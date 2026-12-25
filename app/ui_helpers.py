"""Shared caching, sidebar filters, and styling helpers for the Streamlit app."""
# ruff: noqa: E402

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.io as pio
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nassau.config import (
    CLEAN_PARQUET_PATH,
    DEFAULT_ALPHA_SPEED,
    DEFAULT_CAPACITY_MULTIPLIER,
    DEFAULT_DETOUR_FACTOR,
    DEFAULT_FREIGHT_COST_PER_UNIT_1000KM,
    EDA_SUMMARY_PATH,
    MODEL_METRICS_PATH,
    MODELS_DIR,
    PROCESSED_DIR,
    QUALITY_REPORT_PATH,
    SHIP_MODE_ORDER,
    ScenarioConfig,
)
from nassau.data_loader import build_clean_dataset, load_reference_tables

# Crisp modern Plotly theme
pio.templates.default = "plotly_white"
BRAND_COLORS = {
    "primary": "#5B4BFF",
    "secondary": "#0EA5E9",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "muted": "#6B7280",
    "dark": "#111827",
}

FACTORY_PALETTE = {
    "Lot's O' Nuts": "#5B4BFF",
    "Wicked Choccy's": "#0EA5E9",
    "Secret Factory": "#10B981",
    "The Other Factory": "#F59E0B",
    "Sugar Shack": "#EC4899",
}


def inject_custom_css() -> None:
    """Apply clean, modern BI dashboard styling."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(17, 24, 39, 0.04);
        }
        [data-testid="stMetricLabel"] { font-size: 0.78rem; color: #4B5563; font-weight: 600; }
        [data-testid="stMetricValue"] { font-size: 1.38rem; color: #111827; font-weight: 700; }
        .trust-banner {
            background: #FFFBEB;
            border-left: 4px solid #F59E0B;
            border-radius: 8px;
            padding: 12px 16px;
            margin-bottom: 1rem;
            color: #78350F;
            font-size: 0.90rem;
            line-height: 1.45;
        }
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            padding: 16px 20px;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_data_trust_banner() -> None:
    """Display transparent scientific disclaimer across every page."""
    st.markdown(
        """
        <div class="trust-banner">
        <strong>Scientific Transparency Notice:</strong> Raw CSV dates contain a synthetic offset
        (raw lead time 904–1,642 days; 4 Order ID years collapsed into 2). This app applies the
        verified <strong>K = 2,000 day</strong> reconstruction for baseline analytics (0–11 days).
        Historical transit time shows <strong>no causal distance/factory signal</strong>
        (<em>r</em> = 0.003, <em>p</em> = 0.75; 1,718/1,718 multi-factory orders share the same Ship Date; 60/75
        product–factory pairs are unobserved). Reallocation savings below are
        <strong>OR-Tools scenario estimates</strong> driven by configurable freight/capacity
        assumptions — <em>not</em> proven historical outcomes.
        </div>
        """,
        unsafe_allow_html=True,
    )


def fmt_usd(val: float, decimals: int = 0) -> str:
    """Format USD currency cleanly (e.g., -$1,294 instead of $-1,294; avoids -$0)."""
    r = round(float(val), decimals)
    if r == 0:
        return f"${0.0:,.{decimals}f}"
    sign = "-" if r < 0 else ""
    return f"{sign}${abs(r):,.{decimals}f}"


def sanitize_csv_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    """Prefix cells starting with formula triggers (=, +, -, @, tab, CR) with a quote."""
    safe = df.copy()
    for col in safe.select_dtypes(include=["object", "string"]).columns:
        safe[col] = safe[col].map(
            lambda v: f"'{v}" if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")) else v
        )
    return safe


@st.cache_data(show_spinner=False)
def cached_solve_mip(
    selected_products: tuple[str, ...],
    selected_regions: tuple[str, ...],
    selected_modes: tuple[str, ...],
    cfg: ScenarioConfig,
) -> dict[str, Any]:
    """Cache OR-Tools optimization solutions by filter & scenario parameters."""
    from nassau.optimization import solve_factory_allocation_mip

    df = load_orders_data()
    if selected_products:
        df = df[df["canonical_product_name"].isin(selected_products)]
    if selected_regions:
        df = df[df["Region"].isin(selected_regions)]
    if selected_modes:
        df = df[df["Ship Mode"].isin(selected_modes)]
    fac_coords, pmap = load_ref_tables()
    return solve_factory_allocation_mip(df, fac_coords, pmap, cfg)


@st.cache_data(show_spinner=False)
def cached_pareto_frontier(
    selected_products: tuple[str, ...],
    selected_regions: tuple[str, ...],
    selected_modes: tuple[str, ...],
    cfg: ScenarioConfig,
) -> list[dict[str, Any]]:
    """Cache 6-point Pareto frontier sweep so widget changes avoid redundant solves."""
    from nassau.optimization import compute_pareto_frontier

    df = load_orders_data()
    if selected_products:
        df = df[df["canonical_product_name"].isin(selected_products)]
    if selected_regions:
        df = df[df["Region"].isin(selected_regions)]
    if selected_modes:
        df = df[df["Ship Mode"].isin(selected_modes)]
    fac_coords, pmap = load_ref_tables()
    return compute_pareto_frontier(df, fac_coords, pmap, cfg, alphas=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])


@st.cache_data
def load_orders_data() -> pd.DataFrame:
    """Cache clean orders table once (filtering happens outside cache per best practice)."""
    if CLEAN_PARQUET_PATH.exists():
        return pd.read_parquet(CLEAN_PARQUET_PATH)
    df, _ = build_clean_dataset(save_outputs=True)
    return df


@st.cache_data
def load_ref_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_reference_tables()


@st.cache_data
def load_json_artifact(path_str: str) -> dict[str, Any]:
    p = Path(path_str)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


@st.cache_data
def load_holdout_predictions() -> pd.DataFrame:
    p = MODELS_DIR / "holdout_predictions.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.DataFrame()


_ALLOWED_MODEL_FILES = {
    "Ship-Mode Baseline": "ship_mode_baseline.joblib",
    "Linear Regression": "linear_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "Gradient Boosting": "gradient_boosting.joblib",
}


@st.cache_resource(show_spinner=False)
def load_ml_pipeline(model_name: str) -> Any | None:
    """Load a trusted local scikit-learn pipeline from models/ using a strict allowlist."""
    fname = _ALLOWED_MODEL_FILES.get(model_name)
    if fname is None:
        return None
    path = MODELS_DIR / fname
    if not path.exists():
        return None
    return joblib.load(path)


def load_all_summaries() -> tuple[dict, dict, dict, dict]:
    qr = load_json_artifact(str(QUALITY_REPORT_PATH))
    eda = load_json_artifact(str(EDA_SUMMARY_PATH))
    ml = load_json_artifact(str(MODEL_METRICS_PATH))
    opt_sum = load_json_artifact(str(PROCESSED_DIR / "optimization_summary.json"))
    return qr, eda, ml, opt_sum


def render_global_sidebar(df: pd.DataFrame) -> tuple[pd.DataFrame, ScenarioConfig, dict[str, Any]]:
    """Render consistent required controls & scenario assumptions drawer."""
    st.sidebar.title("Nassau Candy DSS")
    st.sidebar.caption("Factory Reallocation & Shipping Optimization")
    st.sidebar.divider()

    # Required controls: Product selector, Region selector, Ship Mode filter, Speed-vs-Profit slider
    prod_options = sorted(df["canonical_product_name"].unique().tolist())
    sel_products = st.sidebar.multiselect(
        "Product Selector",
        options=prod_options,
        default=[],
        placeholder="All 15 products",
    )

    reg_options = sorted(df["Region"].unique().tolist())
    sel_regions = st.sidebar.multiselect(
        "Region Selector",
        options=reg_options,
        default=[],
        placeholder="All 4 regions",
    )

    mode_options = [m for m in SHIP_MODE_ORDER if m in df["Ship Mode"].unique()]
    sel_modes = st.sidebar.multiselect(
        "Ship Mode Filter",
        options=mode_options,
        default=[],
        placeholder="All 4 ship modes",
    )

    alpha_speed = st.sidebar.slider(
        "Speed vs. Profit Weight (α)",
        min_value=0.0,
        max_value=1.0,
        value=float(DEFAULT_ALPHA_SPEED),
        step=0.05,
        help="α = 1.0 minimizes distance/transit proxies; α = 0.0 minimizes modeled landed cost.",
    )

    with st.sidebar.expander("Scenario Assumptions Drawer", expanded=False):
        st.caption("Adjust unobserved operational parameters to test sensitivity:")
        detour = st.slider(
            "Road Detour Factor (× Haversine)",
            min_value=1.0,
            max_value=1.6,
            value=float(DEFAULT_DETOUR_FACTOR),
            step=0.05,
            help="Industry range: 1.15× (highway) to 1.45× (urban).",
        )
        freight_rate = st.slider(
            "Freight Rate ($/unit per 1,000 km)",
            min_value=0.05,
            max_value=1.00,
            value=float(DEFAULT_FREIGHT_COST_PER_UNIT_1000KM),
            step=0.05,
        )
        cap_mult = st.slider(
            "Factory Capacity Cap (× current load)",
            min_value=1.0,
            max_value=2.5,
            value=float(DEFAULT_CAPACITY_MULTIPLIER),
            step=0.05,
        )
        transfer_pen = st.slider(
            "Reassignment Penalty ($/unit)",
            min_value=0.0,
            max_value=1.00,
            value=0.0,
            step=0.02,
            help="Estimated tooling/handling overhead per reassigned unit (default break-even ≈ $0.61/u).",
        )
        enforce_compat = st.checkbox(
            "Enforce Product-Group Compatibility",
            value=False,
            help="Restricts Chocolate/Sugar/Specialty SKUs to factories that already produce that group.",
        )
        single_source = st.checkbox(
            "Single-Source per SKU (MIP)",
            value=False,
            help="On = binary SCIP MIP (1 factory/SKU). Off = regional GLOP LP (multi-sourcing allowed).",
        )

    # Filter outside cache
    filtered = df.copy()
    if sel_products:
        filtered = filtered[filtered["canonical_product_name"].isin(sel_products)]
    if sel_regions:
        filtered = filtered[filtered["Region"].isin(sel_regions)]
    if sel_modes:
        filtered = filtered[filtered["Ship Mode"].isin(sel_modes)]

    cfg = ScenarioConfig(
        alpha_speed=alpha_speed,
        detour_factor=detour,
        freight_cost_per_unit_1000km=freight_rate,
        capacity_multiplier=cap_mult,
        enforce_compatibility=enforce_compat,
        single_source_per_sku=single_source,
        allow_cross_factory_penalty_usd=transfer_pen,
    )
    meta = {
        "selected_products": sel_products,
        "selected_regions": sel_regions,
        "selected_modes": sel_modes,
    }
    st.sidebar.divider()
    st.sidebar.caption(f"Showing **{len(filtered):,}** / {len(df):,} order lines")
    return filtered, cfg, meta
