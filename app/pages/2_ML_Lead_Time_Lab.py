"""Page 2: ML Lead-Time Lab — Chronological Validation, Residuals & Interpretability."""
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
    inject_custom_css,
    load_all_summaries,
    load_holdout_predictions,
    load_orders_data,
    render_data_trust_banner,
    render_global_sidebar,
)

st.set_page_config(page_title="ML Lead-Time Lab | Nassau Candy DSS", page_icon="🧪", layout="wide")
inject_custom_css()

df_all = load_orders_data()
df_filtered, _, _ = render_global_sidebar(df_all)
_, _, ml, _ = load_all_summaries()
preds = load_holdout_predictions()

st.title("ML Lead-Time Prediction Lab & Leakage-Free Validation")
render_data_trust_banner()

if not ml or preds.empty:
    st.error("Model artifacts not found. Run `python scripts/run_pipeline.py` first.")
    st.stop()

if len(df_filtered) < len(df_all):
    st.caption(
        "*Note: Sidebar filters are shown for navigation consistency; ML benchmarks and diagnostics below "
        "always evaluate the precomputed **full-dataset** chronological holdout (`2021–2023 → 2024`).*"
    )

vs = ml["validation_strategy"]
oh = ml.get("outlier_handling", {})
st.info(
    f"**Validation Protocol:** Expanding-window `{vs['cv']}` + strict chronological holdout "
    f"(Train: **{vs['holdout_train_years']}**, `n={vs['train_rows']:,}` → Test: **{vs['holdout_test_year']}**, "
    f"`n={vs['test_rows']:,}`). Base-order overlap across split: **{vs['base_order_overlap']}**."
)

if oh:
    st.caption(
        f"**Outlier Handling ({oh.get('method', 'Tukey 1.5x IQR')}):** Bounds = `[{oh.get('iqr_lower_bound_days', 0)}, {oh.get('iqr_upper_bound_days', 8)}]` days · "
        f"Removed **{oh.get('extreme_outliers_removed', 0)}** extreme outlier rows from ML training matrix "
        f"(`{oh.get('modeling_rows', 0):,}` modeling rows vs. `{oh.get('raw_rows', 0):,}` total accounting rows preserved)."
    )

# Model Comparison Table
rows = []
for name, res in ml["models"].items():
    rows.append({
        "Model": name,
        "CV MAE (d)": res["cv_mean"]["mae"],
        "CV RMSE (d)": res["cv_mean"]["rmse"],
        "CV R²": res["cv_mean"]["r2"],
        "Holdout MAE (d)": res["holdout_2024"]["mae"],
        "Holdout RMSE (d)": res["holdout_2024"]["rmse"],
        "Holdout R²": res["holdout_2024"]["r2"],
        "90% |Error| (d)": res["q90_abs_error_days"],
    })
cmp_df = pd.DataFrame(rows).sort_values("Holdout RMSE (d)")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Best Overall Holdout", ml["best_model_holdout"])
c2.metric("Best Client ML Model", ml.get("best_ml_model_holdout", "Linear Regression"), "LR / RF / GBR")
c3.metric("RMSE Lift vs. Baseline", f"{ml['rmse_improvement_over_baseline_days']:.4f} d")
c4.metric("Outliers Removed (ML)", f"{oh.get('extreme_outliers_removed', 0)}", f"{len(ml['features']['excluded_leakage_columns'])} leak cols excluded")

st.subheader("Model Comparison (5-Fold TimeSeriesSplit & 2024 Chronological Holdout)")
st.dataframe(cmp_df, width="stretch", hide_index=True)
if ml.get("selection_criterion"):
    st.success(f"**Model Selection Criterion (Accuracy + Interpretability):** {ml['selection_criterion']}")
st.caption(ml["scientific_interpretation"])

# Model selector for diagnostics
model_names = list(ml["models"].keys())
default_idx = model_names.index(ml["best_ml_model_holdout"]) if ml.get("best_ml_model_holdout") in model_names else 0
sel_model = st.selectbox("Inspect Model Diagnostics", options=model_names, index=default_idx)
safe_col = "pred_" + sel_model.lower().replace(" ", "_").replace("-", "_")
m_info = ml["models"][sel_model]

d1, d2 = st.columns(2)
with d1:
    st.subheader(f"Residual Distribution ({sel_model})")
    residuals = preds["lead_time_days"] - preds[safe_col]
    fig_res = px.histogram(residuals, nbins=35, color_discrete_sequence=[BRAND_COLORS["primary"]])
    fig_res.add_vline(x=0, line_dash="dash", line_color=BRAND_COLORS["danger"])
    fig_res.update_layout(
        height=330, showlegend=False,
        xaxis_title="Residual (Actual − Predicted days)", yaxis_title="Count",
        margin=dict(l=20, r=20, t=15, b=20),
    )
    st.plotly_chart(fig_res, width="stretch")
    rs = m_info["residual_summary"]
    st.caption(f"Mean={rs['mean']:.3f}d · Std={rs['std']:.3f}d · P5={rs['p5']:.2f}d · P50={rs['p50']:.2f}d · P95={rs['p95']:.2f}d")

with d2:
    st.subheader(f"Permutation Feature Importance ({sel_model})")
    imp_df = pd.DataFrame(m_info["permutation_importance"]).sort_values("importance_mean")
    fig_imp = px.bar(
        imp_df, x="importance_mean", y="feature", orientation="h",
        error_x="importance_std",
        color_discrete_sequence=[BRAND_COLORS["secondary"]],
    )
    fig_imp.update_layout(
        height=330, xaxis_title="Δ RMSE when feature shuffled (days)", yaxis_title="",
        margin=dict(l=10, r=20, t=15, b=20),
    )
    st.plotly_chart(fig_imp, width="stretch")

# Subgroup error analysis
st.subheader(f"Subgroup Error Breakdown ({sel_model} — 2024 Holdout)")
sg_tabs = st.tabs(["By Ship Mode", "By Region", "By Factory", "By Division"])
for tab, key in zip(sg_tabs, ["Ship Mode", "Region", "current_factory", "Division"], strict=True):
    with tab:
        sg_df = pd.DataFrame(m_info["subgroup_mae"][key])
        fig_sg = px.bar(
            sg_df, x=key, y="mae", text=sg_df["mae"].map(lambda v: f"{v:.3f}d"),
            color="bias", color_continuous_scale="RdBu_r",
            color_continuous_midpoint=0.0, hover_data={"n": True, "bias": ":.3f"},
        )
        fig_sg.update_traces(textposition="outside")
        fig_sg.update_layout(height=280, yaxis_title="MAE (days)", margin=dict(l=20, r=20, t=15, b=20))
        st.plotly_chart(fig_sg, width="stretch")

# Leakage audit expander
with st.expander("Point-in-Time Feature Audit & Leakage Prevention Checklist", expanded=False):
    st.write("**Categorical Features Used:**", ", ".join(f"`{c}`" for c in ml["features"]["categorical"]))
    st.write("**Numeric Features Used:**", ", ".join(f"`{c}`" for c in ml["features"]["numeric"]))
    st.write("**Explicitly Excluded (Leakage Risk):**", ", ".join(f"`{c}`" for c in ml["features"]["excluded_leakage_columns"]))
    st.write("All `OneHotEncoder` and `StandardScaler` transformations fit strictly inside `scikit-learn` `Pipeline`/`ColumnTransformer` per training fold.")
