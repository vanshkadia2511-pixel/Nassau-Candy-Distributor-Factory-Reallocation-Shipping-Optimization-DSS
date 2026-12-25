"""Google OR-Tools MIP/LP constraint satisfaction & KPI sanity tests."""

import joblib
import pytest

from nassau.config import MODELS_DIR, ScenarioConfig
from nassau.data_loader import build_clean_dataset, load_reference_tables
from nassau.optimization import (
    build_top_n_recommendations,
    evaluate_optimization_lead_times,
    predict_lead_times_for_factory,
    run_monte_carlo_profit_stability,
    simulate_single_product_reassignment,
    solve_factory_allocation_mip,
)


def test_lp_multi_source_optimal_and_conserves_demand():
    df, _ = build_clean_dataset(save_outputs=False)
    fac, pmap = load_reference_tables()
    cfg = ScenarioConfig(alpha_speed=0.7, single_source_per_sku=False, capacity_multiplier=1.35)
    res = solve_factory_allocation_mip(df, fac, pmap, cfg)
    assert res["status"] == "OPTIMAL"
    assert res["solver"] == "GLOP"

    assigned_units = sum(r["units"] for r in res["assignments"])
    assert abs(assigned_units - df["Units"].sum()) < 1.0
    assert res["optimized"]["distance_reduction_pct"] >= 0.0

    for _f, u in res["factory_utilization"].items():
        assert u["optimized_units"] <= u["capacity_units"] + 1.0


def test_mip_single_source_and_compatibility():
    df, _ = build_clean_dataset(save_outputs=False)
    fac, pmap = load_reference_tables()
    cfg = ScenarioConfig(
        alpha_speed=1.0,
        single_source_per_sku=True,
        enforce_compatibility=True,
        capacity_multiplier=1.50,
    )
    res = solve_factory_allocation_mip(df, fac, pmap, cfg)
    assert res["status"] in ("OPTIMAL", "FEASIBLE")
    assert res["solver"] == "SCIP"
    # Every SKU must map to exactly 1 recommended factory
    sku_to_facs = {}
    for r in res["assignments"]:
        sku_to_facs.setdefault(r["Product ID"], set()).add(r["recommended_factory"])
    assert all(len(v) == 1 for v in sku_to_facs.values())


def test_single_product_simulator_and_monte_carlo():
    df, _ = build_clean_dataset(save_outputs=False)
    fac, _ = load_reference_tables()
    cfg = ScenarioConfig()
    sim = simulate_single_product_reassignment(df, fac, "CHO-MIL-31000", cfg)
    assert len(sim) == 5
    assert int(sim["is_current"].sum()) == 1

    # Filtered slice with full_sku_order_count must preserve full-history risk tier
    narrow = df[df["Product ID"] == "CHO-MIL-31000"].head(5)
    sim_full_depth = simulate_single_product_reassignment(
        narrow, fac, "CHO-MIL-31000", cfg, full_sku_order_count=2137
    )
    assert (sim_full_depth.loc[~sim_full_depth["is_current"], "risk_level"] == "Medium (Extrapolated)").all()

    mc = run_monte_carlo_profit_stability(1000000.0, 750000.0, 5000.0, cfg, n_sims=500)
    assert 0.0 <= mc["prob_net_positive_pct"] <= 100.0
    assert len(mc["samples"]) == 500


def test_zero_freight_no_pointless_churn_and_empty_df():
    df, _ = build_clean_dataset(save_outputs=False)
    fac, pmap = load_reference_tables()

    # Empty input must degrade gracefully
    empty_res = solve_factory_allocation_mip(df.iloc[0:0], fac, pmap, ScenarioConfig())
    assert empty_res["status"] == "EMPTY_DATA"

    # When freight rate = 0 and alpha_speed = 0 (pure cost), tie-breaker avoids pointless reassignments
    cfg_zero = ScenarioConfig(alpha_speed=0.0, freight_cost_per_unit_1000km=0.0)
    res_zero = solve_factory_allocation_mip(df, fac, pmap, cfg_zero)
    assert res_zero["status"] == "OPTIMAL"
    assert res_zero["optimized"]["reassigned_units"] == 0.0
    assert res_zero["optimized"]["modeled_cost_saving_usd"] == 0.0


def test_ml_lead_time_simulation_and_top_n_recommendations():
    df, _ = build_clean_dataset(save_outputs=False)
    fac, pmap = load_reference_tables()
    cfg = ScenarioConfig(alpha_speed=0.7)
    lr_pipe = joblib.load(MODELS_DIR / "linear_regression.joblib")

    # Unknown factory raises ValueError
    with pytest.raises(ValueError, match="Unknown factory"):
        predict_lead_times_for_factory(df.head(5), fac, lr_pipe, "Nonexistent Factory")

    # Single-product simulation with ML pipeline includes predicted LT columns and risk level
    sim = simulate_single_product_reassignment(df, fac, "CHO-MIL-31000", cfg, model_pipeline=lr_pipe)
    assert len(sim) == 5
    for col in ("pred_lead_time_days", "pred_lt_reduction_days", "pred_lt_reduction_pct", "risk_level"):
        assert col in sim.columns
    assert sim["pred_lead_time_days"].notna().all()

    # Sparse SKU gets High (Sparse SKU) risk level when moved to another factory
    sim_sparse = simulate_single_product_reassignment(df, fac, "OTH-FIZ-56000", cfg, model_pipeline=lr_pipe)
    assert (sim_sparse.loc[~sim_sparse["is_current"], "risk_level"] == "High (Sparse SKU)").all()

    # Optimization lead-time evaluation & composite Top-N recommendations
    opt = solve_factory_allocation_mip(df, fac, pmap, cfg)
    lt_sum = evaluate_optimization_lead_times(df, opt, fac, lr_pipe)
    assert lt_sum["pred_lt_current_days"] > 0.0
    assert lt_sum["pred_lt_optimized_days"] > 0.0

    # Empty data handled cleanly
    empty_lt = evaluate_optimization_lead_times(df.iloc[0:0], opt, fac, lr_pipe)
    assert empty_lt["pred_lt_reduction_pct"] == 0.0

    top5 = build_top_n_recommendations(df, opt, fac, cfg, model_pipeline=lr_pipe, top_n=5)
    assert len(top5) == 5
    assert list(top5["rank"]) == [1, 2, 3, 4, 5]
    assert (top5["composite_score"].diff().dropna() <= 0).all()
    for col in ("pred_lt_current_d", "pred_lt_recommended_d", "pred_lt_reduction_pct", "risk_tier"):
        assert col in top5.columns

    # Zero reassignment returns empty DataFrame from build_top_n_recommendations
    # AND MUST yield exact 0.0000d / 0.00% ML lead-time delta (unit-weighting invariant)
    opt_zero = solve_factory_allocation_mip(df, fac, pmap, ScenarioConfig(alpha_speed=0.0, freight_cost_per_unit_1000km=0.0))
    assert build_top_n_recommendations(df, opt_zero, fac, cfg).empty
    lt_zero = evaluate_optimization_lead_times(df, opt_zero, fac, lr_pipe)
    assert lt_zero["pred_lt_saved_days"] == 0.0
    assert lt_zero["pred_lt_reduction_pct"] == 0.0
    assert lt_zero["pred_lt_current_days"] == lt_zero["pred_lt_optimized_days"]

    # Filtered df_lanes must propagate into Top-N ML lead-time columns (matching filtered solver run)
    df_fc = df[df["Ship Mode"] == "First Class"].copy()
    opt_fc = solve_factory_allocation_mip(df_fc, fac, pmap, cfg)
    top5_fc = build_top_n_recommendations(df, opt_fc, fac, cfg, model_pipeline=lr_pipe, top_n=5, df_lanes=df_fc)
    assert not top5_fc.empty
    # First Class mean LT is ~2.18d, strictly lower than overall ~3.97d
    assert top5_fc["pred_lt_current_d"].dropna().mean() < 3.0


def test_csv_formula_sanitization():
    import sys
    from pathlib import Path

    import pandas as pd

    app_dir = str(Path(__file__).resolve().parents[1] / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    from ui_helpers import fmt_usd, sanitize_csv_for_excel

    raw = pd.DataFrame(
        {
            "a": ["=CMD('x')", "+1+1", "-2", "@SUM(A1)", "\tcmd", "\rcmd", "safe"],
            "s": pd.Series(["=1", "+2", "-3", "@4", "\t5", "\r6", "ok"], dtype="string"),
            "b": [1, 2, 3, 4, 5, 6, 7],
        }
    )
    safe = sanitize_csv_for_excel(raw)
    assert safe["a"].iloc[0] == "'=CMD('x')"
    assert safe["a"].iloc[1] == "'+1+1"
    assert safe["a"].iloc[2] == "'-2"
    assert safe["a"].iloc[3] == "'@SUM(A1)"
    assert safe["a"].iloc[4] == "'\tcmd"
    assert safe["a"].iloc[5] == "'\rcmd"
    assert safe["a"].iloc[6] == "safe"
    assert list(safe["s"]) == ["'=1", "'+2", "'-3", "'@4", "'\t5", "'\r6", "ok"]
    assert list(safe["b"]) == [1, 2, 3, 4, 5, 6, 7]

    assert fmt_usd(-1294.4, 0) == "-$1,294"
    assert fmt_usd(-1908.58, 2) == "-$1,908.58"
    assert fmt_usd(-0.001, 2) == "$0.00"
    assert fmt_usd(0.0, 0) == "$0"
    assert fmt_usd(12898.05, 2) == "$12,898.05"
