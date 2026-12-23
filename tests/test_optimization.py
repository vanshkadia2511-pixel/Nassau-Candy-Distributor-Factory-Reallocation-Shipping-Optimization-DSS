"""Google OR-Tools MIP/LP constraint satisfaction & KPI sanity tests."""

from nassau.config import ScenarioConfig
from nassau.data_loader import build_clean_dataset, load_reference_tables
from nassau.optimization import (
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


def test_csv_formula_sanitization():
    import sys
    from pathlib import Path

    import pandas as pd

    app_dir = str(Path(__file__).resolve().parents[1] / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    from ui_helpers import sanitize_csv_for_excel

    raw = pd.DataFrame({"a": ["=CMD('x')", "+1+1", "-2", "@SUM(A1)", "safe"], "b": [1, 2, 3, 4, 5]})
    safe = sanitize_csv_for_excel(raw)
    assert safe["a"].iloc[0] == "'=CMD('x')"
    assert safe["a"].iloc[1] == "'+1+1"
    assert safe["a"].iloc[2] == "'-2"
    assert safe["a"].iloc[3] == "'@SUM(A1)"
    assert safe["a"].iloc[4] == "safe"
    assert list(safe["b"]) == [1, 2, 3, 4, 5]
