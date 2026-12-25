"""Unit tests for EDA statistics, KPI calculations, and reporting study."""

from nassau.config import ScenarioConfig
from nassau.data_loader import build_clean_dataset, load_reference_tables
from nassau.eda_stats import compute_eda_summary
from nassau.kpis import compute_kpi_bundle
from nassau.optimization import (
    compute_pareto_frontier,
    run_monte_carlo_profit_stability,
    solve_factory_allocation_mip,
)
from nassau.reporting import run_solver_and_sensitivity_study


def test_eda_anova_and_clustering_invariants():
    df, _ = build_clean_dataset(save_outputs=False)
    eda = compute_eda_summary(df, save_outputs=False)
    sm_row = next(r for r in eda["anova_variance_explained"] if r["feature"] == "Ship Mode")
    fac_row = next(r for r in eda["anova_variance_explained"] if r["feature"] == "current_factory")
    assert sm_row["eta_squared_pct"] > 65.0
    assert fac_row["eta_squared_pct"] < 1.0
    assert abs(eda["correlations"]["haversine_vs_reconstructed_lead_time"]["pearson_r"]) < 0.05
    assert eda["demand_zone_clustering"]["best_k"] >= 3
    assert eda["demand_zone_clustering"]["best_silhouette"] > 0.30

    # Route performance clustering & Region x Product congestion profiling
    rc = eda["route_performance_clustering"]
    assert rc["routes_clustered"] > 0
    assert rc["best_k"] >= 2
    assert len(rc["consistently_slow_routes"]) > 0
    assert len(rc["cluster_summary"]) == rc["best_k"]

    rpc = eda["region_product_congestion"]
    assert rpc["combos_analyzed"] > 0
    assert len(rpc["top_congested"]) > 0
    scores = [r["congestion_score"] for r in rpc["top_congested"]]
    assert scores == sorted(scores, reverse=True)


def test_kpi_bundle_bounds_and_breakdown():
    df, _ = build_clean_dataset(save_outputs=False)
    fac, pmap = load_reference_tables()
    cfg = ScenarioConfig()
    opt = solve_factory_allocation_mip(df, fac, pmap, cfg)
    mc = run_monte_carlo_profit_stability(
        opt["baseline"]["total_unit_road_km"],
        opt["optimized"]["total_unit_road_km"],
        opt["optimized"]["reassigned_units"],
        cfg,
        n_sims=300,
    )
    pred_lt = {
        "pred_lt_current_days": 3.971,
        "pred_lt_optimized_days": 3.9746,
        "pred_lt_reduction_pct": -0.09,
    }
    kpis = compute_kpi_bundle(df, opt, mc, model_q90_abs_error=1.76, pred_lt_summary=pred_lt)
    assert kpis["lead_time_reduction_pct"] == -0.09
    assert kpis["pred_lt_current_days"] == 3.971
    assert kpis["pred_lt_optimized_days"] == 3.975
    assert 0.0 <= kpis["scenario_confidence_score"] <= 100.0
    bd = kpis["confidence_breakdown"]
    assert abs(
        (bd["sample_support_pts_of_40"] + bd["observational_support_pts_of_40"] + bd["predictive_precision_pts_of_20"])
        - kpis["scenario_confidence_score"]
    ) <= 0.3
    assert kpis["recommendation_coverage_demand_pct"] == 100.0
    assert kpis["high_evidence_demand_pct"] > 99.0
    assert kpis["covered_units"] == float(df["Units"].sum())
    assert kpis["total_units"] == float(df["Units"].sum())

    # Filtered optimization against full-catalog denominator reports partial coverage honestly
    df_west = df[df["Region"] == "Pacific"].copy()
    opt_west = solve_factory_allocation_mip(df_west, fac, pmap, cfg)
    kpis_west = compute_kpi_bundle(df, opt_west, mc, model_q90_abs_error=1.76, pred_lt_summary=pred_lt)
    assert 0.0 < kpis_west["recommendation_coverage_demand_pct"] < 100.0
    assert kpis_west["total_units"] == float(df["Units"].sum())
    assert abs(kpis_west["covered_units"] - float(df_west["Units"].sum())) < 1.0

    # Non-optimal status must return complete fallback keys without KeyError
    kpis_infeas = compute_kpi_bundle(df, {"status": "INFEASIBLE"}, mc, model_q90_abs_error=1.76)
    assert set(kpis.keys()) == set(kpis_infeas.keys())
    assert kpis_infeas["scenario_confidence_score"] == 0.0
    assert kpis_infeas["confidence_breakdown"]["sample_support_pts_of_40"] == 0.0

    # Zero-unit assignment rows must not raise ZeroDivisionError
    opt_zero_u = {
        "status": "OPTIMAL",
        "baseline": opt["baseline"],
        "optimized": opt["optimized"],
        "assignments": [{"Product ID": "CHO-MIL-31000", "units": 0.0, "reassigned": False}],
    }
    kpis_zero_u = compute_kpi_bundle(df, opt_zero_u, mc, model_q90_abs_error=1.76)
    assert kpis_zero_u["confidence_breakdown"]["sample_support_pts_of_40"] == 0.0
    assert kpis_zero_u["confidence_breakdown"]["observational_support_pts_of_40"] == 0.0


def test_sloped_pareto_frontier_and_reporting_study():
    df, _ = build_clean_dataset(save_outputs=False)
    fac, pmap = load_reference_tables()
    cfg = ScenarioConfig(allow_cross_factory_penalty_usd=0.45)
    pareto = compute_pareto_frontier(df, fac, pmap, cfg, alphas=[0.0, 0.5, 1.0])
    assert len(pareto) == 3
    # Higher alpha (more speed focus) must achieve <= distance and >= cost
    assert pareto[2]["avg_road_km_per_unit"] <= pareto[0]["avg_road_km_per_unit"]
    assert pareto[2]["total_landed_cost"] >= pareto[0]["total_landed_cost"]

    study = run_solver_and_sensitivity_study(save_outputs=False)
    by_label = {r["formulation"]: r for r in study["formulation_comparison"]}
    assert (
        by_label["GLOP Multi-Source (Unrestricted)"]["distance_reduction_pct"]
        > by_label["SCIP Single-Source MIP (Unrestricted)"]["distance_reduction_pct"]
    )
