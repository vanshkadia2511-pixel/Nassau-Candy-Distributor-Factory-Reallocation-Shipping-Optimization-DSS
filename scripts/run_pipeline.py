"""End-to-end pipeline runner: Phase 1 (Clean/Audit) -> Phase 2 (EDA) -> Phase 3 (ML & OR)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib

from nassau.config import MODELS_DIR, PROCESSED_DIR, ScenarioConfig
from nassau.data_loader import build_clean_dataset, load_reference_tables
from nassau.eda_stats import compute_eda_summary
from nassau.kpis import compute_kpi_bundle
from nassau.modeling import train_and_evaluate_models
from nassau.optimization import (
    build_top_n_recommendations,
    compute_pareto_frontier,
    evaluate_optimization_lead_times,
    run_monte_carlo_profit_stability,
    solve_factory_allocation_mip,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("run_pipeline")


def main() -> None:
    logger.info("=== PHASE 1: Data Ingestion, Validation & Date Reconstruction ===")
    df, qr = build_clean_dataset(save_outputs=True)
    logger.info(
        "Rows=%d | Nulls=%d | Unmapped=%d | ShiftDetected=%s (K=%dd) | Sales=$%.2f | GP=$%.2f",
        qr["row_count"],
        qr["total_nulls_raw"],
        qr["unmapped_product_rows"],
        qr["date_audit"]["date_shift_detected"],
        qr["date_audit"]["inferred_ship_date_shift_days"],
        qr["financial_integrity"]["total_sales"],
        qr["financial_integrity"]["total_gross_profit"],
    )

    logger.info("=== PHASE 2: EDA, ANOVA, Correlations, Route/Congestion & Demand-Zone Clustering ===")
    eda = compute_eda_summary(df, save_outputs=True)
    sm_eta = eda["anova_variance_explained"][0]["eta_squared_pct"]
    fac_eta = next(x["eta_squared_pct"] for x in eda["anova_variance_explained"] if x["feature"] == "current_factory")
    r_km = eda["correlations"]["haversine_vs_reconstructed_lead_time"]["pearson_r"]
    rc = eda["route_performance_clustering"]
    rpc = eda["region_product_congestion"]
    logger.info("ANOVA eta^2: ShipMode=%.2f%% | Factory=%.3f%% | r(Haversine, LT)=%.5f", sm_eta, fac_eta, r_km)
    logger.info(
        "Outliers flagged=%d | Route clustering: k=%d (sil=%.4f, n=%d) | Congestion combos=%d",
        qr["outlier_audit"]["lead_time_outlier_count"],
        rc["best_k"],
        rc["best_silhouette"],
        rc["routes_clustered"],
        rpc["combos_analyzed"],
    )

    logger.info("=== PHASE 3A: scikit-learn Pipelines & Chronological Validation ===")
    ml = train_and_evaluate_models(df, save_artifacts=True)
    oh = ml["outlier_handling"]
    logger.info(
        "Modeling rows=%d (removed %d Tukey 1.5x IQR extreme outliers from %d raw rows)",
        oh["modeling_rows"],
        oh["extreme_outliers_removed"],
        oh["raw_rows"],
    )
    for m_name, m_res in ml["models"].items():
        h = m_res["holdout_2024"]
        cv = m_res["cv_mean"]
        logger.info("  %-20s | CV RMSE=%.4f (R2=%.4f) | Holdout RMSE=%.4f (MAE=%.4f, R2=%.4f)",
                    m_name, cv["rmse"], cv["r2"], h["rmse"], h["mae"], h["r2"])
    logger.info(
        "Best overall holdout: %s | Best client ML model: %s",
        ml["best_model_holdout"],
        ml["best_ml_model_holdout"],
    )

    logger.info("=== PHASE 3B: Google OR-Tools Optimization, ML Lead-Time Simulation & Top-N Ranking ===")
    factory_coords, product_map = load_reference_tables()
    cfg = ScenarioConfig()
    opt = solve_factory_allocation_mip(df, factory_coords, product_map, cfg)
    pareto = compute_pareto_frontier(df, factory_coords, product_map, cfg)
    mc = run_monte_carlo_profit_stability(
        opt["baseline"]["total_unit_road_km"],
        opt["optimized"]["total_unit_road_km"],
        opt["optimized"]["reassigned_units"],
        cfg,
    )

    # Load best client ML model (LR / RF / GBR) for scenario lead-time prediction
    best_ml_name = ml["best_ml_model_holdout"]
    best_ml_safe = best_ml_name.lower().replace(" ", "_").replace("-", "_")
    best_ml_pipeline = joblib.load(MODELS_DIR / f"{best_ml_safe}.joblib")
    pred_lt_summary = evaluate_optimization_lead_times(df, opt, factory_coords, best_ml_pipeline)
    top_n_df = build_top_n_recommendations(
        df, opt, factory_coords, cfg, model_pipeline=best_ml_pipeline, top_n=10
    )

    best_q90 = ml["models"][ml["best_model_holdout"]]["q90_abs_error_days"]
    kpis = compute_kpi_bundle(df, opt, mc, best_q90, pred_lt_summary=pred_lt_summary)

    out_summary = {
        "default_optimization": {
            "status": opt["status"],
            "solver": opt["solver"],
            "baseline": opt["baseline"],
            "optimized": opt["optimized"],
            "factory_utilization": opt["factory_utilization"],
        },
        "ml_model_used_for_simulation": best_ml_name,
        "predicted_lead_time_summary": pred_lt_summary,
        "top_10_recommendations": top_n_df.to_dict(orient="records") if not top_n_df.empty else [],
        "pareto_frontier": pareto,
        "monte_carlo": {k: v for k, v in mc.items() if k != "samples"},
        "kpis": kpis,
    }
    (PROCESSED_DIR / "optimization_summary.json").write_text(
        json.dumps(out_summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "OR-Tools (%s): %s | Distance red=%.2f%% | ML Pred LT red=%.2f%% (%.3fd -> %.3fd, %s) | Saving=$%.2f | Confidence=%.1f/100",
        opt["solver"],
        opt["status"],
        opt["optimized"]["distance_reduction_pct"],
        pred_lt_summary["pred_lt_reduction_pct"],
        pred_lt_summary["pred_lt_current_days"],
        pred_lt_summary["pred_lt_optimized_days"],
        best_ml_name,
        opt["optimized"]["modeled_cost_saving_usd"],
        kpis["scenario_confidence_score"],
    )
    logger.info("=== PIPELINE COMPLETE ===")


if __name__ == "__main__":
    main()
