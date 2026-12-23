"""End-to-end pipeline runner: Phase 1 (Clean/Audit) -> Phase 2 (EDA) -> Phase 3 (ML & OR)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nassau.config import PROCESSED_DIR, ScenarioConfig
from nassau.data_loader import build_clean_dataset, load_reference_tables
from nassau.eda_stats import compute_eda_summary
from nassau.kpis import compute_kpi_bundle
from nassau.modeling import train_and_evaluate_models
from nassau.optimization import (
    compute_pareto_frontier,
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

    logger.info("=== PHASE 2: EDA, ANOVA, Correlations & Demand-Zone Clustering ===")
    eda = compute_eda_summary(df, save_outputs=True)
    sm_eta = eda["anova_variance_explained"][0]["eta_squared_pct"]
    fac_eta = next(x["eta_squared_pct"] for x in eda["anova_variance_explained"] if x["feature"] == "current_factory")
    r_km = eda["correlations"]["haversine_vs_reconstructed_lead_time"]["pearson_r"]
    logger.info("ANOVA eta^2: ShipMode=%.2f%% | Factory=%.3f%% | r(Haversine, LT)=%.5f", sm_eta, fac_eta, r_km)

    logger.info("=== PHASE 3A: scikit-learn Pipelines & Chronological Validation ===")
    ml = train_and_evaluate_models(df, save_artifacts=True)
    for m_name, m_res in ml["models"].items():
        h = m_res["holdout_2024"]
        cv = m_res["cv_mean"]
        logger.info("  %-20s | CV RMSE=%.4f (R2=%.4f) | Holdout RMSE=%.4f (MAE=%.4f, R2=%.4f)",
                    m_name, cv["rmse"], cv["r2"], h["rmse"], h["mae"], h["r2"])

    logger.info("=== PHASE 3B: Google OR-Tools Optimization & Default Pareto Sweep ===")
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
    best_q90 = ml["models"][ml["best_model_holdout"]]["q90_abs_error_days"]
    kpis = compute_kpi_bundle(df, opt, mc, best_q90)

    out_summary = {
        "default_optimization": {
            "status": opt["status"],
            "solver": opt["solver"],
            "baseline": opt["baseline"],
            "optimized": opt["optimized"],
            "factory_utilization": opt["factory_utilization"],
        },
        "pareto_frontier": pareto,
        "monte_carlo": {k: v for k, v in mc.items() if k != "samples"},
        "kpis": kpis,
    }
    (PROCESSED_DIR / "optimization_summary.json").write_text(
        json.dumps(out_summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "OR-Tools (%s): %s | Distance reduction=%.2f%% | Modeled saving=$%.2f | Confidence=%.1f/100",
        opt["solver"],
        opt["status"],
        opt["optimized"]["distance_reduction_pct"],
        opt["optimized"]["modeled_cost_saving_usd"],
        kpis["scenario_confidence_score"],
    )
    logger.info("=== PIPELINE COMPLETE ===")


if __name__ == "__main__":
    main()
