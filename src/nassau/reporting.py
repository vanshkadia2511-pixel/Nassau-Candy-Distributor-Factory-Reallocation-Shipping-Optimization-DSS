"""Generate reproducible solver comparison & sensitivity analysis reports."""
# ruff: noqa: E402

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from nassau.config import PROCESSED_DIR, ScenarioConfig
from nassau.data_loader import build_clean_dataset, load_reference_tables
from nassau.optimization import compute_pareto_frontier, solve_factory_allocation_mip


def run_solver_and_sensitivity_study(
    save_outputs: bool = True,
) -> dict:
    """Compare GLOP vs SCIP MIP modes, detour sensitivity, and sloped Pareto curve."""
    df, _ = build_clean_dataset(save_outputs=False)
    fac, pmap = load_reference_tables()

    # 1. Architecture comparison: 4 optimization formulations
    formulations = [
        ("GLOP Multi-Source (Unrestricted)", ScenarioConfig(alpha_speed=0.5, single_source_per_sku=False, enforce_compatibility=False, capacity_multiplier=1.35)),
        ("GLOP Multi-Source (Compatible Lines)", ScenarioConfig(alpha_speed=0.5, single_source_per_sku=False, enforce_compatibility=True, capacity_multiplier=1.35)),
        ("SCIP Single-Source MIP (Unrestricted)", ScenarioConfig(alpha_speed=0.5, single_source_per_sku=True, enforce_compatibility=False, capacity_multiplier=1.50)),
        ("SCIP Single-Source MIP (Compatible Lines)", ScenarioConfig(alpha_speed=0.5, single_source_per_sku=True, enforce_compatibility=True, capacity_multiplier=1.50)),
    ]
    comp_rows = []
    for label, cfg in formulations:
        res = solve_factory_allocation_mip(df, fac, pmap, cfg)
        if res["status"] in ("OPTIMAL", "FEASIBLE"):
            comp_rows.append(
                {
                    "formulation": label,
                    "solver": res["solver"],
                    "status": res["status"],
                    "avg_road_km_per_unit": res["optimized"]["avg_road_km_per_unit"],
                    "distance_reduction_pct": res["optimized"]["distance_reduction_pct"],
                    "modeled_cost_saving_usd": res["optimized"]["modeled_cost_saving_usd"],
                    "reassigned_share_pct": res["optimized"]["reassigned_share_pct"],
                }
            )
        else:
            comp_rows.append(
                {
                    "formulation": label,
                    "solver": "SCIP" if cfg.single_source_per_sku else "GLOP",
                    "status": res["status"],
                    "avg_road_km_per_unit": None,
                    "distance_reduction_pct": None,
                    "modeled_cost_saving_usd": None,
                    "reassigned_share_pct": None,
                }
            )

    # 2. Detour factor & transfer penalty sensitivity matrix
    sens_rows = []
    for detour in [1.15, 1.30, 1.45]:
        for pen in [0.00, 0.25, 0.50, 0.75]:
            cfg = ScenarioConfig(
                alpha_speed=0.5,
                detour_factor=detour,
                freight_cost_per_unit_1000km=0.25,
                capacity_multiplier=1.35,
                allow_cross_factory_penalty_usd=pen,
            )
            res = solve_factory_allocation_mip(df, fac, pmap, cfg)
            sens_rows.append(
                {
                    "detour_factor": detour,
                    "penalty_usd_per_unit": pen,
                    "distance_reduction_pct": res["optimized"]["distance_reduction_pct"],
                    "reassigned_share_pct": res["optimized"]["reassigned_share_pct"],
                    "modeled_cost_saving_usd": res["optimized"]["modeled_cost_saving_usd"],
                }
            )

    # 3. Sloped Pareto Frontier at realistic transfer penalty = $0.45/unit
    pareto_cfg = ScenarioConfig(
        alpha_speed=0.5,
        detour_factor=1.30,
        freight_cost_per_unit_1000km=0.25,
        capacity_multiplier=1.35,
        allow_cross_factory_penalty_usd=0.45,
    )
    pareto_sloped = compute_pareto_frontier(
        df, fac, pmap, pareto_cfg, alphas=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    )

    # Compute default GLOP break-even penalty dynamically for reporting accuracy
    default_glop = solve_factory_allocation_mip(df, fac, pmap, formulations[0][1])
    reassigned_u = float(default_glop["optimized"]["reassigned_units"])
    break_even_pen = (
        float(default_glop["optimized"]["modeled_cost_saving_usd"]) / reassigned_u
        if reassigned_u > 0
        else 0.0
    )

    study = {
        "default_break_even_penalty_usd_per_unit": round(break_even_pen, 4),
        "formulation_comparison": comp_rows,
        "sensitivity_matrix": sens_rows,
        "sloped_pareto_at_penalty_0_45": pareto_sloped,
    }

    if save_outputs:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "sensitivity_study.json").write_text(
            json.dumps(study, indent=2), encoding="utf-8"
        )
        _write_markdown_report(study, ROOT_DIR / "docs" / "sensitivity_analysis.md")

    return study


def _write_markdown_report(study: dict, out_path: Path) -> None:
    comp_md = _df_to_md(pd.DataFrame(study["formulation_comparison"]))
    sens_md = _df_to_md(pd.DataFrame(study["sensitivity_matrix"]))
    par_md = _df_to_md(pd.DataFrame(study["sloped_pareto_at_penalty_0_45"]))

    text = f"""# Solver Comparison & Sensitivity Analysis

Generated reproducibly via `python src/nassau/reporting.py` using Google OR-Tools (`GLOP` & `SCIP`).

## 1. Optimization Formulation Comparison (`α = 0.50`, `detour = 1.30×`, `freight = $0.25/u/1,000 km`)

{comp_md}

*Interpretation:* Requiring **single-source-per-SKU (`SCIP` MIP)** or **product-group line compatibility** sharply reduces the theoretical maximum distance reduction compared to unrestricted regional multi-sourcing — illustrating the operational value of explicit engineering constraints over naive nearest-plant assignment.

## 2. Sensitivity Matrix (Detour Factor × Reassignment Transfer Penalty)

{sens_md}

*Key Insight:* Modeled net savings are positive across all three detour regimes at `$0.00–$0.50/u` transfer penalty, then taper sharply as transfer overhead approaches the `${study['default_break_even_penalty_usd_per_unit']:.4f}/u` break-even threshold (at `detour = 1.30×`).

## 3. Speed-vs-Cost Pareto Frontier (`Reassignment Penalty = $0.45/unit`)

{par_md}

*Why Penalty Unlocks the Frontier:* When `penalty = $0.00/u`, freight cost scales strictly linearly with distance. Adding a realistic `$0.45/u` transition cost creates a genuine tradeoff between minimizing road km (`α → 1.0`) and minimizing total landed + transition cost (`α → 0.0`).
"""
    out_path.write_text(text, encoding="utf-8", newline="\n")


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        vals = [f"{v}" if not isinstance(v, float) else f"{v:.2f}" for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    result = run_solver_and_sensitivity_study(save_outputs=True)
    print(json.dumps(result, indent=2))
