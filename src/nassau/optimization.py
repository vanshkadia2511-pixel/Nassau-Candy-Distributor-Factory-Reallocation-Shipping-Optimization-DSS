"""Genuine Mathematical Optimization (Google OR-Tools MIP/LP) for factory reallocation."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp

from nassau.config import ScenarioConfig
from nassau.geo import compute_state_factory_distance_matrix

logger = logging.getLogger(__name__)

_STATUS_MAP = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
}


def _clean_zero(val: float, digits: int = 2) -> float:
    """Round and eliminate negative-zero floating-point display artifacts (-0.0)."""
    r = round(float(val), digits)
    return 0.0 if abs(r) < 1e-12 else r


def _build_demand_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate orders to (Product ID, State/Province) demand lanes."""
    return (
        df.groupby(
            [
                "Product ID",
                "canonical_product_name",
                "Division",
                "compatibility_group",
                "current_factory",
                "State/Province",
                "Region",
            ],
            as_index=False,
        )
        .agg(
            units=("Units", "sum"),
            sales=("Sales", "sum"),
            prod_cost=("Cost", "sum"),
            gross_profit=("Gross Profit", "sum"),
            orders=("Row ID", "count"),
            unit_cost=("unit_cost", "first"),
            unit_price=("unit_price", "first"),
            current_road_km=("est_road_km", "mean"),
        )
    )


def _factory_allowed_groups(product_map: pd.DataFrame) -> dict[str, set[str]]:
    """Map each factory to the compatibility groups it currently manufactures."""
    return (
        product_map.groupby("current_factory")["compatibility_group"]
        .apply(lambda s: set(s.tolist()))
        .to_dict()
    )


def _create_solver(single_source: bool) -> tuple[pywraplp.Solver, str]:
    """Instantiate OR-Tools solver backend (SCIP for binary MIP, GLOP for LP)."""
    solver_id = "SCIP" if single_source else "GLOP"
    solver = pywraplp.Solver.CreateSolver(solver_id)
    if solver is None:
        solver_id = "CBC" if single_source else "CLP"
        solver = pywraplp.Solver.CreateSolver(solver_id)
    if solver is None:
        raise RuntimeError("No OR-Tools LP/MIP solver backend available.")
    return solver, solver_id


def _eligible_factories(
    factories: list[str],
    compatibility_group: str,
    current_factory: str,
    allowed_groups: dict[str, set[str]],
    enforce_compatibility: bool,
) -> list[str]:
    """Return factories allowed to manufacture the given product compatibility group."""
    if not enforce_compatibility:
        return factories
    eligible = [f for f in factories if compatibility_group in allowed_groups.get(f, set())]
    return eligible if eligible else [current_factory]


def _solve_single_source_mip(
    solver: pywraplp.Solver,
    demand: pd.DataFrame,
    factories: list[str],
    allowed_groups: dict[str, set[str]],
    d_lookup: dict[tuple[str, str], float],
    max_cap: dict[str, float],
    norm_km: float,
    norm_cost: float,
    config: ScenarioConfig,
) -> tuple[str, list[dict[str, Any]]]:
    """Solve binary single-factory-per-SKU assignment (y[p, f] in {0, 1})."""
    alpha = float(np.clip(config.alpha_speed, 0.0, 1.0))
    rate = config.freight_cost_per_unit_1000km / 1000.0
    transfer_pen = config.allow_cross_factory_penalty_usd

    skus = demand.groupby(
        ["Product ID", "canonical_product_name", "compatibility_group", "current_factory"],
        as_index=False,
    ).agg(units=("units", "sum"), prod_cost=("prod_cost", "sum"))

    y: dict[tuple[str, str], Any] = {}
    obj_terms = []

    for _, sku in skus.iterrows():
        pid = sku["Product ID"]
        cur_f = sku["current_factory"]
        sku_lanes = demand[demand["Product ID"] == pid]
        elig = _eligible_factories(
            factories, sku["compatibility_group"], cur_f, allowed_groups, config.enforce_compatibility
        )
        for f in elig:
            var = solver.BoolVar(f"y_{pid}_{f}")
            y[(pid, f)] = var
            lane_unit_km = sum(
                float(lr["units"]) * d_lookup[(lr["State/Province"], f)]
                for _, lr in sku_lanes.iterrows()
            )
            freight = lane_unit_km * rate
            penalty = float(sku["units"]) * transfer_pen if f != cur_f else 0.0
            landed_cost = float(sku["prod_cost"]) + freight + penalty
            tie_break = 1e-9 if f != cur_f else 0.0
            coeff = alpha * (lane_unit_km / norm_km) + (1.0 - alpha) * (landed_cost / norm_cost) + tie_break
            obj_terms.append(coeff * var)

        solver.Add(sum(y[(pid, f)] for f in elig) == 1)

    for f in factories:
        cap_terms = [float(sku["units"]) * y[(sku["Product ID"], f)] for _, sku in skus.iterrows() if (sku["Product ID"], f) in y]
        if cap_terms:
            solver.Add(sum(cap_terms) <= max_cap[f])

    solver.Minimize(solver.Sum(obj_terms))
    status_str = _STATUS_MAP.get(solver.Solve(), "OTHER")
    if status_str not in ("OPTIMAL", "FEASIBLE"):
        return status_str, []

    records: list[dict[str, Any]] = []
    for _, lr in demand.iterrows():
        pid = lr["Product ID"]
        st = lr["State/Province"]
        cur_f = lr["current_factory"]
        chosen_f = next(
            (f for f in factories if (pid, f) in y and y[(pid, f)].solution_value() > 0.5),
            cur_f,
        )
        u = float(lr["units"])
        cur_km = d_lookup[(st, cur_f)]
        opt_km = d_lookup[(st, chosen_f)]
        pen = u * transfer_pen if chosen_f != cur_f else 0.0
        freight_cur = u * cur_km * rate
        freight_opt = u * opt_km * rate
        records.append(
            {
                "Product ID": pid,
                "product_name": lr["canonical_product_name"],
                "Division": lr["Division"],
                "State/Province": st,
                "Region": lr["Region"],
                "current_factory": cur_f,
                "recommended_factory": chosen_f,
                "reassigned": chosen_f != cur_f,
                "units": u,
                "orders": int(lr["orders"]),
                "sales": float(lr["sales"]),
                "prod_cost": float(lr["prod_cost"]),
                "current_road_km": cur_km,
                "recommended_road_km": opt_km,
                "km_saved_unit": u * (cur_km - opt_km),
                "freight_saved_usd": freight_cur - freight_opt - pen,
                "recommended_freight_usd": freight_opt + pen,
            }
        )
    return status_str, records


def _solve_multi_source_lp(
    solver: pywraplp.Solver,
    demand: pd.DataFrame,
    factories: list[str],
    allowed_groups: dict[str, set[str]],
    d_lookup: dict[tuple[str, str], float],
    max_cap: dict[str, float],
    norm_km: float,
    norm_cost: float,
    config: ScenarioConfig,
) -> tuple[str, list[dict[str, Any]]]:
    """Solve continuous regional multi-sourcing assignment (x[lane, f] in [0, 1])."""
    alpha = float(np.clip(config.alpha_speed, 0.0, 1.0))
    rate = config.freight_cost_per_unit_1000km / 1000.0
    transfer_pen = config.allow_cross_factory_penalty_usd

    x: dict[tuple[int, str], Any] = {}
    obj_terms = []
    demand_rows = list(demand.to_dict(orient="records"))

    for i, lr in enumerate(demand_rows):
        cur_f = lr["current_factory"]
        st = lr["State/Province"]
        u = float(lr["units"])
        pc = float(lr["prod_cost"])
        elig = _eligible_factories(
            factories, lr["compatibility_group"], cur_f, allowed_groups, config.enforce_compatibility
        )
        for f in elig:
            var = solver.NumVar(0.0, 1.0, f"x_{i}_{f}")
            x[(i, f)] = var
            ukm = u * d_lookup[(st, f)]
            freight = ukm * rate
            penalty = u * transfer_pen if f != cur_f else 0.0
            landed = pc + freight + penalty
            # Tiny tie-breaker prevents pointless churn when freight & penalty are zero
            tie_break = 1e-9 if f != cur_f else 0.0
            coeff = alpha * (ukm / norm_km) + (1.0 - alpha) * (landed / norm_cost) + tie_break
            obj_terms.append(coeff * var)

        solver.Add(sum(x[(i, f)] for f in elig) == 1.0)

    for f in factories:
        cap_terms = [float(demand_rows[i]["units"]) * x[(i, f)] for i in range(len(demand_rows)) if (i, f) in x]
        if cap_terms:
            solver.Add(sum(cap_terms) <= max_cap[f])

    solver.Minimize(solver.Sum(obj_terms))
    status_str = _STATUS_MAP.get(solver.Solve(), "OTHER")
    if status_str not in ("OPTIMAL", "FEASIBLE"):
        return status_str, []

    records: list[dict[str, Any]] = []
    for i, lr in enumerate(demand_rows):
        cur_f = lr["current_factory"]
        st = lr["State/Province"]
        cur_km = d_lookup[(st, cur_f)]
        u_total = float(lr["units"])
        for f in factories:
            if (i, f) in x:
                share = float(x[(i, f)].solution_value())
                if share > 1e-6:
                    u = u_total * share
                    opt_km = d_lookup[(st, f)]
                    pen = u * transfer_pen if f != cur_f else 0.0
                    freight_cur = u * cur_km * rate
                    freight_opt = u * opt_km * rate
                    records.append(
                        {
                            "Product ID": lr["Product ID"],
                            "product_name": lr["canonical_product_name"],
                            "Division": lr["Division"],
                            "State/Province": st,
                            "Region": lr["Region"],
                            "current_factory": cur_f,
                            "recommended_factory": f,
                            "reassigned": f != cur_f,
                            "units": round(u, 2),
                            "orders": int(lr["orders"]),
                            "sales": float(lr["sales"]) * share,
                            "prod_cost": float(lr["prod_cost"]) * share,
                            "current_road_km": cur_km,
                            "recommended_road_km": opt_km,
                            "km_saved_unit": u * (cur_km - opt_km),
                            "freight_saved_usd": freight_cur - freight_opt - pen,
                            "recommended_freight_usd": freight_opt + pen,
                        }
                    )
    return status_str, records


def _summarize_solution(
    records: list[dict[str, Any]],
    baseline: dict[str, Any],
    factories: list[str],
    max_cap: dict[str, float],
    status_str: str,
    solver_id: str,
    obj_val: float,
    alpha: float,
) -> dict[str, Any]:
    """Package lane assignments into KPI summary and factory utilization dict."""
    adf = pd.DataFrame(records)
    opt_unit_km = float((adf["units"] * adf["recommended_road_km"]).sum())
    opt_freight = float(adf["recommended_freight_usd"].sum())
    opt_landed = baseline["total_prod_cost"] + opt_freight
    reassigned_units = float(adf.loc[adf["reassigned"], "units"].sum())
    total_units = float(adf["units"].sum())

    fac_load_opt = adf.groupby("recommended_factory")["units"].sum().to_dict()
    utilization = {
        f: {
            "baseline_units": int(baseline["factory_load_units"].get(f, 0)),
            "optimized_units": _clean_zero(fac_load_opt.get(f, 0.0), 1),
            "capacity_units": _clean_zero(max_cap[f], 1),
            "utilization_pct": _clean_zero(float(fac_load_opt.get(f, 0.0)) / max_cap[f] * 100, 1)
            if max_cap[f] > 0
            else 0.0,
        }
        for f in factories
    }
    km_red_pct = (
        (baseline["total_unit_road_km"] - opt_unit_km) / baseline["total_unit_road_km"] * 100
        if baseline["total_unit_road_km"] > 0
        else 0.0
    )
    return {
        "status": status_str,
        "solver": solver_id,
        "objective_value": round(float(obj_val), 6),
        "alpha_speed": alpha,
        "baseline": baseline,
        "optimized": {
            "total_unit_road_km": _clean_zero(opt_unit_km, 1),
            "avg_road_km_per_unit": _clean_zero(opt_unit_km / total_units, 2) if total_units else 0.0,
            "total_freight_cost": _clean_zero(opt_freight, 2),
            "total_landed_cost": _clean_zero(opt_landed, 2),
            "modeled_net_profit": _clean_zero(baseline["total_sales"] - opt_landed, 2),
            "reassigned_units": _clean_zero(reassigned_units, 1),
            "reassigned_share_pct": _clean_zero(reassigned_units / total_units * 100, 2) if total_units else 0.0,
            "distance_reduction_pct": _clean_zero(km_red_pct, 2),
            "modeled_cost_saving_usd": _clean_zero(baseline["total_freight_cost"] - opt_freight, 2),
        },
        "factory_utilization": utilization,
        "assignments": adf.to_dict(orient="records"),
    }


def evaluate_baseline_network(
    df: pd.DataFrame,
    factory_coords: pd.DataFrame,
    config: ScenarioConfig,
) -> dict[str, Any]:
    """Evaluate the current static product-to-factory network under config assumptions."""
    demand = _build_demand_table(df)
    dist_mat = compute_state_factory_distance_matrix(
        df, factory_coords, detour_factor=config.detour_factor
    )
    cur = demand.merge(
        dist_mat[["State/Province", "factory", "haversine_km", "est_road_km"]],
        left_on=["State/Province", "current_factory"],
        right_on=["State/Province", "factory"],
        how="left",
    )
    cur["freight_cost"] = cur["units"] * (cur["est_road_km"] / 1000.0) * config.freight_cost_per_unit_1000km
    cur["total_landed_cost"] = cur["prod_cost"] + cur["freight_cost"]
    cur["unit_road_km"] = cur["units"] * cur["est_road_km"]

    total_units = float(cur["units"].sum())
    total_unit_km = float(cur["unit_road_km"].sum())
    total_freight = float(cur["freight_cost"].sum())
    total_prod_cost = float(cur["prod_cost"].sum())
    total_sales = float(cur["sales"].sum())
    total_landed_cost = total_prod_cost + total_freight
    factory_load = cur.groupby("current_factory")["units"].sum().to_dict()

    return {
        "total_units": int(total_units),
        "total_sales": round(total_sales, 2),
        "total_prod_cost": round(total_prod_cost, 2),
        "total_freight_cost": round(total_freight, 2),
        "total_landed_cost": round(total_landed_cost, 2),
        "modeled_net_profit": round(total_sales - total_landed_cost, 2),
        "total_unit_road_km": round(total_unit_km, 1),
        "avg_road_km_per_unit": round(total_unit_km / total_units, 2) if total_units else 0.0,
        "factory_load_units": {k: int(v) for k, v in factory_load.items()},
    }


def solve_factory_allocation_mip(
    df: pd.DataFrame,
    factory_coords: pd.DataFrame,
    product_map: pd.DataFrame,
    config: ScenarioConfig,
) -> dict[str, Any]:
    """Solve Capacitated Facility-Product-Region Assignment using Google OR-Tools."""
    if df.empty:
        return {"status": "EMPTY_DATA", "assignments": [], "summary": {}}

    demand = _build_demand_table(df)
    dist_mat = compute_state_factory_distance_matrix(
        df, factory_coords, detour_factor=config.detour_factor
    )
    factories = sorted(factory_coords["factory"].unique().tolist())
    allowed_groups = _factory_allowed_groups(product_map)
    d_lookup = {
        (r["State/Province"], r["factory"]): float(r["est_road_km"])
        for _, r in dist_mat.iterrows()
    }

    baseline = evaluate_baseline_network(df, factory_coords, config)
    norm_km = max(baseline["total_unit_road_km"], 1.0)
    norm_cost = max(baseline["total_landed_cost"], 1.0)

    cur_load_all = demand.groupby("current_factory")["units"].sum().to_dict()
    max_cap = {f: float(cur_load_all.get(f, 0.0)) * config.capacity_multiplier for f in factories}
    total_demand_units = float(demand["units"].sum())
    if sum(max_cap.values()) < total_demand_units:
        return {
            "status": "INFEASIBLE_CAPACITY",
            "message": f"Total capacity ({sum(max_cap.values()):,.0f}) < demand ({total_demand_units:,.0f}).",
            "baseline": baseline,
            "assignments": [],
        }

    solver, solver_id = _create_solver(config.single_source_per_sku)
    solve_fn = _solve_single_source_mip if config.single_source_per_sku else _solve_multi_source_lp
    status_str, records = solve_fn(
        solver, demand, factories, allowed_groups, d_lookup, max_cap, norm_km, norm_cost, config
    )
    if status_str not in ("OPTIMAL", "FEASIBLE"):
        return {"status": status_str, "baseline": baseline, "assignments": []}

    return _summarize_solution(
        records,
        baseline,
        factories,
        max_cap,
        status_str,
        solver_id,
        float(solver.Objective().Value()),
        float(np.clip(config.alpha_speed, 0.0, 1.0)),
    )


def compute_pareto_frontier(
    df: pd.DataFrame,
    factory_coords: pd.DataFrame,
    product_map: pd.DataFrame,
    base_config: ScenarioConfig,
    alphas: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Sweep capacity/penalty tradeoff across alpha_speed values to trace the Pareto curve."""
    if alphas is None:
        alphas = [round(x * 0.2, 2) for x in range(6)]
    points = []
    for a in alphas:
        cfg = ScenarioConfig(
            alpha_speed=a,
            detour_factor=base_config.detour_factor,
            freight_cost_per_unit_1000km=base_config.freight_cost_per_unit_1000km,
            capacity_multiplier=base_config.capacity_multiplier,
            enforce_compatibility=base_config.enforce_compatibility,
            single_source_per_sku=base_config.single_source_per_sku,
            allow_cross_factory_penalty_usd=base_config.allow_cross_factory_penalty_usd,
        )
        res = solve_factory_allocation_mip(df, factory_coords, product_map, cfg)
        if res["status"] in ("OPTIMAL", "FEASIBLE"):
            points.append(
                {
                    "alpha_speed": a,
                    "avg_road_km_per_unit": res["optimized"]["avg_road_km_per_unit"],
                    "distance_reduction_pct": res["optimized"]["distance_reduction_pct"],
                    "total_landed_cost": res["optimized"]["total_landed_cost"],
                    "modeled_cost_saving_usd": res["optimized"]["modeled_cost_saving_usd"],
                    "reassigned_share_pct": res["optimized"]["reassigned_share_pct"],
                }
            )
    return points


def simulate_single_product_reassignment(
    df: pd.DataFrame,
    factory_coords: pd.DataFrame,
    product_id: str,
    config: ScenarioConfig,
) -> pd.DataFrame:
    """Compare keeping one Product ID at its current factory vs. moving it to every other factory."""
    sub = df[df["Product ID"] == product_id]
    if sub.empty:
        return pd.DataFrame()

    dist_mat = compute_state_factory_distance_matrix(
        sub, factory_coords, detour_factor=config.detour_factor
    )
    cur_factory = str(sub["current_factory"].iloc[0])
    total_units = float(sub["Units"].sum())
    state_units = sub.groupby("State/Province")["Units"].sum().to_dict()
    rate = config.freight_cost_per_unit_1000km / 1000.0

    cur_unit_km = sum(
        float(state_units[r["State/Province"]]) * float(r["est_road_km"])
        for _, r in dist_mat[dist_mat["factory"] == cur_factory].iterrows()
    )
    cur_freight = cur_unit_km * rate

    rows = []
    for fac in sorted(factory_coords["factory"].unique().tolist()):
        f_dist = dist_mat[dist_mat["factory"] == fac]
        unit_km = sum(
            float(state_units[r["State/Province"]]) * float(r["est_road_km"])
            for _, r in f_dist.iterrows()
        )
        freight = unit_km * rate
        penalty = total_units * config.allow_cross_factory_penalty_usd if fac != cur_factory else 0.0
        net_saving = cur_freight - freight - penalty
        dist_red_pct = (cur_unit_km - unit_km) / cur_unit_km * 100 if cur_unit_km > 0 else 0.0
        rows.append(
            {
                "factory": fac,
                "is_current": fac == cur_factory,
                "avg_road_km_per_unit": _clean_zero(unit_km / total_units, 1) if total_units else 0.0,
                "total_unit_road_km": _clean_zero(unit_km, 0),
                "distance_reduction_pct": _clean_zero(dist_red_pct, 2),
                "modeled_freight_usd": _clean_zero(freight + penalty, 2),
                "net_cost_saving_usd": _clean_zero(net_saving, 2),
                "break_even_transfer_usd_per_unit": _clean_zero(
                    max(0.0, (cur_freight - freight) / total_units), 4
                )
                if fac != cur_factory and total_units > 0
                else 0.0,
                "evidence_status": "Observed (Historical)" if fac == cur_factory else "Extrapolated (0 Obs)",
            }
        )
    return pd.DataFrame(rows).sort_values("avg_road_km_per_unit")


def run_monte_carlo_profit_stability(
    baseline_unit_km: float,
    optimized_unit_km: float,
    reassigned_units: float,
    base_config: ScenarioConfig,
    n_sims: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Stress-test net financial impact across uncertain unobserved cost parameters."""
    rng = np.random.default_rng(seed)
    km_saved = baseline_unit_km - optimized_unit_km
    if reassigned_units <= 0:
        return {
            "n_sims": n_sims,
            "prob_net_positive_pct": 100.0,
            "mean_net_impact_usd": 0.0,
            "p5_net_impact_usd": 0.0,
            "p50_net_impact_usd": 0.0,
            "p95_net_impact_usd": 0.0,
            "break_even_penalty_per_reassigned_unit": 0.0,
            "samples": [0.0],
        }

    base_rate = base_config.freight_cost_per_unit_1000km
    freight_rates = rng.triangular(base_rate * 0.5, base_rate, base_rate * 1.8, size=n_sims)
    detour_mult = np.clip(rng.normal(1.0, 0.08, size=n_sims), 0.85, 1.20)
    hi_pen = max(0.25, base_config.allow_cross_factory_penalty_usd * 2.0)
    penalties = rng.uniform(0.0, hi_pen, size=n_sims)

    gross_freight_saved = (km_saved * detour_mult / 1000.0) * freight_rates
    net_impact = gross_freight_saved - reassigned_units * penalties
    break_even_pen = (km_saved / 1000.0) * base_rate / reassigned_units

    return {
        "n_sims": n_sims,
        "prob_net_positive_pct": _clean_zero(float((net_impact > 0).mean() * 100), 1),
        "mean_net_impact_usd": _clean_zero(float(net_impact.mean()), 2),
        "p5_net_impact_usd": _clean_zero(float(np.quantile(net_impact, 0.05)), 2),
        "p50_net_impact_usd": _clean_zero(float(np.median(net_impact)), 2),
        "p95_net_impact_usd": _clean_zero(float(np.quantile(net_impact, 0.95)), 2),
        "break_even_penalty_per_reassigned_unit": _clean_zero(float(break_even_pen), 4),
        "samples": np.round(net_impact, 2).tolist(),
    }
