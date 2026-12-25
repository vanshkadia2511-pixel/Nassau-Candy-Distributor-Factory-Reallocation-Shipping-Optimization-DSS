"""Genuine Mathematical Optimization (Google OR-Tools MIP/LP) for factory reallocation."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp

from nassau.config import MIN_SAMPLE_HIGH_CONFIDENCE, ScenarioConfig
from nassau.geo import compute_state_factory_distance_matrix, haversine_km
from nassau.modeling import ALL_FEATURES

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


def predict_lead_times_for_factory(
    df: pd.DataFrame,
    factory_coords: pd.DataFrame,
    model_pipeline: Any,
    target_factory: str,
) -> np.ndarray:
    """Predict expected shipping lead time if rows in df shipped from target_factory."""
    f_row = factory_coords.loc[factory_coords["factory"] == target_factory]
    if f_row.empty:
        raise ValueError(f"Unknown factory: {target_factory}")
    flat = float(f_row["latitude"].iloc[0])
    flon = float(f_row["longitude"].iloc[0])

    X_sim = df[ALL_FEATURES].copy()
    X_sim["current_factory"] = target_factory
    X_sim["haversine_km"] = haversine_km(
        flat,
        flon,
        df["dest_lat"].to_numpy(dtype=float),
        df["dest_lon"].to_numpy(dtype=float),
    )
    return np.asarray(model_pipeline.predict(X_sim), dtype=float)


def evaluate_optimization_lead_times(
    df: pd.DataFrame,
    opt_result: dict[str, Any],
    factory_coords: pd.DataFrame,
    model_pipeline: Any,
) -> dict[str, float]:
    """Compare unit-weighted ML-predicted lead time: current vs. recommended assignments."""
    if df.empty or opt_result.get("status") not in ("OPTIMAL", "FEASIBLE") or model_pipeline is None:
        return {
            "pred_lt_current_days": 0.0,
            "pred_lt_optimized_days": 0.0,
            "pred_lt_saved_days": 0.0,
            "pred_lt_reduction_pct": 0.0,
        }

    # Baseline ML prediction across all rows using actual current factory
    cur_preds = np.asarray(model_pipeline.predict(df[ALL_FEATURES]), dtype=float)
    weights = df["Units"].to_numpy(dtype=float)
    cur_mean = float(np.average(cur_preds, weights=weights)) if weights.sum() > 0 else 0.0

    # Precompute prediction per (Product ID, State/Province, recommended_factory)
    adf = pd.DataFrame(opt_result["assignments"])
    total_units = 0.0
    weighted_opt_lt = 0.0
    for rec_fac, grp in adf.groupby("recommended_factory"):
        sub_keys = grp[["Product ID", "State/Province", "units"]].copy()
        lane_rows = df.merge(sub_keys[["Product ID", "State/Province"]].drop_duplicates(), on=["Product ID", "State/Province"], how="inner")
        if lane_rows.empty:
            continue
        preds = predict_lead_times_for_factory(lane_rows, factory_coords, model_pipeline, str(rec_fac))
        lane_tmp = lane_rows[["Product ID", "State/Province", "Units"]].copy()
        lane_tmp["units_row"] = lane_tmp["Units"].to_numpy(dtype=float)
        lane_tmp["w_pred"] = preds * lane_tmp["units_row"]
        lane_agg = lane_tmp.groupby(["Product ID", "State/Province"], as_index=False).agg(
            w_pred=("w_pred", "sum"),
            tot_units=("units_row", "sum"),
        )
        lane_fallback = lane_tmp.assign(pred_lt=preds).groupby(["Product ID", "State/Province"], as_index=False)["pred_lt"].mean()
        lane_agg = lane_agg.merge(lane_fallback.rename(columns={"pred_lt": "mean_pred"}), on=["Product ID", "State/Province"], how="left")
        lane_agg["pred_lt"] = np.where(
            lane_agg["tot_units"] > 0,
            lane_agg["w_pred"] / lane_agg["tot_units"],
            lane_agg["mean_pred"],
        )
        merged = sub_keys.merge(lane_agg[["Product ID", "State/Province", "pred_lt"]], on=["Product ID", "State/Province"], how="left")
        merged["pred_lt"] = merged["pred_lt"].fillna(cur_mean)
        weighted_opt_lt += float((merged["units"] * merged["pred_lt"]).sum())
        total_units += float(merged["units"].sum())

    opt_mean = weighted_opt_lt / total_units if total_units > 0 else cur_mean
    saved = cur_mean - opt_mean
    red_pct = (saved / cur_mean * 100.0) if cur_mean > 1e-9 else 0.0
    return {
        "pred_lt_current_days": _clean_zero(cur_mean, 4),
        "pred_lt_optimized_days": _clean_zero(opt_mean, 4),
        "pred_lt_saved_days": _clean_zero(saved, 4),
        "pred_lt_reduction_pct": _clean_zero(red_pct, 2),
    }


def simulate_single_product_reassignment(
    df: pd.DataFrame,
    factory_coords: pd.DataFrame,
    product_id: str,
    config: ScenarioConfig,
    model_pipeline: Any = None,
    full_sku_order_count: int | None = None,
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
    sku_orders = int(full_sku_order_count) if full_sku_order_count is not None else int(len(sub))
    state_units = sub.groupby("State/Province")["Units"].sum().to_dict()
    rate = config.freight_cost_per_unit_1000km / 1000.0

    cur_unit_km = sum(
        float(state_units[r["State/Province"]]) * float(r["est_road_km"])
        for _, r in dist_mat[dist_mat["factory"] == cur_factory].iterrows()
    )
    cur_freight = cur_unit_km * rate
    cur_pred_lt: float | None = None
    if model_pipeline is not None:
        cur_preds = predict_lead_times_for_factory(sub, factory_coords, model_pipeline, cur_factory)
        cur_pred_lt = float(np.average(cur_preds, weights=sub["Units"].to_numpy(dtype=float))) if total_units > 0 else float(cur_preds.mean())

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

        row: dict[str, Any] = {
            "factory": fac,
            "is_current": fac == cur_factory,
            "avg_road_km_per_unit": _clean_zero(unit_km / total_units, 1) if total_units else 0.0,
            "total_unit_road_km": _clean_zero(unit_km, 0),
            "distance_reduction_pct": _clean_zero(dist_red_pct, 2),
        }
        if model_pipeline is not None and cur_pred_lt is not None:
            fac_preds = predict_lead_times_for_factory(sub, factory_coords, model_pipeline, fac)
            fac_pred_lt = float(np.average(fac_preds, weights=sub["Units"].to_numpy(dtype=float))) if total_units > 0 else float(fac_preds.mean())
            lt_delta = cur_pred_lt - fac_pred_lt
            row["pred_lead_time_days"] = _clean_zero(fac_pred_lt, 3)
            row["pred_lt_reduction_days"] = _clean_zero(lt_delta, 4)
            row["pred_lt_reduction_pct"] = _clean_zero((lt_delta / cur_pred_lt * 100.0) if cur_pred_lt > 1e-9 else 0.0, 2)

        row.update(
            {
                "modeled_freight_usd": _clean_zero(freight + penalty, 2),
                "net_cost_saving_usd": _clean_zero(net_saving, 2),
                "break_even_transfer_usd_per_unit": _clean_zero(
                    max(0.0, (cur_freight - freight) / total_units), 4
                )
                if fac != cur_factory and total_units > 0
                else 0.0,
                "risk_level": (
                    "Low (Observed)"
                    if fac == cur_factory
                    else ("High (Sparse SKU)" if sku_orders < MIN_SAMPLE_HIGH_CONFIDENCE else "Medium (Extrapolated)")
                ),
                "evidence_status": "Observed (Historical)" if fac == cur_factory else "Extrapolated (0 Obs)",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("avg_road_km_per_unit")


def build_top_n_recommendations(
    df_all: pd.DataFrame,
    opt_result: dict[str, Any],
    factory_coords: pd.DataFrame,
    config: ScenarioConfig,
    model_pipeline: Any = None,
    top_n: int = 10,
    df_lanes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Rank reassigned factory options by lead-time/distance gain, risk reduction, and profit impact."""
    if opt_result.get("status") not in ("OPTIMAL", "FEASIBLE"):
        return pd.DataFrame()
    adf = pd.DataFrame(opt_result["assignments"])
    re_only = adf[adf["reassigned"]].copy()
    if re_only.empty:
        return pd.DataFrame()

    lane_source = df_lanes if df_lanes is not None else df_all

    sku_stats = (
        df_all.groupby("Product ID", as_index=False)
        .agg(
            sku_orders=("Row ID", "count"),
            sku_sales=("Sales", "sum"),
            sku_gp=("Gross Profit", "sum"),
        )
    )
    sku_stats["gross_margin_pct"] = np.where(
        sku_stats["sku_sales"] > 0, sku_stats["sku_gp"] / sku_stats["sku_sales"] * 100.0, 0.0
    )

    re_only = re_only.merge(sku_stats[["Product ID", "sku_orders", "gross_margin_pct"]], on="Product ID", how="left")
    re_only["dist_reduction_pct"] = np.where(
        re_only["current_road_km"] > 0,
        (re_only["current_road_km"] - re_only["recommended_road_km"]) / re_only["current_road_km"] * 100.0,
        0.0,
    )

    # Optional ML predicted lead-time delta per reassigned lane (vectorized per factory)
    if model_pipeline is not None:
        def _lane_weighted_lt_by_factory(factory_col: str, out_col: str) -> pd.DataFrame:
            chunks: list[pd.DataFrame] = []
            for fac_name, grp in re_only.groupby(factory_col):
                keys = grp[["Product ID", "State/Province"]].drop_duplicates()
                lane_rows = lane_source.merge(keys, on=["Product ID", "State/Province"], how="inner")
                if lane_rows.empty:
                    continue
                preds = predict_lead_times_for_factory(lane_rows, factory_coords, model_pipeline, str(fac_name))
                tmp = lane_rows[["Product ID", "State/Province", "Units"]].copy()
                tmp["units_row"] = tmp["Units"].to_numpy(dtype=float)
                tmp["w_pred"] = preds * tmp["units_row"]
                tmp["pred_lt"] = preds
                agg = tmp.groupby(["Product ID", "State/Province"], as_index=False).agg(
                    w_pred=("w_pred", "sum"),
                    tot_units=("units_row", "sum"),
                    mean_pred=("pred_lt", "mean"),
                )
                agg[out_col] = np.where(agg["tot_units"] > 0, agg["w_pred"] / agg["tot_units"], agg["mean_pred"])
                agg[factory_col] = fac_name
                chunks.append(agg[["Product ID", "State/Province", factory_col, out_col]])
            if not chunks:
                return pd.DataFrame(columns=["Product ID", "State/Province", factory_col, out_col])
            return pd.concat(chunks, ignore_index=True)

        cur_lt_df = _lane_weighted_lt_by_factory("current_factory", "pred_lt_current_d")
        rec_lt_df = _lane_weighted_lt_by_factory("recommended_factory", "pred_lt_recommended_d")
        re_only = re_only.merge(cur_lt_df, on=["Product ID", "State/Province", "current_factory"], how="left")
        re_only = re_only.merge(rec_lt_df, on=["Product ID", "State/Province", "recommended_factory"], how="left")
        re_only["pred_lt_reduction_pct"] = np.where(
            re_only["pred_lt_current_d"].notna() & (re_only["pred_lt_current_d"] > 1e-9),
            (re_only["pred_lt_current_d"] - re_only["pred_lt_recommended_d"]) / re_only["pred_lt_current_d"] * 100.0,
            0.0,
        ).round(2)
        re_only["pred_lt_current_d"] = re_only["pred_lt_current_d"].round(3)
        re_only["pred_lt_recommended_d"] = re_only["pred_lt_recommended_d"].round(3)

    # Risk score (0-1, higher = safer / lower risk): sample depth + healthy gross margin + positive saving
    re_only["sample_score"] = re_only["sku_orders"].map(lambda n: min(1.0, float(n) / MIN_SAMPLE_HIGH_CONFIDENCE))
    re_only["margin_score"] = np.clip(re_only["gross_margin_pct"] / 65.0, 0.0, 1.0)
    re_only["positive_saving_score"] = np.where(re_only["freight_saved_usd"] > 0, 1.0, 0.0)
    re_only["risk_safety_score"] = (
        0.50 * re_only["sample_score"]
        + 0.25 * re_only["margin_score"]
        + 0.25 * re_only["positive_saving_score"]
    )

    def _norm01(s: pd.Series) -> pd.Series:
        lo, hi = float(s.min()), float(s.max())
        return (s - lo) / (hi - lo) if hi - lo > 1e-12 else pd.Series(0.5, index=s.index)

    alpha = float(np.clip(config.alpha_speed, 0.0, 1.0))
    w_speed = 0.50 * alpha + 0.15
    w_profit = 0.50 * (1.0 - alpha) + 0.15
    w_risk = 0.20

    re_only["composite_score"] = (
        (w_speed * _norm01(re_only["dist_reduction_pct"])
         + w_profit * _norm01(re_only["freight_saved_usd"])
         + w_risk * re_only["risk_safety_score"]) * 100.0
    ).round(1)

    re_only["risk_tier"] = np.where(
        re_only["sku_orders"] < MIN_SAMPLE_HIGH_CONFIDENCE,
        "High Risk (Sparse SKU)",
        np.where(
            re_only["freight_saved_usd"] <= 0,
            "High Risk (Negative Saving)",
            np.where(
                re_only["gross_margin_pct"] < 20.0,
                "High Risk (Low Margin SKU)",
                "Medium Risk (Extrapolated)",
            ),
        ),
    )

    ranked = re_only.sort_values(["composite_score", "freight_saved_usd"], ascending=[False, False]).head(top_n).copy()
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked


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
