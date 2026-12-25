# Solver Comparison & Sensitivity Analysis

Generated reproducibly via `python src/nassau/reporting.py` using Google OR-Tools (`GLOP` & `SCIP`).

## 1. Optimization Formulation Comparison (`α = 0.50`, `detour = 1.30×`, `freight = $0.25/u/1,000 km`)

| formulation | solver | status | avg_road_km_per_unit | distance_reduction_pct | modeled_cost_saving_usd | reassigned_share_pct |
| --- | --- | --- | --- | --- | --- | --- |
| GLOP Multi-Source (Unrestricted) | GLOP | OPTIMAL | 1273.34 | 51.18 | 12898.05 | 54.53 |
| GLOP Multi-Source (Compatible Lines) | GLOP | OPTIMAL | 1358.66 | 47.91 | 12073.60 | 51.08 |
| SCIP Single-Source MIP (Unrestricted) | SCIP | OPTIMAL | 2506.91 | 3.88 | 977.44 | 59.71 |
| SCIP Single-Source MIP (Compatible Lines) | SCIP | OPTIMAL | 2507.46 | 3.86 | 972.13 | 57.51 |

*Interpretation:* Requiring **single-source-per-SKU (`SCIP` MIP)** or **product-group line compatibility** sharply reduces the theoretical maximum distance reduction compared to unrestricted regional multi-sourcing — illustrating the operational value of explicit engineering constraints over naive nearest-plant assignment.

## 2. Sensitivity Matrix (Detour Factor × Reassignment Transfer Penalty)

| detour_factor | penalty_usd_per_unit | distance_reduction_pct | reassigned_share_pct | modeled_cost_saving_usd |
| --- | --- | --- | --- | --- |
| 1.15 | 0.00 | 51.18 | 54.53 | 11409.81 |
| 1.15 | 0.25 | 51.11 | 51.09 | 6457.37 |
| 1.15 | 0.50 | 50.70 | 48.27 | 1973.62 |
| 1.15 | 0.75 | 50.58 | 47.79 | -2578.27 |
| 1.30 | 0.00 | 51.18 | 54.53 | 12898.05 |
| 1.30 | 0.25 | 51.11 | 51.09 | 7943.66 |
| 1.30 | 0.50 | 50.75 | 48.53 | 3410.71 |
| 1.30 | 0.75 | 50.58 | 47.80 | -1109.31 |
| 1.45 | 0.00 | 51.18 | 54.53 | 14386.29 |
| 1.45 | 0.25 | 51.11 | 51.09 | 9429.96 |
| 1.45 | 0.50 | 50.75 | 48.53 | 4886.52 |
| 1.45 | 0.75 | 50.59 | 47.85 | 351.86 |

*Key Insight:* Modeled net savings are positive across all three detour regimes at `$0.00–$0.50/u` transfer penalty, then taper sharply as transfer overhead approaches the `$0.6119/u` break-even threshold (at `detour = 1.30×`).

## 3. Speed-vs-Cost Pareto Frontier (`Reassignment Penalty = $0.45/unit`)

| alpha_speed | avg_road_km_per_unit | distance_reduction_pct | total_landed_cost | modeled_cost_saving_usd | reassigned_share_pct |
| --- | --- | --- | --- | --- | --- |
| 0.00 | 1348.03 | 48.31 | 68900.45 | 4643.37 | 43.31 |
| 0.20 | 1295.67 | 50.32 | 69044.99 | 4498.83 | 47.05 |
| 0.40 | 1286.22 | 50.68 | 69154.96 | 4388.86 | 48.20 |
| 0.60 | 1277.23 | 51.03 | 69442.65 | 4101.17 | 50.36 |
| 0.80 | 1274.90 | 51.12 | 69569.05 | 3974.77 | 51.21 |
| 1.00 | 1273.34 | 51.18 | 70130.78 | 3413.04 | 54.53 |

*Why Penalty Unlocks the Frontier:* When `penalty = $0.00/u`, freight cost scales strictly linearly with distance. Adding a realistic `$0.45/u` transition cost creates a genuine tradeoff between minimizing road km (`α → 1.0`) and minimizing total landed + transition cost (`α → 0.0`).
