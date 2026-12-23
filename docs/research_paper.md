# Factory Reallocation & Shipping Optimization Decision-Support System for Nassau Candy Distributor

**Technical Research Paper & Methodology Report**  
**Domain:** Private-Sector Supply Chain Analytics · Machine Learning · Mixed-Integer Optimization  

---

## 1. Business Problem & Objectives
Nassau Candy Distributor fulfills confection orders across North America from five static manufacturing sites (*Lot's O' Nuts*, *Wicked Choccy's*, *Sugar Shack*, *Secret Factory*, *The Other Factory*). Static SKU-to-plant assignments can lengthen haul distances and elevate freight spend, yet reassigning production introduces line-compatibility, capacity, and transition-cost risks.

**Objectives:**
1. Audit and validate historical order data (`Nassau Candy Distributor.csv`).
2. Test empirically whether lead time varies with factory, product, region, or distance.
3. Benchmark leakage-free ML models predicting shipping lead time using strictly point-in-time features.
4. Implement genuine mathematical optimization (Google OR-Tools `GLOP`/`SCIP`) balancing modeled road distance and landed cost under explicit constraints.
5. Deliver an interactive, transparent Streamlit decision-support system exposing assumptions, risk, and evidence tiers.

## 2. Dataset & Forensic Data Quality Audit
- **Source:** `Nassau Candy Distributor.csv` (`10,194` rows, `18` columns, `5,111` base orders, `5,044` customers, `49` US states/DC + `10` Canadian provinces, `15` SKUs, `3` divisions).
- **Commercial Integrity:** Zero nulls; `Gross Profit = Sales − Cost` exact to `0.000000`; Total Sales `$141,783.63`, Cost `$48,340.83`, Gross Profit `$93,442.80` (`65.91%` margin), `38,654` units.
- **Critical Anomalies Identified & Remediated:**
  1. *Date Shift & Year Collapse:* `Order ID` embeds four years (`2021–2024`), but `Order Date` collapses them into `2024–2025` (`525/717` colliding dates). Raw `Ship Date` spans `2026–2030` (`raw lead time = 904–1,642` days). Inferring `K = 2,000` days from `Same Day` orders recovers exact operational lead times (`0–11` days, `mean = 3.9618d`, `std = 1.7441d`).
  2. *Product Name Whitespace Mismatch:* `'Wonka Bar -Scrumdiddlyumptious'` (`2,064` rows, `20.2%`, `#1` profit SKU) lacks a space after the hyphen; fixed by joining strictly on `Product ID` (`CHO-SCR-58000`).
  3. *Postal Codes:* `449` US rows lost leading zeros (restored via `.zfill(5)`); `200` Canadian 3-char FSAs preserved.
  4. *Duplicates & Schema Quirks:* `313` extra exact-duplicate rows (excl. `Row ID`) flagged; `OTH-FIZ-56000` prefix mismatch (`OTH` vs. `Sugar`) and 2 multi-city Canadian base orders documented.
  5. *Constant Unit Economics:* Unit price and unit cost are 100% constant per SKU across all orders, regions, and modes; no freight or capacity costs exist.

## 3. Exploratory Data Analysis & Statistical Findings
- **Profit Concentration:** Chocolate (`9,844` rows) represents `96.6%` of rows, `92.9%` of sales, and `95.1%` of profit. `Sugar Shack` spans 5 SKUs but only `33` rows total (`n = 3–10` per SKU). `Kazookles` (`96` rows) exhibits a severe `7.7%` margin outlier.
- **Seasonality:** Restored `2021–2024` order volume peaks in September (`1,399` rows), November (`1,474`), and December (`1,470`) — roughly `4–5×` February (`300`).
- **Causal Variance Decomposition (One-Way ANOVA η²):** `Ship Mode` alone explains **67.37%** (`F = 7,012.40`) of reconstructed lead-time variance; `current_factory` explains **0.13%**, `Region` **0.09%**, and `Product` **0.17%**. Great-circle distance (`Haversine`, with major-city overrides + Canada, `n = 10,194`) correlates at **`r = 0.00316`** (`p = 0.750`, Spearman `ρ = 0.00139`) with reconstructed lead time.
- **Structural Multi-Factory Evidence:** `1,718 / 1,718` (`100%`) multi-factory base orders share the **exact same `Ship Date`**, confirming recorded shipment dates reflect order-level carrier tier rather than physical factory-to-door transit.
- **Geospatial Demand-Zone Clustering:** Product clustering was intentionally rejected due to sparse SKUs (`n = 3–10`) and lack of transit differentiation. Demand-weighted geospatial `K-Means` clustering across states/provinces achieved best **`k = 4` (Silhouette = `0.4018`)** across `k ∈ [3, 8]`, broadly aligning with existing North American regional boundaries.

## 4. Predictive Modeling Methodology & Verified Results
- **Target:** Reconstructed `lead_time_days` (`orig_ship_date − orig_order_date`).
- **Features (Point-in-Time Only):** Categorical (`Ship Mode`, `Region`, `Division`, `current_factory`, `Product ID`, `Country/Region`) + Numeric (`Units`, `Sales`, `haversine_km`, `order_month`, `order_dow`, `order_is_weekend`, `is_holiday_peak`).
- **Excluded Leakage Columns:** `Ship Date`, `ship_date_raw`, `orig_ship_date`, `raw_lead_time_days`, `lead_time_days`, `Order ID`, `oid_year`.
- **Pipeline & Validation:** All `OneHotEncoder` and `StandardScaler` transformations fit strictly inside `scikit-learn` `Pipeline`/`ColumnTransformer` folds. Evaluated via 5-fold expanding-window `TimeSeriesSplit` **and** a strict chronological holdout (`2021–2023` train → `2024` test, `0` overlapping base orders).

| Model | CV RMSE (d) | CV R² | 2024 Holdout MAE (d) | 2024 Holdout RMSE (d) | 2024 Holdout R² |
|---|---:|---:|---:|---:|---:|
| **Ship-Mode Baseline** | **0.9999** | **0.6767** | **0.8221** | **1.0071** | **0.6800** |
| Linear Regression | 1.0074 | 0.6718 | 0.8288 | 1.0076 | 0.6797 |
| Gradient Boosting | 1.0079 | 0.6713 | 0.8341 | 1.0079 | 0.6795 |
| Random Forest | 1.0177 | 0.6650 | 0.8390 | 1.0152 | 0.6748 |

**Finding:** The 4-level `Ship-Mode Mean Baseline` slightly **outperforms** every ML model on both CV and chronological holdout, confirming that factory, product, region, and distance add no out-of-sample predictive signal to historical `Ship Date − Order Date`.

## 5. Mathematical Optimization Formulation & Default Scenario Results
Unlike score-ranking heuristics, we solve a genuine **Capacitated Facility-Product-Region Assignment** model via **Google OR-Tools** (`GLOP` for continuous regional multi-sourcing; `SCIP` for binary single-source-per-SKU MIP):

$$\min \; \alpha \cdot \frac{\sum d_{r,f} u_{p,r} x_{p,r,f}}{D_{\text{base}}} \;+\; (1 - \alpha) \cdot \frac{\sum (c^{\text{prod}}_p + c^{\text{ship}} d_{r,f} + c^{\text{pen}} \mathbf{1}_{f \neq f_0}) u_{p,r} x_{p,r,f}}{C_{\text{base}}}$$

Subject to demand satisfaction ($\sum_f x_{p,r,f} = 1$), factory capacity ($\sum_{p,r} u_{p,r} x_{p,r,f} \le \gamma \cdot \text{Cap}^{\text{base}}_f$), optional product-group compatibility, and optional binary single-sourcing. Default scenario (`GLOP`, `detour = 1.30×`, `freight = $0.25/unit/1,000 km`, `capacity cap = 1.35×`, `penalty = $0.00/u`):
- **Status:** `OPTIMAL`
- **Avg Modeled Road Distance:** `2,608.06 km/u` → **`1,273.34 km/u`** (`-51.18%`, `1,334.7 km/u` saved)
- **Modeled Freight Cost:** `$25,202.99` → **`$12,304.94`** (`$12,898.05` modeled saving; net profit `$68,239.81` → `$81,137.86`)
- **Reassigned Volume:** `21,382.7` units (`55.32%` of demand)
- **Note on Pareto Curve:** When `penalty = $0.00/u`, freight cost scales monotonically with road distance so all `α` converge; increasing `Reassignment Penalty` in the interactive dashboard reveals the sloped Speed-vs-Cost frontier.

## 6. Audited KPI Results (Default Scenario)
1. **Modeled Distance Reduction:** **`51.18%`** (`1,334.7 km/unit` saved — scenario proxy replacing unidentifiable causal lead-time reduction).
2. **Profit Impact Stability:** **`100.0%`** net-positive across `1,000` Monte Carlo scenarios (`P5 = $5,273.73`, `P50 = $11,430.30`, `P95 = $18,147.42`, **Break-Even Penalty = `$0.6032` per reassigned unit**).
3. **Scenario Confidence Score:** **`68.9 / 100`** (`39.9/40` Sample Support + `17.9/40` Observational Support + `11.2/20` Holdout Precision — explicitly penalized because reassigned lanes are extrapolated).
4. **Recommendation Coverage:** **`100.0%` SKUs (`15/15`)** and **`100.0%` volume**; **High-Evidence (`n ≥ 30` orders):** **`53.3%` SKUs (`8/15`)** representing **`99.6%` of total unit volume**.

## 7. Key Limitations & Positivity Warning
- Only `15 / 75` (`20%`) product–factory cells exist historically (`60 / 75 = 80%` structurally missing — violating the causal positivity assumption).
- Straight-line Haversine distance with a configurable detour factor (`1.30×` default) approximates road routing; production deployment should integrate OSRM/commercial routing matrices.
- True freight tariffs, factory-specific production costs, CapEx transfer costs, capacities, and OTIF metrics are absent from the source dataset.

## 8. References
1. Google OR-Tools Linear & Mixed-Integer Optimization Documentation — https://developers.google.com/optimization/lp
2. scikit-learn `TimeSeriesSplit` & `Pipeline` Documentation — https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
3. ASCM SCOR Digital Standard (SCOR DS) — https://www.ascm.org/corporate-transformation/standards-tools/scor-ds/
4. Open Source Routing Machine (OSRM) — http://project-osrm.org/
5. Positivity Violations in Observational Causal Inference — https://pmc.ncbi.nlm.nih.gov/
6. Streamlit Caching & Performance Architecture — https://docs.streamlit.io/develop/concepts/architecture/caching
