# Executive Summary — Nassau Candy Distributor

**Audience:** Operations, Supply Chain, and Finance Leadership (Private-Sector Commercial Distributor)  
**Project:** Factory Reallocation & Shipping Optimization Decision-Support System  

---

## 1. Business Problem
Nassau Candy Distributor serves customers across **49 US states/DC and 10 Canadian provinces** (`$141,783.63` total sales, `$93,442.80` gross profit, `65.91%` margin across `38,654` units) using a static assignment of **15 SKUs across 5 factories**. Leadership asked whether reallocating products across factories could shorten delivery lead times without eroding profitability.

## 2. Critical Data Findings (Must Be Read First)
Our forensic audit uncovered **four issues** that change what can and cannot be claimed honestly from the historical dataset:
1. **Corrupted raw dates:** Raw `Ship Date − Order Date` reads **904 to 1,642 days** because 4 `Order ID` years (`2021–2024`) were collapsed into 2 `Order Date` years (`2024–2025`) and `Ship Date` was shifted **+2,000 days**. Exact recovery produces realistic **0–11 day** lead times (`mean = 3.96 days`).
2. **No empirical distance/factory signal in transit time:** Even after recovery, **`Ship Mode` alone explains 67.37%** of lead-time variance. `Factory` explains **0.13%**, `Region` **0.09%**, and great-circle distance correlates at **`r = 0.00316`** (`p = 0.75`). Furthermore, **1,718 / 1,718 (100%)** multi-factory base orders share the exact same `Ship Date`.
3. **Zero cross-factory history:** Only `15 / 75` product–factory combinations are observed (`60/75` structurally unobserved). No model can *prove* an alternative factory's real-world transit time from this CSV alone.
4. **Constant SKU unit economics:** Unit price and manufacturing cost never vary by factory, region, or ship mode, and no freight charges or capacity limits exist in the file.

## 3. What We Actually Found (Verified Commercial Insights)
- **Extreme revenue concentration:** Two chocolate plants (**Lot's O' Nuts** and **Wicked Choccy's**) drive **95.1% of gross profit** (`$88,824.62`). Five Sugar Shack SKUs account for only `33` order lines total (`$121.23` profit).
- **Immediate margin outlier:** **`Kazookles`** generates only a **7.7% gross margin** (`$3.25` price vs. `$3.00` unit cost) — vs. `65.9%` company average — flagging an immediate pricing/supplier cost review.
- **Sharp Q4 seasonality:** **September, November, and December** generate **4–5× February order volume** — crucial for plant labor and buffer-inventory planning.
- **ERP master-data bugs:** `'Wonka Bar -Scrumdiddlyumptious'` (`2,064` rows, **#1 profit SKU at `$19,357.50`**) is missing a hyphen space; `449` US postal codes lost leading zeros; `OTH-FIZ-56000` uses an `OTH` prefix under `Sugar` division; `313` duplicate non-ID rows require ERP review.

## 4. Optimization & Decision-Support Approach
Instead of unreliable black-box reallocation claims, we built a **two-track Google OR-Tools optimization & risk system** (`GLOP` LP / `SCIP` binary MIP):
- Minimizes a normalized weighted blend of **demand-weighted modeled road distance** (`Haversine × 1.30` detour factor, adjustable `1.0–1.6×`) and **modeled landed cost** (`production + parametric freight + transfer penalty`).
- Generates a true **Speed-vs-Cost Pareto frontier**, tests **single-SKU what-if moves** across all 5 plants, and stress-tests net profit across **1,000 Monte Carlo cost scenarios** (reporting break-even transfer cost per unit).

**Verified Default Scenario Results (`GLOP`, `detour = 1.30×`, `$0.25/u/1,000 km`, `cap = 1.35×`):**
- **ML Validation:** `Ship-Mode Baseline` (`Holdout RMSE = 1.0071d`, `R² = 0.6800`) slightly beat Linear Regression (`1.0076d`), Gradient Boosting (`1.0079d`), and Random Forest (`1.0152d`) — proving ML should *not* be used to estimate cross-factory lead-time gains on this dataset.
- **OR-Tools Optimization (Scenario Model):** Cuts average modeled road distance **`2,608 → 1,273 km/unit` (`-51.18%`)** and modeled freight spend **`$25,203 → $12,305` (`$12,898` modeled saving)** by reassigning `55.3%` of units (`21,383` units).
- **Risk & Stability:** Break-even reassignment/transfer penalty = **`$0.6032/unit`** (`100.0%` net-positive across `1,000` Monte Carlo runs under `0–$0.25/u` penalty; `P5 = $5,274`, `P50 = $11,430`, `P95 = $18,147`). Scenario Confidence Score = **`68.9 / 100`** (explicitly penalized for extrapolated cross-factory moves). High-evidence coverage (`n ≥ 30` orders): **`53.3%` SKUs / `99.6%` volume**.
- **Strategic Optimization Insight (Single-Source vs. Multi-Sourcing):** Solving the binary **SCIP single-source MIP** yields only **`-3.88%`** distance reduction (`$977` modeled saving) — proving that merely *swapping* a SKU's single home factory barely helps. **~92% of the theoretical benefit** comes from **regional multi-sourcing** (producing high-volume Wonka Bars at both East and West plants). See [sensitivity_analysis.md](file:///d:/anti_backup/PROJECT3/docs/sensitivity_analysis.md) for the full solver matrix and sloped Pareto frontier.

## 5. Recommended Actions
1. **Immediate (No CapEx):** Audit `Kazookles` pricing/cost (`7.7%` margin); tighten `Ship Mode` pick-pack SLAs (67.4% of transit variance); fix ERP product/postal master data; prepare seasonal staffing for Sep–Dec peaks.
2. **Before Piloting Any Reallocation:** Collect real origin-factory dispatch logs, carrier rate cards, plant capacities, and line-compatibility specs per [data_request_checklist.md](file:///d:/anti_backup/PROJECT3/docs/data_request_checklist.md).
3. **Controlled Pilot:** Only after real cost/capacity inputs are loaded into the Streamlit Assumptions Drawer, pilot the top 1–2 Pareto-efficient **high-volume Wonka Bar** regional sourcing lanes where modeled savings exceed break-even transfer cost with high Monte Carlo stability.
