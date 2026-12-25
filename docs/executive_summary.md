# Executive Summary — Nassau Candy Distributor

**Prepared For:** Government & Public-Sector Economic / Supply-Chain Stakeholders *(per project deliverable specification)*  
**Subject Entity:** Nassau Candy Distributor — **Private-Sector Commercial Confectionery Distributor** *(note: this is a private-sector commercial dataset; public-sector policy implications below are framed strictly around freight efficiency, regional industrial utilization, and transparent data governance — not public-agency operations)*  
**Project:** Factory Reallocation & Shipping Optimization Decision-Support System  

---

## 1. Executive Context & Why It Matters to Government Stakeholders
Nassau Candy Distributor serves customers across **49 US states/DC and 10 Canadian provinces** (`$141,783.63` total sales, `$93,442.80` gross profit, `65.91%` margin across `38,654` units) using a static assignment of **15 SKUs across 5 North American factories**. Although Nassau Candy is a private-sector distributor, modernizing static factory-to-market allocation illustrates three themes relevant to government commerce, infrastructure, and sustainability stakeholders:
- **Freight Distance & Corridor Efficiency:** Cutting unnecessary cross-continental haulage lowers logistics waste and highway freight burden (modeled scenario cuts average road km/unit by **51.18%** via regional multi-sourcing).
- **Balanced Regional Manufacturing Utilization:** Rebalancing demand across five plants strengthens regional supply-chain resilience rather than concentrating volume in two plants.
- **Evidence-Based Decision Governance:** Distinguishing *verified historical data* from *assumption-driven modeled savings* prevents flawed capital subsidies, inaccurate ROI projections, or overstated lead-time claims.

## 2. Critical Data Findings (Must Be Read First)
Our forensic audit of `data/raw/Nassau Candy Distributor.csv` uncovered **five issues** that change what can and cannot be claimed honestly:
1. **Corrupted raw dates:** Raw `Ship Date − Order Date` reads **904 to 1,642 days** because 4 `Order ID` years (`2021–2024`) were collapsed into 2 `Order Date` years (`2024–2025`) and `Ship Date` was shifted **+2,000 days**. Exact recovery produces realistic **0–11 day** lead times (`mean = 3.96 days`).
2. **Extreme outliers isolated:** Tukey `1.5× IQR` bounds (`[0.0, 8.0]` days) flag **2 extreme rows** (`Row ID 1699, 1700`, `11` days, 2021 Standard Class), which are excluded from the ML training matrix (`10,192` modeling rows) while preserving all `10,194` rows for exact accounting totals.
3. **No empirical distance/factory signal in transit time:** Even after recovery, **`Ship Mode` alone explains 67.37%** of lead-time variance. `Factory` explains **0.13%**, `Region` **0.09%**, and great-circle distance correlates at **`r = 0.00316`** (`p = 0.75`). Furthermore, **1,718 / 1,718 (100%)** multi-factory base orders share the exact same `Ship Date`.
4. **Zero cross-factory history:** Only `15 / 75` product–factory combinations are observed (`60/75` structurally unobserved). No model can *prove* an alternative factory's real-world transit time from this CSV alone.
5. **Constant SKU unit economics & Division contradiction:** Unit price and manufacturing cost never vary by factory, region, or ship mode, and no freight charges or capacity limits exist in the file. Additionally, **`Fizzy Lifting Drinks` (`OTH-FIZ-56000`, 6 rows)** shows a **Division contradiction**: the client brief table lists `Other`, the raw CSV lists `Sugar`, and the `Product ID` prefix is `OTH` (all sources agree its factory is `Sugar Shack`).

## 3. Verified Empirical Insights (Observed Data)
- **Extreme revenue concentration:** Two chocolate plants (**Lot's O' Nuts** and **Wicked Choccy's**) drive **95.1% of gross profit** (`$88,824.62`). Five Sugar Shack SKUs account for only `33` order lines total (`$121.23` profit).
- **Immediate margin outlier:** **`Kazookles`** generates only a **7.7% gross margin** (`$3.25` price vs. `$3.00` unit cost) — vs. `65.9%` company average — flagging an immediate pricing/supplier cost review.
- **Sharp Q4 seasonality:** **September, November, and December** generate **4–5× February order volume** — crucial for plant labor and buffer-inventory planning.
- **Route & Congestion Clustering:** K-Means clustering on `96` routes (`n ≥ 10` orders) yields `k = 2` with weak separation (**Silhouette = `0.2776`**; slowest cluster mean `4.09d` vs. faster `3.63d`), confirming service tier drives latency more than geography. Top composite congestion scores reflect high-volume chocolate corridors (`Pacific · Fudge Mallows`, `Interior · Milk Chocolate`, `Interior · Triple Dazzle Caramel`).
- **ERP master-data bugs:** `'Wonka Bar -Scrumdiddlyumptious'` (`2,064` rows, **#1 profit SKU at `$19,357.50`**) is missing a hyphen space; `449` US postal codes lost leading zeros; `313` duplicate non-ID rows require ERP review.

## 4. Optimization & Decision-Support Approach
Instead of unreliable black-box reallocation claims, we built a **two-track Google OR-Tools optimization & risk system** (`GLOP` LP / `SCIP` binary MIP):
- Minimizes a normalized weighted blend of **demand-weighted modeled road distance** (`Haversine × 1.30` detour factor, adjustable `1.0–1.6×`) and **modeled landed cost** (`production + parametric freight + transfer penalty`).
- Evaluates **ML-predicted lead times** across alternate factories, generates a **Speed-vs-Cost Pareto frontier**, ranks **Top-N reassignments** (composite of distance gain, risk reduction, and profit impact), surfaces **dynamic Profit Impact & High-Risk warnings**, and stress-tests net profit across **1,000 Monte Carlo cost scenarios**.

**Verified Default Scenario Results (`GLOP`, `detour = 1.30×`, `$0.25/u/1,000 km`, `cap = 1.35×`):**
- **ML Validation (10,192 rows, 2021–2023 train → 2024 holdout):** `Ship-Mode Baseline` (`RMSE = 1.0072d`, `R² = 0.6799`) slightly beat **`Linear Regression`** (`1.0075d`, `R² = 0.6797`, best client-specified ML model), `Gradient Boosting` (`1.0089d`), and `Random Forest` (`1.0150d`).
- **Predicted Lead Time Change (`Linear Regression`):** **`3.971 → 3.975 days` (`-0.09%` reduction, `+0.0036d` essentially flat)** — confirming honestly that historical lead times do not improve with factory swaps.
- **OR-Tools Optimization (Scenario Model):** Cuts average modeled road distance **`2,608 → 1,273 km/unit` (`-51.18%`)** and modeled freight spend **`$25,203 → $12,305` (`$12,898` modeled saving)** by reassigning **`54.53%`** of units (`21,077.8` units).
- **Risk & Stability:** Break-even reassignment/transfer penalty = **`$0.6119/unit`** (`100.0%` net-positive across `1,000` Monte Carlo runs under `0–$0.25/u` penalty; `P5 = $5,329`, `P50 = $11,460`, `P95 = $18,166`). Scenario Confidence Score = **`69.2 / 100`** (`39.9` sample + `18.2` obs + `11.2` precision — explicitly penalized for extrapolated cross-factory moves). Recommendation coverage: `100.0%` (`15/15` SKUs); high-evidence (`n ≥ 30` orders): **`53.3%` SKUs / `99.6%` volume**.
- **Strategic Optimization Insight (Single-Source vs. Multi-Sourcing):** Solving the binary **SCIP single-source MIP** yields only **`-3.88%`** distance reduction (`$977` modeled saving) — proving that merely *swapping* a SKU's single home factory barely helps. Most of the theoretical benefit comes from **regional multi-sourcing** (producing high-volume Wonka Bars at both East and West plants). See [sensitivity_analysis.md](sensitivity_analysis.md) for the full solver matrix and sloped Pareto frontier.

## 5. Recommended Next Steps & Governance Actions
1. **Immediate (No CapEx):** Audit `Kazookles` pricing/cost (`7.7%` margin); standardize `Ship Mode` pick-pack SLAs (67.4% of transit variance); remediate ERP product/postal/division master data; prepare seasonal staffing for Sep–Dec peaks.
2. **Data Governance Before Policy/Capital Action:** Require real origin-factory dispatch logs, carrier rate cards, plant capacities, emissions factors, and line-compatibility specs per [data_request_checklist.md](data_request_checklist.md) before approving any reallocation investment or incentive.
3. **Controlled Pilot:** Only after real cost/capacity inputs are loaded into the Streamlit Assumptions Drawer, pilot the top Pareto-efficient **high-volume Wonka Bar** regional sourcing lanes where modeled savings exceed break-even transfer cost with high Monte Carlo stability.
