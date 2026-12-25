# Nassau Candy Distributor — Factory Reallocation & Shipping Optimization DSS

**Scientifically transparent Data Analytics, Machine Learning & Mathematical Optimization decision-support system for evaluating factory-to-market allocation across North America.**

[![CI](https://github.com/vanshkadia2511-pixel/Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS/actions/workflows/ci.yml/badge.svg)](https://github.com/vanshkadia2511-pixel/Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![OR-Tools](https://img.shields.io/badge/Optimization-Google%20OR--Tools-4285F4)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

> **Why This Project Stands Out:** A forensic audit of `data/raw/Nassau Candy Distributor.csv` uncovered synthetic date-shift corruption (raw lead times of **904–1,642 days**; 4 `Order ID` years collapsed into 2), a whitespace bug hiding the **#1 profit SKU** (`20.2%` of orders), **zero causal distance signal** (`r = 0.00316`, `p = 0.75`), and an **80% positivity gap** (`60/75` product–factory pairs unobserved). Instead of fabricating lead-time gains, this system **reconstructs the data transparently**, **separates observed facts from scenario assumptions**, and uses **Google OR-Tools (`GLOP` / `SCIP`) + Monte Carlo stress-testing**.

**Repository:** [vanshkadia2511-pixel/Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS](https://github.com/vanshkadia2511-pixel/Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS)  
**Live App URL:** `[NEEDS INPUT]` *(not yet deployed to Streamlit Community Cloud — see [Deployment Guide](docs/deployment_and_submission_guide.md))*

---

## Quick Navigation

- [Project Preview (Screenshots)](#project-preview)
- [Project Overview](#project-overview)
- [Problem → Solution → Value](#problem--solution--value)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Architecture & Technology Stack](#architecture--technology-stack)
- [Project Folder Structure](#project-folder-structure)
- [Installation & Quick Start](#installation--quick-start)
- [How to Use the Dashboard](#how-to-use-the-dashboard)
- [Verified Results & Key Insights](#verified-results--key-insights)
- [Testing & Quality Assurance](#testing--quality-assurance)
- [Security & Privacy](#security--privacy)
- [Limitations & Future Improvements](#limitations--future-improvements)
- [Documentation & References](#documentation--references)
- [License & Contact](#license--contact)

---

## Project Preview

All screenshots below are genuine headless Google Chrome renders captured from the running local Streamlit app (`http://127.0.0.1:8501`, default settings, `1440px` viewport).

### 1. Executive Overview & Forensic Data Quality Snapshot
![Executive Overview](assets/screenshots/01_executive_overview.png)

### 2. EDA — ANOVA Variance Explained & Lead-Time Diagnostics
![EDA ANOVA Variance Explained](assets/screenshots/02a_eda_anova.png)

### 3. EDA — North America Geospatial Route Map
![Geospatial Route Map](assets/screenshots/02_eda_route_map.png)

### 4. ML Lead-Time Lab — Chronological Benchmark & Residual Diagnostics
![ML Lead-Time Lab](assets/screenshots/03_ml_lead_time_lab.png)

### 5. Optimization Simulator — OR-Tools Comparison, Pareto Frontier & Network Map
![Optimization Simulator](assets/screenshots/04_optimization_simulator.png)

### 6. Recommendations & Risk — Audited KPIs, Dynamic Alerts & Top-N Ranking
![Recommendations and Risk](assets/screenshots/05_recommendations_risk.png)

---

## Project Overview

Nassau Candy Distributor is a **private-sector commercial confectionery distributor** shipping **15 SKUs** from **5 North American factories** to customers across **49 US states/DC and 10 Canadian provinces** (`10,194` order lines, `$141,783.63` sales, `$93,442.80` gross profit, `38,654` units).

- **What problem it solves:** Tests whether reassigning products across factories can reduce shipping distance, lead time, or modeled freight cost — without making unsupported causal claims.
- **Who can use it:** Supply-chain analysts, operations managers, executives, and policy/stakeholder reviewers evaluating freight efficiency, regional utilization, and data-governance risk.
- **Core design principle:** Every number is traceable to source data, reproducible via `scripts/run_pipeline.py`, and labeled as either **observed historical fact** or **assumption-driven scenario output**.

---

## Problem → Solution → Value

| Problem | Project Solution | Verified Benefit / Outcome |
|---|---|---|
| Raw dates show impossible `904–1,642` day lead times (`4` years collapsed into `2`). | Forensic `date_audit.py` empirically infers `K = 2,000d` offset from `Same Day` orders and restores `Order ID` years (`2021–2024`). | Realistic `0–11` day lead times (`mean = 3.96d`), `0` negative durations, and `2` Tukey `1.5×IQR` outliers (`Row 1699, 1700`) isolated for ML. |
| Hyphen typo (`'Wonka Bar -Scrumdiddlyumptious'`) breaks name-based joins for `2,064` rows. | Strict join on `Product ID` (`CHO-SCR-58000`) plus US postal zero-padding (`449` rows) and Canadian FSA preservation (`200` rows). | `0` unmapped rows; exact `Gross Profit = Sales − Cost` (`max Δ < 1e-6`) preserved across all `10,194` rows. |
| Naive ML models risk hiding data leakage or claiming false lead-time gains. | Leakage-free `scikit-learn` `Pipeline`s with 5-fold `TimeSeriesSplit`, chronological `2021–2023 → 2024` holdout, and training-only outlier bounds. | Transparently shows `Ship-Mode Baseline` (`RMSE 1.0072d`) slightly beats `Linear Regression` (`1.0075d`), proving `Ship Mode` drives latency (`67.37%` η²). |
| Score-ranking heuristics ignore capacity, compatibility, and single-source constraints. | Google OR-Tools solver supporting both continuous regional multi-sourcing (`GLOP` LP) and binary single-source-per-SKU (`SCIP` MIP). | Quantifies the strategic gap: **`-51.18%`** modeled road distance (`GLOP`) vs. **`-3.88%`** (`SCIP` single-source), with break-even penalty **`$0.6119/unit`**. |
| Unobserved freight/transfer costs create financial downside risk. | 1,000-run Monte Carlo profit stability test, Top-N composite ranking, dynamic alerts, and interactive Assumptions Drawer. | Separates immediately actionable wins (`Kazookles` `7.7%` margin, Q4 surge, SLA review) from exploratory factory moves requiring real tariffs. |

---

## Key Features

### Implemented (`VERIFIED`)

| Feature | What It Does | Why It Matters |
|---|---|---|
| **Forensic Data Quality & Date Audit** (`src/nassau/data_loader.py`, `date_audit.py`) | Validates nulls, duplicates, postal codes, `Product ID` mapping, `Division` contradictions, Tukey outliers, and date-shift recovery. | Prevents corrupted inputs from distorting KPIs and flags `OTH-FIZ-56000` (`Fizzy Lifting Drinks`) Division mismatch. |
| **EDA, ANOVA & Geospatial Clustering** (`src/nassau/eda_stats.py`, `geo.py`) | One-way ANOVA / Kruskal-Wallis tests, Haversine distance correlations, demand-zone K-Means (`k = 4`), route clustering (`k = 2`), and Region×Product congestion profiling. | Proves statistically why `Ship Mode` dominates lead time (`67.37%`) while distance correlates at `r = 0.00316`. |
| **Leakage-Free ML Lead-Time Lab** (`src/nassau/modeling.py`) | Benchmarks `Ship-Mode Baseline`, `Linear Regression`, `Random Forest`, and `Gradient Boosting` with permutation importance and subgroup MAE. | Selects `Linear Regression` as best client-specified ML model (accuracy + interpretability) without exaggerating lift. |
| **Live OR-Tools Optimizer & Pareto Frontier** (`src/nassau/optimization.py`) | Solves capacitated factory assignment (`GLOP` LP / `SCIP` MIP), sweeps `α ∈ [0, 1]`, runs single-product what-if across all 5 plants, and simulates ML-predicted lead times. | Lets stakeholders toggle compatibility, single-sourcing, detour factor, freight rate, capacity cap, and transfer penalty live. |
| **Risk Panel, Audited KPIs & Safe Export** (`src/nassau/kpis.py`, `app/pages/4_Recommendations_and_Risk.py`) | Computes all audited KPIs, Monte Carlo stability (`1,000` runs), Top-N composite rankings, dynamic Profit/Risk alerts, and Excel-sanitized CSV download. | Prevents blind capital allocation and clearly flags when sidebar filters change denominators vs. full-catalog metrics. |
| **Reproducible Reporting Script** (`src/nassau/reporting.py`) | Generates `sensitivity_study.json` and `docs/sensitivity_analysis.md` comparing `GLOP` vs. `SCIP`, detour × penalty matrix, and sloped Pareto frontier. | Guarantees documentation tables match live solver code. |

### Planned / Future (Requires Additional Data or Scope — `PLANNED`)

- Actual road-network routing matrices (e.g., OSRM or commercial API) replacing Haversine × detour factor.
- Integration of real carrier freight rate cards, plant-level variable/fixed costs, capacities, and OTIF logs (see [Data Request Checklist](docs/data_request_checklist.md)).
- Public Streamlit Community Cloud deployment (`[NEEDS INPUT]` for live URL).
- Scheduled CI/data-refresh automation (`[NEEDS INPUT]` — requires user confirmation on cadence, timezone, and target deliverable).

---

## How It Works

```mermaid
flowchart LR
    A[Raw CSV<br/>10,194 order lines] --> B[Data Audit & Recovery<br/>K=2,000d shift, Product ID join,<br/>Tukey 1.5x IQR outlier flag]
    B --> C[Reference Enrichment<br/>5 Factory Coords,<br/>US/CA Centroids, Haversine km]
    C --> D[EDA & Clustering<br/>ANOVA eta², Correlations,<br/>Route & Congestion K-Means]
    C --> E[ML Lead-Time Lab<br/>TimeSeriesSplit + 2024 Holdout<br/>LR / RF / GBR vs. Baseline]
    C --> F[OR-Tools Engine<br/>GLOP LP & SCIP Binary MIP<br/>Pareto + What-If]
    E --> F
    F --> G[KPIs & Risk Stress-Test<br/>1,000 Monte Carlo Runs,<br/>Top-N Composite Ranking]
    D --> H[5-Page Streamlit DSS<br/>Interactive Filters & CSV Export]
    G --> H
```

1. **Ingest & Audit:** `data_loader.py` and `date_audit.py` clean postal codes, fix SKU name mismatches via `Product ID`, recover true `2021–2024` order dates, and flag extreme outliers without dropping accounting totals.
2. **Enrich & Diagnose:** `geo.py` and `eda_stats.py` compute great-circle/estimated road distances, test variance explained across operational dimensions, and profile route and congestion clusters.
3. **Predict & Optimize:** `modeling.py` trains leakage-free regressors strictly on order-time features; `optimization.py` solves capacitated assignment under user-adjustable constraints (`GLOP` multi-source or `SCIP` single-source).
4. **Stress-Test & Present:** `kpis.py` and the 5-page Streamlit app expose confidence scores, dynamic risk alerts, filtered vs. full-catalog denominators, and Excel-safe CSV exports.

---

## Architecture & Technology Stack

| Layer | Technology | Purpose in This Project |
|---|---|---|
| **Language** | Python `3.12` *(requires `>=3.11`)* | Core data pipeline, modeling, optimization, and UI runtime. |
| **Data & Numerics** | `pandas`, `numpy`, `pyarrow` | Tabular cleaning, aggregation, Parquet storage, and vectorized math. |
| **Statistics & ML** | `scipy`, `scikit-learn`, `joblib` | ANOVA/Kruskal-Wallis tests, K-Means clustering, leakage-free `Pipeline`s, and serialized model artifacts. |
| **Optimization** | Google `ortools` (`GLOP` / `SCIP`) | Exact linear programming (multi-source) and binary mixed-integer programming (single-source-per-SKU). |
| **Dashboard & Charts** | `streamlit`, `plotly` | 5-page interactive web app with `@st.cache_data`, `@st.cache_resource`, `@st.fragment`, and interactive maps/charts. |
| **Quality & CI** | `pytest`, `ruff`, `pip-audit`, GitHub Actions | Automated unit/invariant tests, linting, dependency CVE auditing, and PR/push checks on Python `3.12`. |

---

## Project Folder Structure

```text
Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS/
├── .github/
│   └── workflows/ci.yml                # GitHub Actions: ruff, pytest, pip-audit
├── .streamlit/
│   └── config.toml                     # Theme, CORS & XSRF settings
├── app/
│   ├── app.py                          # Page 0: Executive Overview & Data Quality Snapshot
│   ├── ui_helpers.py                   # Caching, sidebar filters, Assumptions Drawer, CSV sanitizer
│   └── pages/
│       ├── 1_EDA_and_Geospatial.py     # ANOVA, route map, demand-zone & congestion clustering
│       ├── 2_ML_Lead_Time_Lab.py       # Benchmark table, residuals, permutation importance, subgroup MAE
│       ├── 3_Optimization_Simulator.py # Live GLOP/SCIP solver, Pareto frontier, single-product what-if
│       └── 4_Recommendations_and_Risk.py # Audited KPIs, dynamic alerts, Monte Carlo, Top-N & CSV export
├── data/
│   ├── raw/
│   │   └── Nassau Candy Distributor.csv # Source dataset (10,194 order lines)
│   ├── reference/
│   │   ├── factory_coords.csv          # 5 North American factory coordinates
│   │   └── product_factory_map.csv     # Product-ID-keyed factory & compatibility mapping
│   └── processed/                      # Generated Parquet + JSON audit/EDA/optimization artifacts
├── docs/
│   ├── data_request_checklist.md       # P0–P2 production data requirements
│   ├── deployment_and_submission_guide.md # GitHub, Streamlit Cloud & video outlines
│   ├── executive_summary.md            # Government-stakeholder framing + private-sector disclosure
│   ├── research_paper.md               # Technical methodology & statistical findings
│   └── sensitivity_analysis.md         # Reproducible GLOP vs. SCIP & detour/penalty study
├── models/                             # Serialized .joblib pipelines, holdout predictions & metrics.json
├── scripts/
│   └── run_pipeline.py                 # End-to-end Phase 1–3 reproducible runner
├── src/nassau/
│   ├── __init__.py
│   ├── config.py                       # Paths & ScenarioConfig defaults
│   ├── data_loader.py                  # Strict ingestion, cleaning & quality report
│   ├── date_audit.py                   # K=2,000d shift detection & restoration
│   ├── eda_stats.py                    # ANOVA, correlations & summary tables
│   ├── geo.py                          # Coordinates, Haversine km & K-Means clustering
│   ├── kpis.py                         # Audited KPI formulas & fallback handling
│   ├── modeling.py                     # Leakage-free ML pipelines & temporal validation
│   ├── optimization.py                 # OR-Tools GLOP/SCIP solver, Pareto, Monte Carlo & Top-N
│   └── reporting.py                    # Sensitivity analysis generator
├── tests/
│   ├── test_data_quality.py
│   ├── test_date_audit.py
│   ├── test_kpis_and_eda.py
│   ├── test_modeling.py
│   └── test_optimization.py
├── .gitignore
├── pyproject.toml                      # Package metadata, pytest & ruff config
├── requirements.txt                    # Version-bounded runtime & test dependencies
└── README.md
```

---

## Installation & Quick Start

### Prerequisites
- Python **3.11+** (tested locally and in CI on **Python 3.12**)
- Git

### Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/vanshkadia2511-pixel/Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS.git
   cd Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Run the end-to-end pipeline (rebuilds `data/processed/` and `models/`):**
   ```bash
   python scripts/run_pipeline.py
   ```
   *(Optional)* Regenerate the solver comparison & sensitivity study:
   ```bash
   python src/nassau/reporting.py
   ```

5. **Run quality checks:**
   ```bash
   pytest -v
   ```

6. **Launch the 5-page Streamlit dashboard:**
   ```bash
   streamlit run app/app.py
   ```
   Open the local URL printed by Streamlit (typically `http://localhost:8501`).

No `.env` file, API keys, or external database are required — the project runs completely offline using local CSV/Parquet files.

---

## How to Use the Dashboard

1. **Global Sidebar Filters** (every page): Filter by **Product**, **Region**, or **Ship Mode**, and adjust **Speed vs. Profit Weight (`α`)**.
2. **Assumptions Drawer** (expandable in sidebar): Modify **Road Detour Factor** (`1.0–1.6×`), **Freight Rate** (`$/unit/1,000 km`), **Factory Capacity Cap** (`1.0–2.5×`), **Reassignment Penalty** (`$/unit`), **Product-Group Compatibility**, and **Single-Source per SKU (`SCIP` MIP)**.
3. **Explore Pages in Order:**
   - **Executive Overview:** Review sales, margin outliers (`Kazookles`), Q4 seasonality, and the forensic audit table.
   - **EDA & Geospatial:** Inspect ANOVA `η²`, the factory-to-state map, demand zones, and route/congestion clusters *(note: route & congestion clustering tab always runs on the full `10,194`-row dataset)*.
   - **ML Lead-Time Lab:** Compare models, residuals, permutation importance, and subgroup MAE.
   - **Optimization Simulator:** Compare current vs. recommended distance/freight/ML lead time, toggle `GLOP` vs. `SCIP`, set **Reassignment Penalty = `$0.45/u`** to view a sloped Pareto frontier, and test a single product across all 5 factories.
   - **Recommendations & Risk:** Review audited KPIs *(with clear banners when sidebar filters are active)*, dynamic Profit/Risk alerts, Monte Carlo histogram, Top-N ranked reassignments, and sanitized CSV export.

---

## Verified Results & Key Insights

All values below are verified directly against generated JSON/Markdown artifacts in `data/processed/`, `models/metrics.json`, and `docs/sensitivity_analysis.md`.

### 1. ML Lead-Time Benchmark (`10,192` modeling rows; `2021–2023` train → `2024` holdout)

| Model | CV RMSE (d) | CV R² | Holdout MAE (d) | Holdout RMSE (d) | Holdout R² | 90% \|Error\| (d) |
|---|---:|---:|---:|---:|---:|---:|
| **Ship-Mode Baseline** | **1.0001** | **0.6765** | **0.8224** | **1.0072** | **0.6799** | 1.7662 |
| Linear Regression *(best client ML)* | 1.0068 | 0.6722 | 0.8287 | 1.0075 | 0.6797 | 1.7191 |
| Gradient Boosting | 1.0072 | 0.6719 | 0.8343 | 1.0089 | 0.6788 | 1.6708 |
| Random Forest | 1.0177 | 0.6649 | 0.8382 | 1.0150 | 0.6749 | 1.6351 |

### 2. Optimization Formulation Comparison (`α = 0.50`, `detour = 1.30×`, `freight = $0.25/u/1,000 km`, `penalty = $0.00/u`)

| Formulation | Solver | Avg Road km / Unit | Distance Reduction | Modeled Saving (USD) | Reassigned Volume |
|---|---|---:|---:|---:|---:|
| **GLOP Multi-Source (Unrestricted)** | GLOP | 1,273.34 | **-51.18%** | $12,898.05 | 54.53% |
| GLOP Multi-Source (Compatible Lines) | GLOP | 1,358.66 | -47.91% | $12,073.60 | 51.08% |
| SCIP Single-Source MIP (Unrestricted) | SCIP | 2,506.91 | -3.88% | $977.44 | 59.71% |
| SCIP Single-Source MIP (Compatible Lines) | SCIP | 2,507.46 | -3.86% | $972.13 | 57.51% |

### 3. Audited Default-Scenario KPIs (`GLOP` Unrestricted)

| KPI | Verified Value | Notes |
|---|---|---|
| **ML-Predicted Lead Time Reduction** | **`-0.09%`** (`3.971d → 3.975d`) | `Linear Regression`; essentially flat (`+0.0036d`), reflecting `r = 0.00316`. |
| **Modeled Distance Reduction (proxy)** | **`51.18%`** (`1,334.7 km/u` saved) | Scenario output based on `1.30×` Haversine road proxy. |
| **Profit Impact Stability** | **`100.0%`** net-positive (`1,000` runs) | `P5 = $5,329` · `P50 = $11,460` · `P95 = $18,166` · Break-even penalty = **`$0.6119/unit`**. |
| **Scenario Confidence Score** | **`69.2 / 100`** | `39.9/40` sample + `18.2/40` observational + `11.2/20` holdout precision. |
| **Recommendation Coverage** | **`100.0%`** (`15/15` SKUs, `38,654` units) | High-evidence (`n ≥ 30` orders): **`53.3%` SKUs (`8/15`) / `99.6%` volume**. |

---

## Testing & Quality Assurance

Run the automated checks locally:

```bash
ruff check src app tests scripts
pytest -v
pip-audit --desc on --ignore-vuln CVE-2026-137940
```

Test coverage (`tests/`):
- `test_data_quality.py` — Row count, nulls, `Product ID` mapping, postal-code padding, coordinate completeness, Tukey outlier flagging, reference table integrity.
- `test_date_audit.py` — Empirical `K = 2,000d` detection, `525` date collisions, `Same Day ∈ [0, 1]`, `4` restored years.
- `test_kpis_and_eda.py` — ANOVA `η²`, correlation bounds, demand/route/congestion clustering, KPI formulas, filtered denominator coverage, infeasible fallback keys, sloped Pareto frontier, and solver formulation comparison.
- `test_modeling.py` — Forbidden leakage-feature guard, chronological split zero-overlap, training-only IQR outlier fitting, and `remove_extreme_outliers` toggle.
- `test_optimization.py` — `GLOP`/`SCIP` constraint satisfaction, demand conservation, zero-freight tie-breaker, empty-input handling, ML lead-time evaluation, Top-N ranking, filtered `df_lanes` propagation, and Excel CSV formula sanitization.

---

## Security & Privacy

- **No secrets or credentials:** Fully offline application; `.gitignore` excludes `.streamlit/secrets.toml` and virtual environments.
- **CSV formula-injection defense:** `sanitize_csv_for_excel()` prefixes exported string cells starting with `=`, `+`, `-`, `@`, tab, or carriage return with `'`.
- **Streamlit protections:** `.streamlit/config.toml` sets `enableCORS = true`, `enableXsrfProtection = true`, and `gatherUsageStats = false`.
- **Trusted model deserialization:** `load_ml_pipeline()` uses a strict filename allowlist (`_ALLOWED_MODEL_FILES`) under local `models/`. Only load `.joblib` files from trusted local sources.
- **Dependency audit (`pip-audit`):** `0` known CVEs in direct/runtime packages (with `pip 26.3.1`). One unfixed upstream transitive CVE (`pillow 13.0.0`, `CVE-2026-137940`, required by `streamlit`) affects `ImageMath` TIFF division — unreachable because this app performs no image uploads or `ImageMath` operations. CI ignores **only** that specific CVE ID so any new vulnerability still fails the build.

---

## Limitations & Future Improvements

- **Positivity gap:** Only `15/75` (`20%`) product–factory pairs exist historically; `60/75` (`80%`) are structurally unobserved.
- **Modeled freight & capacities:** Detour factor, freight rate, capacity cap, and transfer penalty are user-configurable scenario assumptions — not carrier contracts or plant specs.
- **Distance approximation:** Uses state/province centroids with `29` major-city overrides and Haversine × detour factor rather than live road routing.
- **Master-data discrepancies:** `Fizzy Lifting Drinks` (`OTH-FIZ-56000`, `6` rows) has a `Division` contradiction (`Brief: Other | CSV: Sugar | ID: OTH`); `313` duplicate non-ID rows remain flagged for ERP review.
- **Unverified deployment:** Live Streamlit Community Cloud hosting has not yet been deployed (`[NEEDS INPUT]`).

---

## Documentation & References

**Project Documentation:**
- [Executive Summary (`docs/executive_summary.md`)](docs/executive_summary.md) — Government-stakeholder framing *(explicitly notes private-sector dataset)*
- [Technical Research Paper (`docs/research_paper.md`)](docs/research_paper.md) — Full audit, EDA, ML, OR formulation & KPIs
- [Solver Comparison & Sensitivity Analysis (`docs/sensitivity_analysis.md`)](docs/sensitivity_analysis.md) — Generated via `python src/nassau/reporting.py`
- [Data Request Checklist (`docs/data_request_checklist.md`)](docs/data_request_checklist.md) — P0–P2 data needed for production rollout
- [Deployment & Submission Guide (`docs/deployment_and_submission_guide.md`)](docs/deployment_and_submission_guide.md) — GitHub staging, Streamlit Cloud & video outlines

**External Technical References:**
- [Google OR-Tools Linear Optimization](https://developers.google.com/optimization/lp)
- [scikit-learn `TimeSeriesSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)
- [Streamlit Caching Architecture](https://docs.streamlit.io/develop/concepts/architecture/caching)
- [ASCM SCOR Digital Standard](https://www.ascm.org/corporate-transformation/standards-tools/scor-ds/)
- [OSRM (Open Source Routing Machine)](http://project-osrm.org/)

**README Design Inspiration (categories & layout patterns):**
- [streamlit/demos](https://github.com/streamlit/demos) — Clean Streamlit app-structure & documentation conventions.
- [JJananiofficial/SupplyChain-Optimization](https://github.com/JJananiofficial/SupplyChain-Optimization) — Supply-chain network optimization README framing.
- [supreetha9/supply-chain-optimization](https://github.com/supreetha9/supply-chain-optimization) — OR-Tools + Streamlit control-tower structure.

---

## License & Contact

- **License:** `[NEEDS INPUT]` *(no `LICENSE` file is currently present in this repository)*.
- **Maintainer / Contact:** `[NEEDS INPUT]` *(add maintainer name/email or GitHub profile preferences if publishing publicly)*.
