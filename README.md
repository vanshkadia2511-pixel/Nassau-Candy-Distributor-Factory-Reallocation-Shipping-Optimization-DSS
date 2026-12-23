# Nassau Candy Distributor — Factory Reallocation & Shipping Optimization DSS

[![CI](https://github.com/vanshkadia2511-pixel/Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS/actions/workflows/ci.yml/badge.svg)](https://github.com/vanshkadia2511-pixel/Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS/actions/workflows/ci.yml)

An end-to-end, scientifically transparent **Data Analytics, Machine Learning & Mixed-Integer Optimization** decision-support system built with Python, scikit-learn, Google OR-Tools (`GLOP`/`SCIP`), Plotly, and Streamlit.

**GitHub Repository:** https://github.com/vanshkadia2511-pixel/Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS

> **Why This Project Is Different:** A forensic audit of `Nassau Candy Distributor.csv` uncovered synthetic date-shift corruption (raw lead times of **904–1,642 days**; 4 years collapsed into 2), a hyphen-whitespace bug hiding the **#1 profit SKU** (`20.2%` of orders), **zero causal distance signal** (`r = 0.00316`, `p = 0.75`), and a **60/75 positivity gap** for counterfactual factory moves. Rather than fabricating ML savings, this system **reconstructs and documents the data accurately**, separates **observed facts from scenario assumptions**, and uses **genuine OR-Tools optimization + Monte Carlo stress-testing**.

## Architecture
```text
├── app/                          # 5-page Streamlit Decision-Support Dashboard
│   ├── app.py                    # Executive Overview & Data Quality Banner
│   ├── ui_helpers.py             # Shared caching, filters & Assumptions Drawer
│   └── pages/
│       ├── 1_EDA_and_Geospatial.py
│       ├── 2_ML_Lead_Time_Lab.py
│       ├── 3_Optimization_Simulator.py
│       └── 4_Recommendations_and_Risk.py
├── data/
│   ├── reference/                # factory_coords.csv & Product-ID-keyed mapping
│   └── processed/                # Generated parquet + JSON audit artifacts
├── docs/                         # Research paper, Exec Summary & Data Checklist
├── models/                       # Serialized joblib pipelines & metrics.json
├── scripts/run_pipeline.py       # Reproducible Phase 1–3 runner
├── src/nassau/                   # Modular library (loader, date_audit, geo, eda, ml, or, kpis)
└── tests/                        # Automated pytest suite
```

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Run Phase 1–3 pipeline (cleaning, EDA, ML training, OR-Tools optimization)
python scripts/run_pipeline.py

# 2. Verify data quality, leakage guards, and optimization constraints
pytest -v

# 3. Launch interactive 5-page Streamlit dashboard
streamlit run app/app.py
```

## Key Deliverables
- **Executive Summary (Private-Sector Framing):** `docs/executive_summary.md`
- **Technical Research Paper:** `docs/research_paper.md`
- **Solver Comparison & Sensitivity Study (`GLOP` vs. `SCIP`):** `docs/sensitivity_analysis.md`
- **Production Data Request Checklist:** `docs/data_request_checklist.md`
- **Deployment & Video Guide:** `docs/deployment_and_submission_guide.md`
- **Interactive Dashboard:** 5 pages covering Overview, EDA/Geospatial Map, ML Validation Lab, Live OR-Tools Optimization Simulator & Pareto Frontier, and Risk/Monte Carlo/CSV Export.

## Headline Finding (`GLOP` vs. `SCIP`)
Merely swapping a SKU's single home factory (`SCIP` single-source MIP) yields only **`-3.88%`** modeled distance reduction (`$977`), whereas **regional multi-sourcing (`GLOP` LP)** cuts average road distance **`-51.18%`** (`$12,898` modeled freight saving at `$0.25/u/1,000 km`, `0` penalty).

## Security Note
- Serialized `models/*.joblib` pipelines must only be loaded from trusted local repository paths (standard pickle deserialization precaution).
- Exported CSVs apply Excel formula-injection sanitization (`sanitize_csv_for_excel`).
- `.streamlit/config.toml` enforces `enableCORS = true` and `enableXsrfProtection = true`.
- Verified via `pip-audit`: **0 CVEs** in all direct/runtime packages after upgrading `pip` to `26.3.1`. One upstream transitive CVE (`pillow 13.0.0`, `CVE-2026-137940`, no fix released yet) affects `ImageMath` TIFF division — unreachable because this app performs no image uploads or `ImageMath` operations.

## Note on Limitations
All reallocation savings reported by the simulator are **assumption-driven scenario outputs** (configurable detour factor, freight rate `$/unit/1,000 km`, plant capacity multiplier, and transfer penalty). See `docs/data_request_checklist.md` for the operational data required before executing any real-world factory move.
