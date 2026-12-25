# Deployment & Final Submission Guide

Everything in this repository is ready for public GitHub hosting, Streamlit Community Cloud deployment, and final rubric submission.

---

## 1. Publish to the GitHub Repository

The remote `origin` is already configured to:
`https://github.com/vanshkadia2511-pixel/Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS.git`

Before committing and pushing, **stage all changes including `data/raw/Nassau Candy Distributor.csv`** so the relocated dataset is tracked and the deleted root CSV is cleanly recorded as a rename (otherwise GitHub Actions CI will fail with `FileNotFoundError`):

```powershell
git remote -v
git status
# Review staged changes carefully before committing/pushing:
git add -A
git status
git commit -m "chore: audit fixes, filtered KPI clarity, CI hardening, and README redesign"
git push -u origin main
```

Verify the **GitHub Actions CI** badge turns green (`.github/workflows/ci.yml` upgrades `pip`, installs dependencies, and runs `ruff check src app tests scripts`, `pytest -v`, and `pip-audit --desc on --ignore-vuln CVE-2026-137940` on Python 3.12).

*(Note: `models/random_forest.joblib` is `6.41 MB`, well under GitHub's 100 MB file limit. `.venv/` is excluded via `.gitignore`.)*

---

## 2. Deploy Live on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app → Deploy a public app from GitHub**.
3. Configure:
   - **Repository:** `vanshkadia2511-pixel/Nassau-Candy-Distributor-Factory-Reallocation-Shipping-Optimization-DSS`
   - **Branch:** `main`
   - **Main file path:** `app/app.py`
   - **Advanced settings → Python version:** `3.12`
4. Click **Deploy**.
5. Live public URL status: `[NEEDS INPUT]` *(not yet deployed or verified; once live, paste the `https://<app-name>.streamlit.app` URL into `README.md`)*.

### Demo Tip for Reviewers
- On **Optimization Simulator**, open the left sidebar **Assumptions Drawer** and set **Reassignment Penalty = `$0.45/unit`** to show a sloped **Speed-vs-Cost Pareto Frontier**.
- Toggle **Single-Source per SKU (MIP)** to demonstrate live switching between **`GLOP` LP** and **`SCIP` Binary MIP**.

---

## 3. Internship Feedback Video Outlines (If Required by Rubric)

If your program requires **two separate student-recorded videos**, keep each crisp (`2–4 min`):

### Video 1: Technical Walkthrough & Forensic Findings
1. **Problem & Dataset Audit (45s):** Show the Executive Overview banner (`data/raw/Nassau Candy Distributor.csv`); highlight the synthetic `+2,000d` / collapsed-year date corruption, `2` Tukey `1.5× IQR` outliers (`Row 1699, 1700`), `Fizzy Lifting Drinks` Division contradiction (`Brief: Other | CSV: Sugar | ID: OTH`), and `'Wonka Bar -Scrumdiddlyumptious'` typo caught via `Product ID` join.
2. **Statistical, Clustering & ML Proof (60s):** Show ANOVA `η²` (`Ship Mode = 67.37%`, `Factory = 0.13%`), `r = 0.00316` (`p = 0.75`), route/congestion clustering (`k = 2`, Silhouette `0.2776`), and `ML Lead-Time Lab` (`10,192` modeling rows) where the `Ship-Mode Baseline` slightly beats `Linear Regression` (best client ML model), `Gradient Boosting`, and `Random Forest`.
3. **OR-Tools Optimization & Risk (60s):** Show ML-predicted lead times (`3.971d → 3.975d`, `-0.09%` reduction), live toggle `GLOP` vs. `SCIP`, adjust `α` & Reassignment Penalty = `$0.45/u` on the Pareto curve, show Top-N composite ranking, dynamic Profit Impact & High-Risk warnings, and Monte Carlo stability (`$0.6119/u` break-even).
4. **Engineering Quality (15s):** Mention `pytest` suite, `ruff check`, GitHub Actions CI, and caching best practices.

### Video 2: Stakeholder Recommendations & Personal Reflection
1. **Executive Value (60s):** Present the **government-stakeholder executive summary** framing (`docs/executive_summary.md`) while transparently noting Nassau Candy Distributor is a private-sector commercial distributor — highlighting freight efficiency (`-51.18%` modeled distance), balanced regional manufacturing utilization, and immediate commercial wins (`Kazookles` `7.7%` margin, Q4 surge staffing, Ship-Mode SLA review, ERP cleanup).
2. **Why Honesty Matters (45s):** Explain the `15/75` positivity violation and why distinguishing *observed facts* from *scenario assumptions* prevents costly policy or capital mistakes.
3. **Data Request & Next Steps (45s):** Walk through `docs/data_request_checklist.md` (carrier rate cards, actual origin dispatch logs, plant capacities).
4. **Personal Learning Reflection (30s):** Key technical and analytical skills strengthened during the project.
