# Deployment & Final Submission Guide

Everything in this repository is ready for public GitHub hosting, Streamlit Community Cloud deployment, and final rubric submission.

---

## 1. Publish to a Public GitHub Repository

1. Create a new **public** empty repository on GitHub (e.g., `nassau-candy-optimizer`).
2. Run inside `d:\anti_backup\PROJECT3`:
   ```powershell
   git remote add origin https://github.com/<YOUR_USERNAME>/nassau-candy-optimizer.git
   git push -u origin main
   ```
3. Verify the **GitHub Actions CI** badge turns green (`.github/workflows/ci.yml` runs `pytest -v` on Python 3.12).

*(Note: `models/random_forest.joblib` is ~6.7 MB, well under GitHub's 100 MB file limit. `.venv/` is excluded via `.gitignore`.)*

---

## 2. Deploy Live on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app → Deploy a public app from GitHub**.
3. Configure:
   - **Repository:** `<YOUR_USERNAME>/nassau-candy-optimizer`
   - **Branch:** `main`
   - **Main file path:** `app/app.py`
   - **Advanced settings → Python version:** `3.12`
4. Click **Deploy**.
5. Once live, copy the public URL (`https://<app-name>.streamlit.app`) and paste it into `README.md`.

### Demo Tip for Reviewers
- On **Optimization Simulator**, open the left sidebar **Assumptions Drawer** and set **Reassignment Penalty = `$0.45/unit`** to show a sloped **Speed-vs-Cost Pareto Frontier**.
- Toggle **Single-Source per SKU (MIP)** to demonstrate live switching between **`GLOP` LP** and **`SCIP` Binary MIP**.

---

## 3. Internship Feedback Video Outlines (If Required by Rubric)

If your program requires **two separate student-recorded videos**, keep each crisp (`2–4 min`):

### Video 1: Technical Walkthrough & Forensic Findings
1. **Problem & Dataset Audit (45s):** Show the Executive Overview banner; highlight the synthetic `+2,000d` / collapsed-year date corruption and `'Wonka Bar -Scrumdiddlyumptious'` typo caught via `Product ID` join.
2. **Statistical & ML Proof (60s):** Show ANOVA `η²` (`Ship Mode = 67.37%`, `Factory = 0.13%`), `r = 0.00316` (`p = 0.75`), and `ML Lead-Time Lab` where the 4-level `Ship-Mode Baseline` beats LR, RF, and GBR on `TimeSeriesSplit` & 2024 holdout.
3. **OR-Tools Optimization & Risk (60s):** Live toggle `GLOP` vs. `SCIP`, adjust `α` & Reassignment Penalty = `$0.45/u` on the Pareto curve, show Monte Carlo stability & break-even penalty (`$0.60/u`).
4. **Engineering Quality (15s):** Mention `pytest` suite, GitHub Actions CI, and caching best practices.

### Video 2: Business Recommendations & Personal Reflection
1. **Executive Value (60s):** Frame for Nassau Candy executives (not government stakeholders): immediate wins (`Kazookles` `7.7%` margin, Q4 surge staffing, Ship-Mode SLA review, ERP cleanup).
2. **Why Honesty Matters (45s):** Explain the `15/75` positivity violation and why distinguishing *observed facts* from *scenario assumptions* prevents costly real-world mistakes.
3. **Data Request & Next Steps (45s):** Walk through `docs/data_request_checklist.md` (carrier rate cards, actual origin dispatch logs, plant capacities).
4. **Personal Learning Reflection (30s):** Key technical and analytical skills strengthened during the project.
