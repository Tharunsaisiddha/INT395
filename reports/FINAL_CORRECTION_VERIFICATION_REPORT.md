# Final Technical Correction Verification Report (`v2.0.0-sync`)

**Revised Project Workspace:** `C:\Users\tharu\.gemini\antigravity\scratch\rainfall-risk-dashboard-revised`
**Preserved Original Baseline Repository:** `C:\Users\tharu\.gemini\antigravity\scratch\rainfall-risk-dashboard` *(untouched)*
**Preserved Prior Revised Paper:** `paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Revised.{docx,pdf}` *(untouched)*
**Final Editable Source Document:** `paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Final.docx` (`359,347` bytes)
**Final Compiled PDF Paper:** `paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Final.pdf` (`6` pages, `694,463` bytes)

---

## 1. Item-by-Item Closure Verification Against All 6 Audit Points

| Audit Point | Root Issue Identified | Code & Paper Fix Applied | Verified Status |
|---|---|---|---|
| **1. Bootstrap Uncertainty & BCa Math** | (a) Previous `train_and_evaluate.py` jackknife deleted bootstrap estimator subsets rather than training-data folds; `compute_single_point_ci` lacked jackknife acceleration; no tie-correction in `z0`.<br>(b) Paper previously interpreted `98.71%` / `99.11%` as "confirming unbiased centering" and risked conflating prediction dispersion with total outcome uncertainty. | Replaced pseudo-jackknife with `G = 20` `StratifiedKFold` leave-one-fold-out training jackknife (`model/jackknife_estimators.pkl`, `mean |a| = 0.0223`), added tie-corrected `z0` in `utils/metrics_engine.py`, wired live `G=20` BCa into `pages/prediction.py`, quantified observed $Y \in \{0,1\}$ bin calibration (`0.2%` to `80.5%`), and clarified that `98.71%`/`99.11%` verify point-in-ensemble agreement—never empirical 95% outcome coverage. | Verified in `utils/metrics_engine.py`, `model/bootstrap_uq_validation.json`, `pages/prediction.py`, `pages/model_info.py`, Sections IV.B & V.B |
| **2. Forecasting Terminology & Provenance** | Abstract & prose occasionally compressed target-window NWP-conditioned classification into "forecasting" without foregrounding issue-time availability requirements. | Explicitly distinguished **retrospective NWP-conditioned classification** from **operational next-day forecasting** (which requires calibrated NWP covariates valid for $T+1$ issued at $T$). Added input-provenance selector & `forecast_regime` / `atmospheric_source` rejection rule in `utils/feature_engineering.py` and `pages/prediction.py`, and qualified Abstract, Sections I, III.B, VII, VIII, and Table II. | Verified across Abstract, Sections I, III.B, VII, VIII, Table II, `pages/prediction.py`, `pages/overview.py`, `test_audit.py` `[6/17]` |
| **3. Seasonal Evaluation & 12-Anchor Sampling** | (a) Zero-positive Pre-Monsoon (`0 / 3,750`) and zero-alert Winter (`0 / 0` alerts across `1 / 3,125` events) showed `0.0000` / `0.00%`.<br>(b) Season sample asymmetry (`6,250`, `1,875`, `3,750`, `3,125`) lacked leap-year DOY explanation. | Replaced undefined `0/0` metrics cleanly with `N/A` in `train_and_evaluate.py`, `model/seasonal_test_results.csv`, `utils/visualizations.py`, `pages/seasonal.py`, and paper Table VII. Documented 12 annual anchor days `[15, 45, 75, 105, 135, 165, 185, 205, 225, 245, 285, 335]` across non-leap 2023 (DOY 335 = Dec 1) and leap 2024 (DOY 335 = Nov 30), verifying `15,000` obs / `3,269` events. | Verified in `model/seasonal_test_results.csv`, `pages/seasonal.py`, `paper/audit_paper_final.py`, `test_audit.py` `[12/17]`, Sections III.A & V.E, Table VII |
| **4. Feature Terminology Consistency** | Paper Abstract & text used `"13 precipitation lags"` while schema contains `lat`, `lon`, 7 precip features, and 4 calendar terms. | Standardized wording across code, config, UI, Abstract, Sections I, III.A, V.A, VII, and VIII to **`"13 precipitation and calendar predictors"`**, with `16` (+ target-window surface temp, RH, wind) and `18` (+ elevation, seasonal accumulation). | Verified via automated negative check in `audit_paper_final.py` & `test_audit.py` `[17/17]` |
| **5. Reproducibility & Artifact Integrity** | Needed end-to-end verification of `jackknife_estimators.pkl`, SHA-256 splits, 17-point suite, and elimination of unverified claims. | Executed updated `train_and_evaluate.py`, `audit_paper_final.py`, `test_audit.py` (`17/17` passes including 14 leakage/bound rejections and DOCX parity), and live `streamlit.testing.v1.AppTest` on `app.py` + all 7 pages. | Verified via `python test_audit.py`, `python paper/audit_paper_final.py`, and `AppTest` |
| **6. Final Cross-Consistency & Layout** | Table I (`C0..C6`) previously split row `C0` across Page 2 columns; natural `0.63%` vs stratified `21.79%` separation checked end-to-end. | Added short-table `keep_next` grouping keeping Table I intact on Page 2 Column 2 (`wraps=0`), preserved all valid results, authors, references `[1]–[12]`, figures Figs. 1–3, and exported & inspected all 6 rendered PDF pages. | Visual PDF inspection across Pages 1–6 confirmed cleanly |

---

## 2. Final Reproducibility & Checksum Ledger

- **SHA-256 Dataset Manifest (`data/dataset_manifest.json`):**
  - `benchmark_train_52500.parquet` (`2015–2021`, `52,500` rows, `11,224` positives): `644e2868b554e60015ae0ef0cf6587d13d6dc38a8dc96335bdb5f93d8b5eb7c3`
  - `benchmark_val_7500.parquet` (`2022`, `7,500` rows, `1,629` positives): `9c0b7d713d6a78b538adb59357e2ff3b316fe8a120f4679bcda527b1da3bf433`
  - `benchmark_test_15000.parquet` (`2023–2024`, `15,000` rows, `3,269` positives): `01361efa97a62508be3138f7473ca504cd076b5e2a5238e999f09f25a61e882d`
- **Verified Checksums (`15,000` test observations / `3,269` heavy events $\ge 64.5\text{ mm}$):**
  - Binary `TP + FN = 3,111 + 158 = 3,269` (`Acc = 82.10%`, `Val Acc = 82.81%`, `PR-AUC = 0.7399`, `ROC-AUC = 0.9310`)
  - Multiclass calibrated `C4 + C5 + C6 = 945 + 970 + 1,354 = 3,269` (`Test Acc = 47.67%` [`7,150/15,000`], `Val Acc = 49.12%`, `Heavy+ Rec = 84.00%`)
  - Regions sum = `4,200 + 2,400 + 600 + 4,200 + 3,600 = 15,000` obs / `1,108 + 584 + 58 + 814 + 705 = 3,269` events
  - Seasons sum = `6,250 + 1,875 + 3,750 + 3,125 = 15,000` obs / `3,219 + 49 + 0 + 1 = 3,269` events (`Pre-Monsoon PR/Prec/Rec/F2 = N/A`; `Winter Prec = N/A`)
  - Bootstrap `B = 100` (`G = 20` jackknife BCa): `mean_sigma = 0.0208`, widths `0.0809` (Norm), `0.0776` (Pct), `0.0653` (BCa); point-in-ensemble agreement `98.71%` (Pct) / `99.11%` (BCa); Confirmed Alert observed precision `59.29%` (`N = 4,724`) vs. Precautionary Watch `33.92%` (`N = 914`).
