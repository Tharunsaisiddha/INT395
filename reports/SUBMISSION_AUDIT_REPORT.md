# Final Scientific & IEEE-Format Audit Report (`Submission`)

**Target Paper:** *Localized Heavy-Rainfall Risk and Multi-Tier Intensity Prediction Across India Using Regularized XGBoost and Bootstrap Uncertainty Quantification*  
**Submission Artifacts:**  
- Editable Source Builder: [`paper/build_ieee_paper_submission.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/paper/build_ieee_paper_submission.py)  
- Parity Audit Script: [`paper/audit_paper_submission.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/paper/audit_paper_submission.py)  
- Editable Manuscript (`.docx`): [`paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Submission.docx`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Submission.docx) (`361,425` bytes)  
- Submission PDF (`.pdf`): [`paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Submission.pdf`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Submission.pdf) (`702,203` bytes, **6 balanced IEEE two-column pages**)  

**Preserved Baseline & Prior Revisions (Untouched):**
- `C:\Users\tharu\.gemini\antigravity\scratch\rainfall-risk-dashboard`
- `paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Revised.{docx,pdf}`
- `paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Final.{docx,pdf}`

---

## 1. Exact Corrections Applied Across Targets 1–8

### Target 1 — Meteorological Data Provenance
- **Finding in Source Code:** Inspection of [`build_dataset_manifest.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/build_dataset_manifest.py) confirmed `temp_c`, `humidity_pct`, and `wind_speed_kmh` across the `75,000`-row chronological benchmark (`seed=42`, `625` spatial coordinates) are synthetically simulated target-day ($T+1$) physically coupled covariates rather than archived NWP forecasts issued at Day $T$ or observed multi-variable weather grids.
- **Updates Made:**
  - Replaced `"retrospective NWP-conditioned classification"` and ambiguous NWP phrasing across [`data/dataset_manifest.json`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/data/dataset_manifest.json), [`model/final_metrics.json`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/model/final_metrics.json), [`pages/overview.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/pages/overview.py), [`pages/prediction.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/pages/prediction.py), [`reports/EXPERIMENT_RESULTS_SUMMARY.md`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/reports/EXPERIMENT_RESULTS_SUMMARY.md), and the submission paper (Abstract, Sections I, III-A, III-B, VII, VIII) with **target-day-conditioned classification on synthetic physically coupled atmospheric fields**.
  - Strictly separated the preserved Phase 1 natural-distribution baseline archive of `13` precipitation and calendar predictors (`3,627,499` unstratified 2023–2024 IMD grid rows, `22,978` positives, `0.6334%` prevalence, PR-AUC `0.1205`) from the `75,000`-row synthetic-coupled benchmark (`52,500` train / `7,500` val / `15,000` test at `21.79%` prevalence, `3,269` positives).

### Target 2 — Explicit Issue-Time Definition & Causal Availability
- **Updates Made:**
  - Defined prediction issue time `t_issue` immediately post-closure of the Day-$T$ 24-h rainfall accumulation window (e.g., after synoptic `08:30 IST / 23:59` Day-$T$ close) and strictly prior to target window $T+1$ in `data/dataset_manifest.json`, `model/final_metrics.json`, `pages/prediction.py`, Table II, and Section III-B.
  - Explicitly documented that antecedent variables (`rain_lag_1` on Day $T$ through `rain_lag_3`, rolling sums, and `cumulative_seasonal_rain`) are completely observed only after Day-$T$ closure; earlier sub-daily issuance during Day $T$ would require shifting `rain_lag_1` back to Day $T-1$.

### Target 3 — Table V Header/Metric Alignment & Table V-B Separation
- **Correction:** Removed overall accuracy values (`56.83%` Test Acc and `58.67%` Val Acc) that previously sat underneath `OVR ROC-AUC` and `OVR PR-AUC` columns in Table V.
- **Result in Submission Paper (Page 4):**
  - **Table V** now places threshold-free `0.9314 Heavy+` and `0.7410 Heavy+` directly under `OVR ROC-AUC` and `OVR PR-AUC` for both `Cost-Reweighted Aggregate` and `Raw Softmax Aggregate` rows, with an italic footnote confirming per-class probabilities and threshold-free OVR metrics remain invariant under argmax multipliers.
  - **Table V-B** cleanly separates decision-rule comparison metrics: `2022 Val Acc` (`58.67%` raw vs `49.12%` reweighted), `2023–24 Test Acc` (`56.83%` vs `47.67%`), `Matrix Trace` (`8,524 / 15,000` vs `7,150 / 15,000`), `Heavy+ Rec (C4–6)` (`75.74%` vs `84.00%`), `Heavy+ Prec.` (`62.76%` vs `59.14%`), and `C0 Dry Rec.` (`69.38%` vs `54.89%`).

### Target 4 — Multiclass Cost-Sensitive Class-Score Reweighting Clarification
- **Updates Made:**
  - Renamed `"calibrated"` decision-rule labels in [`model/multiclass_calibrated_metrics.json`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/model/multiclass_calibrated_metrics.json), [`model/multiclass_tuning_experiments.json`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/model/multiclass_tuning_experiments.json), [`pages/prediction.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/pages/prediction.py), [`pages/analytics.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/pages/analytics.py), and Sections IV-C / V-C to **cost-sensitive class-score reweighting** (`argmax_c (m_c * P(y=c|x))`), explicitly distinguishing it from probability calibration.
  - Documented the exact 2022 discrete validation selection objective (`Heavy+ recall >= 85% [85.6%]`, `C1 >= 20% [23.0%]`, `C2 >= 14% [14.0%]`, `Val Acc >= 49% [49.12%]`) and explained mechanically why downweighting dominant dry class `C0` (`9,601 / 15,000 = 64.01%`, `m0 = 0.85`) eliminates `1,391` dry true-negative classifications (`6,661 -> 5,270`, accounting for `56.83% -> 47.67%` accuracy drop) while raising combined Heavy+ recall (`75.74% -> 84.00%`).

### Target 5 — Threshold-Controlled Binary Feature Ablation (`Table III-B`)
- **Code & Artifact Addition:** Extended [`train_and_evaluate.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/train_and_evaluate.py) and [`model/feature_ablation_metrics.json`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/model/feature_ablation_metrics.json) with common-15k `fixed_threshold_050` (`t = 0.5000`) and `matched_val_recall_95` (`>=95.0%` 2022 validation recall) evaluations, and exposed both tables in [`pages/model_info.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/pages/model_info.py).
- **Verified Results (Table III-B, `N = 15,000` test):**
  - At fixed `t = 0.5000`: `In-Domain 13-Feat` (`Acc=81.17%`, `Rec=97.00%`, `FAR=23.25%`), `16-Feat` (`81.67%`, `96.60%`, `22.49%`), `18-Feat` (`81.76%`, `96.27%`, `22.28%`); `Archive 13-Feat` (`76.09%`, `72.90%`, `23.02%`).
  - At matched `>=95.0%` 2022 validation recall: `Archive 13-Feat` (`Cut=0.104`, ValRec `95.03%`, TestAcc `63.89%`, TestRec `95.93%`, Prec `37.24%`, FAR `45.04%`, F2 `0.7294`), `In-Domain 13-Feat` (`Cut=0.571`, ValRec `95.03%`, TestAcc `81.87%`, TestRec `94.43%`, Prec `54.88%`, FAR `21.63%`, F2 `0.8254`), `16-Feat` (`Cut=0.561`, ValRec `95.03%`, TestAcc `82.40%`, TestRec `94.25%`, Prec `55.68%`, FAR `20.90%`, F2 `0.8278`), `18-Feat` (`Cut=0.553`, ValRec `95.09%`, TestAcc `82.45%`, TestRec `94.00%`, Prec `55.78%`, FAR `20.77%`, F2 `0.8267`).

### Target 6 — Seasonal 12-Anchor Sampling & `N/A` Preservation
- Clarified across Sections III-A, V-E, VII, Table VII, [`pages/seasonal.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/pages/seasonal.py), and [`reports/EXPERIMENT_RESULTS_SUMMARY.md`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/reports/EXPERIMENT_RESULTS_SUMMARY.md) that annual coverage samples `12` discrete anchor DOYs (`[15, 45, 75, 105, 135, 165, 185, 205, 225, 245, 285, 335]`) rather than continuous `365`-day series (with DOY `335` mapping to Dec 1 in `2023` Winter and Nov 30 in leap-year `2024` Post-Monsoon), and preserved `N/A` for undefined `0/0` metrics (`Pre-Monsoon PR-AUC/Prec/Rec/F2`, `Winter Prec`).

### Target 7 — Reproducibility, SHA-256 Parity, & Claim Removal
- Updated [`test_audit.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/test_audit.py) (`17` automated checks covering SHA-256 split digests `644e2868...` / `9c0b7d71...` / `01361efa...`, `fixed_threshold_050`, `matched_val_recall_95`, `Submission.docx` forbidden-phrase screening, `B=100` + `G=20` jackknife bounds, and exact `3,269` event sums) and [`paper/audit_paper_submission.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/paper/audit_paper_submission.py).
- Removed unsupported claims (`"18.13 million daily observations"`, `"retrospective NWP-conditioned classification"`, `"ERA5"`, and ungrounded empirical 95% outcome coverage claims) from the submission paper and parity audit.

### Target 8 — IEEE Two-Column Presentation Polish
- Adjusted table-row `keepNext` logic (`(ri == len(rows) - 1) and bool(note)`), paragraph/table spacing, and Fig. 3 width (`5.45 in`) in `paper/build_ieee_paper_submission.py`.
- Visually verified all **6 pages** of `Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Submission.pdf`: zero table/footnote splits (Table III-B + footnote intact on Page 3), Fig. 3 graphic + caption paired cleanly on Page 5, zero header text wraps (`wraps=0`), and all 12 IEEE references cleanly balanced within Page 6.

---

## 2. What Could Not Be Verified / Repository Boundaries

1. **Real Daily Observed Multi-Variable Grids (`4,964` India Grid Cells):** Only a preserved summary log for `3,627,499` unstratified 13-predictor Phase 1 IMD records exists (`model/archive_natural_13feat.json`); full historical daily observed multi-variable weather grids (`temp_c`, `humidity_pct`, `wind_speed_kmh`) across India are not stored locally, so real-world 18-feature accuracy cannot be verified without external gridded meteorological records.
2. **Operational Day-$T$ NWP Forecast Error:** Archived real-time NWP forecasts valid for $T+1$ issued at Day $T$ are absent from this repository; the `75,000`-row benchmark pairs antecedent precipitation with synthetically simulated target-day ($T+1$) coupled surface fields, so operational skill degradation under genuine NWP forecast error remains untested.
3. **18-Feature Evaluation at Natural `0.6334%` Prevalence:** All 13- vs 16- vs 18-feature ablations, random forest comparators, `B=100` dispersion, and 7-class experiments executed at `21.79%` benchmark prevalence; full 18-feature precision, PR-AUC, and FAR under unstratified ~`0.63%` daily prevalence remain unverified.
4. **Pre-Closure Sub-Daily Issuance (`rain_lag_1` Shift):** Operational issuance prior to closure of Day-$T$'s 24-h accumulation window would require lagging precipitation predictors to $T-1$, which was not separately benchmarked in code.
5. **Minor Preserved Metadata Field:** `model/final_metrics.json` retains `"archive_total_observations": 18130000` as an informational metadata integer referencing historical `4,964 x 3,652` cell-day span; UI cards, tests, and the submission paper cite only the directly verified `3,627,499`-row 2023–2024 Phase 1 archive log.
