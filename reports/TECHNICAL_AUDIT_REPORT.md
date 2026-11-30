# Technical Audit & Synchronization Report (`v2.0.0-sync`)

**Target Project (Revised Single Source):** `C:\Users\tharu\.gemini\antigravity\scratch\rainfall-risk-dashboard-revised`
**Original Baseline (Preserved Untouched):** `C:\Users\tharu\.gemini\antigravity\scratch\rainfall-risk-dashboard`
**Paper Authors:** S. Tharun Sai (Reg. No.: `12410865`, `tharunsiddha@gmail.com`) & Shubank Bhatnagar (Reg. No.: `12403816`, `shubankbhatnagar@gmail.com`), Lovely Professional University, India.

---

## 1. Audited Architecture Map (Source Code to Paper Binding)

| Layer | Module / Artifact | Exact Responsibility & IEEE Paper Section Mapping |
|---|---|---|
| **Single Source Config** | `config/project_config.py` | Centralizes seeds (`42`, bootstrap `1000..1099`), `13/16/18` schemas, `CLASS_MAPPING` (`<64.5` vs `>=64.5`), `XGB_*` hyperparameters, `assign_region`, `assign_season`, `ARCHIVE_NATURAL_13FEAT`, and `LITERATURE_LSTM_REFERENCE` (Sections III, IV, VI) |
| **Frozen Splits** | `build_dataset_manifest.py`, `data/dataset_manifest.json` | Builds & SHA-256 hashes `52,500` train (`2015–2021`), `7,500` val (`2022`), `15,000` test (`2023–2024`, `3,269` pos, `21.79%`) parquet manifests (Section III.A, Table I) |
| **Feature & Causal Layer** | `utils/feature_engineering.py` | Enforces exact `18`-feature order, `X(T) -> Rainfall(T+1)` causal lag bounds, cumulative monsoon clamping, and input validator rejecting 13 invalid/leakage patterns (Section III.B, Table II) |
| **Metrics Engine** | `utils/metrics_engine.py` | Single computation engine for Acc, Prec, Rec, F1, F2, ROC-AUC, PR-AUC, FAR, RMSE, MAE, MSE/Brier, 10-bin ECE, Normal + Percentile + jackknife BCa CIs (Section IV.B–C) |
| **Training & Evaluation** | `train_and_evaluate.py` | Reproduces archive eval, `13f/16f/18f` common-manifest ablation, `RF` & persistence baselines, `B=100` UQ, `15k` TreeSHAP, 8 multiclass tuning runs, and regional/seasonal breakdowns into `model/*.json` & `model/*.csv` (Sections IV–V) |
| **Dashboard UI** | `app.py`, `utils/model_loader.py`, `utils/visualizations.py`, `pages/*.py` | Renders all 7 Streamlit views solely from verified `model/*.json` & `model/*.csv` artifacts with confirmed vs. watch CI gating (Section VI) |
| **Automated Paper Pipeline** | `paper/generate_figures_revised.py`, `paper/build_ieee_paper_revised.py`, `paper/audit_paper_revised.py` | Generates Figs. 1–3 and compiles `Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Revised.{docx,pdf}` dynamically from `model/` JSON/CSV files with zero table cell-wrap & checksum assertions |
| **Verification Suite** | `test_audit.py` | 17-point automated check suite covering imports, artifact completeness, 18-feature schema, SHA-256 manifests, leakage rejection, UQ gating, TreeSHAP, checksums, AST checks, and `.docx` parity |

---

## 2. Mandatory Classification Report (Categories A–D)

### A. What Was Corrected

1. **Separated Confounded Test Distributions & Produced Fair Common-Manifest Ablation:**
   - **Baseline Gap:** The baseline paper compared the `13`-feature model solely on `3,627,499` unstratified nationwide rows (`0.63%` prevalence, `PR-AUC 0.1205`) against `16`- and `18`-feature benchmarks evaluated on `15,000` stratified rows (`21.79%` prevalence), obscuring how much of the PR-AUC rise came from base-rate shift rather than feature additions.
   - **Correction:** Preserved the Phase 1 `13`-feature artifacts verbatim under `model/archive_13feat/`, documented the `3,627,499`-row log transparently (`model/archive_natural_13feat.json`), and evaluated both the archived `13`-feature model (`t=0.8636` & val-tuned `t=0.2300`) and retrained in-domain `13f`, `16f`, and `18f` models on the identical SHA-256 `15,000`-row manifest (`feature_ablation_metrics.json`, Table III, Fig. 1).

2. **Eliminated Unexecuted Benchmark Claims & Separated Literature Benchmarks:**
   - **Baseline Gap:** `pages/model_info.py` listed `"LightGBM Benchmark (13 Features)"` and `"CatBoost Benchmark (13 Features)"` that were not trained in code, and `model/final_metrics.json` placed `lstm` metrics (`91.20%` accuracy from Kumar et al. [1] Table 4 Bihar experiments) inside `paper_comparative_benchmarks`.
   - **Correction:** Removed unexecuted benchmark placeholders and segregated direct same-manifest models (`XGBoost 18f`, `RF t=0.50`, `RF t=0.30`, `Lag-1 Persistence` in Table VI) from `LITERATURE_LSTM_REFERENCE` (Kumar et al. [1]).

3. **Upgraded Bootstrap Uncertainty from `B = 5` Mismatched Trees to `B = 100` Matching-Architecture Replicates:**
   - **Baseline Gap:** `model/uncertainty_quantifier.pkl` originally contained only `5` estimators (`n_estimators = 80, max_depth = 5`), mismatched with production (`120` trees, `max_depth = 6`), using Normal approximation bounds only.
   - **Correction:** Fitted `B = 100` replicates (`seeds 1000..1099`) matching production hyperparameters (`120` trees, depth `6`, bootstrap-specific `scale_pos_weight`). Added Normal, empirical Percentile, and 20-group jackknife BCa intervals (`bootstrap_uq_validation.json`). Validated two-tier gating (`CI_lower >= 0.50`) raising precision from `55.18%` across `5,638` raw alerts to `59.29%` on `4,724` Confirmed Alerts (vs. `33.92%` on `914` Precautionary Watches), while explicitly documenting that intervals measure epistemic model dispersion rather than frequentist Bernoulli coverage guarantees.

4. **Replaced Hardcoded Stale SHAP / Split-Gain Numbers with Exact 15k TreeSHAP:**
   - **Baseline Gap:** `pages/analytics.py` and the baseline `.docx` cited stale values (`day_of_year mean |SHAP| = 0.312` and `rain_14day_sum = 0.2828`) rather than live 18-feature attributions.
   - **Correction:** Extracted exact TreeSHAP via `pred_contribs=True` over all `15,000` test records (`rain_14day_sum = 2.022`, `humidity_pct = 1.463`) alongside exact split gain (`humidity_pct = 0.4334`, `rain_14day_sum = 0.3593`) in `model/shap_and_importance.json` (Fig. 3, Section V.E).

5. **Enforced Non-Overlapping Geographic & Seasonal Stratifications and Honest Seasonal Limitations:**
   - **Baseline Gap:** `regional_test_results.csv` labeled `"Indo-Gangetic & East (22–28°N)"` ambiguously alongside `"Western Arid Belt (22–28°N, <75°E)"`, and `pages/india_map.py` used custom station region labels.
   - **Correction:** Implemented mutually exclusive `assign_region(lat, lon)` (`>=75°E` vs `<75°E`) and `assign_season(month)` in `config/project_config.py`, wired `india_map.py` and evaluation scripts to them, verified exact sums (`15,000` rows, `3,269` events matching Binary `TP+FN` and Multiclass `C4+C5+C6`), and highlighted poor Post-Monsoon (`4.08%` recall) and Winter (`0.00%` recall) generalization.

6. **Enforced Causal `X(T) -> Rainfall(T+1)` Validation, Input Alignment, and Operational Forecast Framing:**
   - **Correction:** Added `utils/feature_engineering.py` schema/monotonic/bounds/leakage validation (13 negative test cases passing), aligned `pages/prediction.py` Mumbai preset (`elev=43.2 m`, `csr=1602.7 mm`), added prediction-time NWP-vs-observation disclosures across the UI and Section III.B/VII, and explicitly synchronized hyperparameter claims (`120` trees, no `early_stopping_rounds`, training-only IQR bounds in `iqr_bounds.json`).

---

### B. What Could Not Be Corrected Due to Missing Data / Unavailable Sources

1. **Full 18-Variable Gridded Nationwide Evaluation (`3,627,499` / `18.13M` Rows):** Complete daily historical meteorological covariates (`temp_c`, `humidity_pct`, `wind_speed_kmh`) and terrain elevation fields paired with every raw 0.25° IMD coordinate across all `4,964` grid cells (`2015–2024`) are not present locally on disk. Consequently, natural-prevalence (`~0.63%`) evaluation of the finalized `18`-feature model could not be executed locally and remains explicitly documented as an open scope limitation in Section VII.
2. **Missing Raw Archive Accuracy & FAR in External `3.627M` Summary:** Original external logs for the `3,627,499`-row Phase 1 natural-archive run preserved `ROC-AUC = 0.90132`, `PR-AUC = 0.12047`, `Recall = 32.95%`, `Precision = 10.20%`, and `F2 = 0.22782`, without serializing raw thresholded accuracy or FAR; therefore Table III transparently marks those two archive cells as `N/R` rather than backfilling unrecorded counts.
3. **True Operational T-Time NWP Re-Forecast Archive:** Because archived daily Day-T NWP forecast runs issued ahead of Day $T+1$ are not included in the workspace, the `75,000`-row multi-variable benchmark pairs causal antecedent rainfall lags (up to Day $T$) with target-window atmospheric state (`temp_c`, `humidity_pct`, `wind_speed_kmh`). Both Section III.B and UI View 2 explicitly categorize these results as retrospective / NWP-conditioned classification requiring operational NWP forecasts at Day $T$ in live deployment.
4. **External Bihar Dataset (`Kumar et al. [1]`):** Raw data from Kumar et al. [1] (`Informatica 49(2), 2025`) is external to this repository; their Table 4 metrics (`LSTM = 91.20%`, `XGBoost = 94.5%`, `RF = 89.7%`) are cited strictly as literature context rather than reproduced on their dataset.

---

### C. What Was Independently Reproduced & Verified in `v2.0.0-sync`

- Generated frozen `benchmark_train_52500.parquet`, `benchmark_val_7500.parquet`, and `benchmark_test_15000.parquet` manifests with SHA-256 verification (`build_dataset_manifest.py`).
- Executed full training, validation calibration, and multi-model benchmarking via `train_and_evaluate.py`, reproducing binary metrics (`82.10%` test Acc, `82.81%` val Acc, `0.9310` ROC-AUC, `0.7399` PR-AUC, `95.17%` Recall, `55.18%` Precision, `21.54%` FAR), `RF` & persistence comparators, `B = 100` bootstrap UQ (`mean_sigma = 0.0208`, `59.29%` vs `33.92%` two-tier precision), `15k` TreeSHAP, 8 multiclass validation experiments, and calibrated `47.67%` (`7,150 / 15,000`) / `84.00%` Heavy+ test metrics.
- Generated publication figures (`fig1_common_ablation.png`, `fig2_confusion_matrix.png`, `fig3_feature_importance_shap.png`), compiled `Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Revised.docx`, verified `wraps=0` & exact checksums via `paper/audit_paper_revised.py`, exported 6-page PDF via MS Word COM, and visually inspected all 6 rendered PDF pages.
- Executed `test_audit.py` across all **17/17 checks** (imports, artifacts, schemas, SHA-256 splits, leakage rejection, live inference, confusion trace, UQ tiers, regional/seasonal sums, TreeSHAP, ablation separation, registry checksums, AST static checks, and `.docx` parity).

---

### D. Claims Requiring Author Verification Before External Submission

1. **External Phase 1 Archive Provenance:** Before submission, authors should verify against their original colab/cluster training logs that the external Phase 1 `3,627,499`-row test log constants preserved in `config/project_config.py` (`ARCHIVE_NATURAL_13FEAT`) and `model/archive_natural_13feat.json` match the archived run submitted to reviewers.
2. **Target Journal / Conference Formatting:** The revised manuscript adheres to standard two-column IEEE formatting (`Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Revised.docx` / `.pdf`). Authors should confirm institution-specific author header rules (affiliation format and registration IDs for `S. Tharun Sai` and `Shubank Bhatnagar`) prior to camera-ready upload.
3. **Operational Deployment Lead Time Assumptions:** Authors should confirm with their target meteorological stakeholders that live inference supplies calibrated Day $T+1$ NWP surface covariates (`temp_c`, `humidity_pct`, `wind_speed_kmh`) when issuing alerts at Day $T$.
