# Change Log: Baseline vs. Revised (`v2.0.0-sync`)

**Baseline Directory (Preserved Untouched):** `C:\Users\tharu\.gemini\antigravity\scratch\rainfall-risk-dashboard`
**Revised Directory (`v2.0.0-sync`):** `C:\Users\tharu\.gemini\antigravity\scratch\rainfall-risk-dashboard-revised`

---

## Summary of Architectural & Methodological Transitions

| Component | Baseline Repository State | Revised (`v2.0.0-sync`) Implementation |
|---|---|---|
| **Configuration & Schemas** | Decentralized constants repeated across training scripts, pages, and helpers | Centralized in `config/project_config.py` (`PROJECT_VERSION`, seeds, schemas `13`/`16`/`18`, `CLASS_MAPPING`, `assign_region`, `assign_season`, hyperparameters) |
| **Dataset Manifest** | Generated on-the-fly without persistent split manifests or SHA-256 verification | Frozen `data/benchmark_train_52500.parquet`, `benchmark_val_7500.parquet`, `benchmark_test_15000.parquet` + SHA-256 checksums in `data/dataset_manifest.json` via `build_dataset_manifest.py` |
| **Temporal Framing** | Unvalidated casual lag relationships in feature builders | Explicit `X(T) -> Rainfall(T+1)` enforcement & monsoon DOY clamp in `utils/feature_engineering.py`, rejecting 13 invalid/out-of-bounds/leakage test cases |
| **Feature Ablation** | `13`-feat metrics reported solely on `3.627M` archive rows (`0.63%` prev) vs `18`-feat on `15k` rows (`21.79%` prev) | Preserved `model/archive_13feat/*` evaluated on both `3.627M` natural log AND common `15k` manifest (`t=0.8636` & `t=0.2300`), plus in-domain `13f` vs `16f` vs `18f` common-manifest comparison |
| **Comparator Separation** | `final_metrics.json` placed Kumar et al. [1] Bihar `LSTM (91.20%)` in `paper_comparative_benchmarks`; `model_info.py` listed unexecuted `LightGBM` / `CatBoost` entries | Strictly separated local common-manifest comparators (`XGBoost 18f`, `Random Forest t=0.50`, `Random Forest t=0.30`, `Lag-1 Persistence`) from `LITERATURE_LSTM_REFERENCE`; removed unexecuted benchmark entries |
| **Bootstrap UQ** | `B = 5` estimators with mismatched shallower params (`n_estimators = 80, max_depth = 5`), Normal CIs only | Upgraded to `B = 100` matching-architecture replicates (`n_estimators = 120, max_depth = 6, seeds 1000..1099`); added empirical Percentile, jackknife BCa, & two-tier CI alert validation in `model/bootstrap_uq_validation.json` |
| **Metrics & Calibration** | Accuracy/AUC/F1/F2 without Brier/ECE calibration error or jackknife intervals | Centralized `utils/metrics_engine.py` computing Accuracy, Precision, Recall, F1, F2, ROC-AUC, PR-AUC, FAR, RMSE, MAE, MSE/Brier, 10-bin ECE, and vectorized CI intervals |
| **Explainability** | `pages/analytics.py` & paper hardcoded stale `day_of_year = 0.312` and `rain_14day_sum = 0.2828` | Extracted exact live `pred_contribs=True` TreeSHAP (`rain_14day_sum = 2.022`) and split gain (`humidity_pct = 0.4334`) across all `15,000` test records in `model/shap_and_importance.json` |
| **Geography & Seasons** | Overlapping text label `Indo-Gangetic & East (22–28°N)` vs `Western Arid (<75°E)` and mismatched station zones in `india_map.py` | Enforced mutually exclusive `assign_region(lat, lon)` (`>=75°E` vs `<75°E`) and `assign_season(month)` summing identically to `15,000` rows / `3,269` events |
| **Dashboard Views** | Stale Mumbai preset (`1150.0` vs `1602.7`), unverified hardcoded cards in places | Synchronized all 7 Streamlit views (`app.py`, `pages/*.py`, `utils/model_loader.py`, `utils/visualizations.py`) to Single-Source JSON/CSV artifacts and unified `Mumbai (csr=1602.7)` |
| **IEEE Research Paper** | Static manual script/DOCX containing mixed prevalence ablations, `B = 5` UQ, and `0.312` SHAP values | Automated `paper/generate_figures_revised.py`, `paper/build_ieee_paper_revised.py`, and `paper/audit_paper_revised.py` rendering directly from `model/*.json` & `model/*.csv`, exported cleanly to PDF via MS Word COM |
| **Verification Suite** | Basic smoke tests only | Extended `test_audit.py` with 17 end-to-end checks spanning schemas, SHA-256 manifests, causal leakage rejections, UQ gating, checksums, AST checks, and DOCX-to-code parity |

---

## Inventory of Created & Modified Files (`rainfall-risk-dashboard-revised`)

### Newly Added Files
- `config/__init__.py`, `config/project_config.py`
- `build_dataset_manifest.py`, `train_and_evaluate.py`
- `data/benchmark_train_52500.parquet`, `data/benchmark_val_7500.parquet`, `data/benchmark_test_15000.parquet`, `data/dataset_manifest.json`
- `utils/__init__.py`, `utils/metrics_engine.py`
- `model/archive_13feat/*` (verbatim preserved Phase 1 baseline artifacts: `best_threshold.pkl`, `feature_columns.pkl`, `regional_test_results.csv`, `seasonal_test_results.csv`, `xgboost_final.pkl`)
- `model/archive_natural_13feat.json`, `model/bootstrap_uq_validation.json`, `model/jackknife_estimators.pkl`, `model/experiment_registry.json`, `model/feature_ablation_metrics.json`, `model/iqr_bounds.json`, `model/multiclass_tuning_experiments.json`, `model/shap_and_importance.json`
- `paper/generate_figures_revised.py`, `paper/build_ieee_paper_revised.py`, `paper/audit_paper_revised.py`, `paper/build_ieee_paper_final.py`, `paper/audit_paper_final.py`
- `paper/assets/fig1_common_ablation.png`, `paper/assets/fig2_confusion_matrix.png`, `paper/assets/fig3_feature_importance_shap.png`
- `paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Revised.{docx,pdf}` *(preserved)* and `paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Final.{docx,pdf}`
- `reports/TECHNICAL_AUDIT_REPORT.md`, `reports/EXPERIMENT_RESULTS_SUMMARY.md`, `reports/CHANGELOG.md`, `reports/FINAL_CORRECTION_VERIFICATION_REPORT.md`

### Refactored / Synchronized Files
- `requirements.txt`, `app.py`, `test_audit.py`
- `utils/feature_engineering.py`, `utils/model_loader.py`, `utils/visualizations.py`
- `pages/__init__.py`, `pages/overview.py`, `pages/prediction.py`, `pages/india_map.py`, `pages/analytics.py`, `pages/regional.py`, `pages/seasonal.py`, `pages/model_info.py`
- Re-generated Single-Source model artifacts: `model/xgboost_final.pkl`, `model/xgboost_multiclass.pkl`, `model/uncertainty_quantifier.pkl`, `model/best_threshold.pkl`, `model/feature_columns.pkl`, `model/multiclass_feature_columns.pkl`, `model/final_metrics.json`, `model/multiclass_metrics.json`, `model/multiclass_calibrated_metrics.json`, `model/multiclass_class_mapping.json`, `model/regional_test_results.csv`, `model/seasonal_test_results.csv`.

---

## Submission Scientific & IEEE-Format Audit Pass (Target 1–8 Synchronization)

- **Preserved Prior Artifacts Untouched:** `C:\Users\tharu\.gemini\antigravity\scratch\rainfall-risk-dashboard`, `paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Revised.{docx,pdf}`, and `paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Final.{docx,pdf}`.
- **Provenance & Issue-Time Metadata (`build_dataset_manifest.py`, `data/dataset_manifest.json`, `train_and_evaluate.py`, `model/*.json`):** Replaced ambiguous NWP wording with explicit disclosure that `temp_c`, `humidity_pct`, and `wind_speed_kmh` are synthetically simulated target-day ($T+1$) physically coupled covariates (`generate_multi_variable_benchmark(seed=42)`), and defined post-closure Day-$T$ 24-h accumulation `t_issue`.
- **Threshold-Controlled Feature Ablation (`train_and_evaluate.py`, `model/feature_ablation_metrics.json`, `pages/model_info.py`):** Computed common-15k `fixed_threshold_050` (`t=0.5000`) and `matched_val_recall_95` (`>=95.0%` 2022 validation recall) benchmarks alongside validation-tuned $F_{1.5}$ cutoffs.
- **Cost-Sensitive Class-Score Reweighting Naming (`model/multiclass_calibrated_metrics.json`, `model/multiclass_tuning_experiments.json`, `pages/prediction.py`, `pages/analytics.py`):** Distinguished argmax class-score reweighting (`m = [0.85, 1.25, 1.20, 1.15, 1.25, 1.35, 1.40]`) from probability calibration and serialized the exact discrete 2022 multi-objective selection rule.
- **Submission IEEE Paper & Parity Audit (`paper/build_ieee_paper_submission.py`, `paper/audit_paper_submission.py`, `paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Submission.{docx,pdf}`, `test_audit.py`):** Fixed Table V (`OVR ROC-AUC` = `0.9314 Heavy+`, `OVR PR-AUC` = `0.7410 Heavy+`) + separated Table V-B (`Acc`, `Trace`, `Heavy+ Rec/Prec`, `C0 Dry Rec`), added Table III-B (threshold-controlled ablations), clarified 12-anchor sampling & `N/A` zero-denominator rates in Table VII, removed unverified corpus/NWP phrasing, and polished typography cleanly into 6 balanced IEEE two-column pages with no split captions or orphan table footnotes.
- **Documentation (`reports/SUBMISSION_AUDIT_REPORT.md`, `reports/EXPERIMENT_RESULTS_SUMMARY.md`):** Recorded verified changes and explicit repository boundaries/unverified claims.
- **Interactive Binary & 7-Class UI Prediction Fix (`pages/prediction.py`, `test_audit.py`):** Replaced `getattr(model, "feature_names_in_", None) or ...` (which raised `ValueError: The truth value of an array with more than one element is ambiguous` on XGBoost NumPy `ndarray` attributes for both Binary and 7-Class prediction clicks) with `_resolve_feature_cols(model, fallback)` using explicit `is not None`, and added live `AppTest` Binary and 7-Class button-click checks to `test_audit.py`.
