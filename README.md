# Localized Heavy-Rainfall Risk and Multi-Tier Intensity Prediction Across India (`v2.0.0-sync`)

> **Course Project — INT 395** | **Lovely Professional University (LPU), India**  
> **Authors:** Tharun Sai (`12410865`) & Shubhank Bhatnagar (`12403816`) | **Faculty Mentor:** Blossom  
> **Live Dashboard:** [Streamlit Community Cloud](https://a5322ey7wykgd8zpeuskqg.streamlit.app/) | **Model Artifacts Release:** [`v2.0.0-sync`](https://github.com/Tharunsaisiddha/INT395/releases/tag/v2.0.0-sync)

An end-to-end, Single-Source-of-Truth machine learning system and 7-page interactive Streamlit dashboard for **daily heavy-rainfall risk alerting (`>= 64.5 mm/24 h`)** and **7-tier India Meteorological Department (IMD) intensity classification (`C0`–`C6`)**, featuring strict chronological splits, `B = 500` bootstrap + `G = 20` jackknife BCa prediction dispersion, exact `TreeSHAP` explainability, and an automated 17-point verification suite.

---

## Key Capabilities

- **Dual-Mode Risk & Intensity Prediction:**
  - **Binary Heavy-Rainfall Classifier (`>= 64.5 mm`):** Regularized XGBoost (`18` predictors) with validation-tuned `F1.5` decision threshold (`t* = 0.5300`).
  - **7-Class IMD Intensity Classifier (`C0`–`C6`):** `multi:softprob` XGBoost with clipped balanced sample weights `[0.2, 50.0]` and validation-selected cost-reweighted argmax multipliers `m = [0.85, 1.25, 1.20, 1.15, 1.25, 1.35, 1.40]`.
- **Epistemic Dispersion & Two-Tier Alert Gating (`B = 500` + `G = 20` BCa):**
  - `500` bootstrap XGBoost replicates (`seeds 1000–1499`) + `20`-fold stratified leave-one-fold-out jackknife acceleration `a(x)` compute Normal, Percentile, and BCa `95%` intervals over model-refit score dispersion.
  - Separates **Confirmed Alerts** (`p_hat >= 0.5300` and `CI_lower >= 0.50`) from **Precautionary Watches**.
- **Exact TreeSHAP Explainability:** Computed directly over all `15,000` test observations via `xgb.DMatrix(..., pred_contribs=True)` alongside split gain importance.
- **Single Source of Truth Architecture:** `config/project_config.py`, `data/dataset_manifest.json` (SHA-256 verified), `model/*.json`, `model/*.csv`, the 7-page Streamlit UI, automated figures, and IEEE paper/presentation builders all read from the exact same verified artifacts.

---

## Dual Data Provenance & Causal Framing

To prevent base-rate conflation and temporal leakage, two data sources are maintained strictly separately:

1. **Preserved Phase 1 Natural IMD Archive (13 Predictors):**
   - `3,627,499` unstratified `2023–2024` IMD `0.25°` grid records (`22,978` heavy events, **`0.6334%` prevalence**).
   - Uses only the **13 precipitation and calendar predictors** (`lat`, `lon`, 7 antecedent precipitation features, 4 deterministic calendar encodings).
2. **Frozen 75,000-Row Synthetic Physically Coupled Benchmark (`seed = 42`):**
   - `25×25` India bounding-box mesh (`625` overlapping grid points across `8.5°N–34.5°N × 70.0°E–95.0°E`) sampled over `12` annual anchor days (`SAMPLE_DAYS_OF_YEAR`).
   - **Strict Chronological Splits:**
     - **Train (`2015–2021`):** `52,500` rows
     - **Validation (`2022`):** `7,500` rows
     - **Test (`2023–2024`):** `15,000` rows (`3,269` positives, **`21.79%` prevalence**)
   - **Causal Ordering `X(T) → Rainfall(T+1)`:** All antecedent rainfall accumulations close on `issue_date = T` prior to `target_date = T + 1`. Because `temp_c`, `humidity_pct`, and `wind_speed_kmh` in the `75,000`-row benchmark are synthetically coupled target-day covariates and `target_rainfall_mm` is generated from those parameters, the `75,000`-row experiments validate **temporal surrogate-regime recoverability at fixed seen coordinates** rather than real-world NWP forecasting or unseen-station transfer.

---

## Synchronized 18-Feature Schema

| Group | Count | Features | Provenance / Role |
|---|---:|---|---|
| **Original Spatial & Calendar** | `6` | `lat`, `lon`, `month`, `day_of_year`, `month_sin`, `month_cos` | Static grid coordinates + deterministic `T+1` calendar |
| **Original Antecedent Rain** | `7` | `rain_lag_1`, `rain_lag_2`, `rain_lag_3`, `rain_3day_sum`, `rain_7day_sum`, `rain_14day_sum`, `rain_7day_mean` | Observed 24-h & rolling accumulations through Day `T` close |
| **Added Surface Meteorology (16-Feat)** | `3` | `temp_c`, `humidity_pct`, `wind_speed_kmh` | Synthetically simulated `T+1` covariates (require external NWP in live ops) |
| **Added Topo & Seasonal (18-Feat)** | `2` | `elevation`, `cumulative_seasonal_rain` | Terrain elevation estimator + June 1 (`DOY 152`) accumulation (clamped at `DOY 273`) |

Training-only IQR upper-bound winsorization (`Q3 + 3.0 × IQR`) is fitted strictly on `2015–2021` training rows (`model/iqr_bounds.json`), and `utils/feature_engineering.py` enforces `14` automated geographic, physical, rolling-window, and leakage-rejection checks.

---

## Verified Benchmark Results (`N = 15,000` Common Test Set)

### 1. Binary Classification & Feature Ablation

| Model / Evaluation Split | Prevalence | Threshold | Acc (%) | ROC-AUC | PR-AUC | Recall | Precision | FAR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Archive 13-Feat (Natural 3.627M IMD)** | `0.63%` | `0.8636` | N/R | `0.9013` | `0.1205` | `32.95%` | `10.20%` | N/R |
| **In-Domain 13-Feat (Common 15k)** | `21.79%` | `0.3400` | `80.79` | `0.9282` | `0.7311` | `98.32%` | `53.21%` | `24.09%` |
| **In-Domain 16-Feat (Common 15k)** | `21.79%` | `0.5400` | `82.09` | `0.9309` | `0.7382` | `95.20%` | `55.16%` | `21.57%` |
| **In-Domain 18-Feat Final (Common 15k)** | `21.79%` | `0.5300` | **`82.10`** | **`0.9310`** | **`0.7399`** | **`95.17%`** | **`55.18%`** | **`21.54%`** |
| **Random Forest (`100` trees, depth `8`)** | `21.79%` | `0.5000` | `86.66` | — | — | `58.89%` | — | Brier `0.0866` |
| **Random Forest (Val-tuned)** | `21.79%` | `0.3000` | `82.69` | — | — | `94.95%` | `56.08%` | Brier `0.0866` |
| **Lag-1 Persistence Baseline** | `21.79%` | — | `82.59` | — | — | `60.35%` | — | Brier `0.1477` |

- **Threshold-Controlled Ablation (`13 → 16 → 18`):** At fixed `t = 0.5000`, FAR declines `23.25% → 22.49% → 22.28%`; at matched `>= 95.0%` validation recall, FAR declines `21.63% → 20.90% → 20.77%` (`82.45%` accuracy).

### 2. 7-Class IMD Intensity & `B = 500` Uncertainty Gating

- **7-Class Cost-Reweighted Argmax (`m = [0.85..1.40]`):** Lifts combined **Heavy+ (`C4–C6`) recall from `75.74%` to `84.00%`** (`59.14%` precision; OVR ROC-AUC `0.9314`, PR-AUC `0.7410`) at `47.67%` overall accuracy (`7,150 / 15,000` matrix trace vs. `56.83%` raw softmax).
- **`B = 500` Bootstrap Gating:** Mean dispersion `σ = 0.0208` (mean 95% widths: `0.0811` Normal, `0.0803` Percentile, `0.0739` BCa). Percentile gate separates `4,695` Confirmed Alerts (`59.70%` precision, `16.13%` FAR) from `943` Precautionary Watches (`32.66%` precision); Normal gate yields `4,953` Confirmed Alerts (`58.31%` precision) vs. `685` Watches (`32.55%` precision).
- **Exact TreeSHAP Leaders:** `rain_14day_sum` (`2.022`), `humidity_pct` (`1.463`), `month` (`0.676`), and `wind_speed_kmh` (`0.274`).

---

## Project Structure

```text
├── app.py                        # Streamlit multi-page entry point & 19-artifact status sidebar
├── build_dataset_manifest.py     # Deterministic 75,000-row benchmark generator + SHA-256 manifest
├── train_and_evaluate.py         # Full training, ablations, B=500 UQ, TreeSHAP & 7-class pipeline
├── test_audit.py                 # 17-point automated verification & paper-parity test suite
├── requirements.txt              # Python dependencies for local & Streamlit Cloud execution
├── config/
│   └── project_config.py         # Single Source of Truth schemas, hyperparameters, IMD mapping
├── data/
│   ├── benchmark_*.parquet       # Frozen train (52,500), val (7,500), test (15,000) splits
│   └── dataset_manifest.json     # SHA-256 checksums & split metadata
├── model/                        # Trained XGBoost models, thresholds, jackknife, JSON/CSV metrics
├── pages/                        # 7 Streamlit views (Overview, Predict, Map, Analytics, Regional, Seasonal, Model Info)
├── utils/
│   ├── feature_engineering.py    # Elevation, seasonal accumulation, cyclic features & 14 input guards
│   ├── metrics_engine.py         # Binary/multiclass metrics & vectorized Normal/Percentile/BCa intervals
│   ├── model_loader.py           # Cached artifact loaders + auto-fetch for split UQ ensemble
│   └── visualizations.py         # Plotly dashboard charts
├── paper/                        # IEEE paper & INT 395 PPTX generators, audit scripts & PDFs
└── reports/                      # Technical & audit changelogs
```

---

## Running Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```
   > **Note on `model/uncertainty_quantifier.pkl` (`184.95 MB`):** Due to GitHub's single-file size limit, the `B = 500` bootstrap ensemble is hosted as 5 split parts in the [`v2.0.0-sync` GitHub Release](https://github.com/Tharunsaisiddha/INT395/releases/tag/v2.0.0-sync). On first launch, `utils/model_loader.py` automatically downloads and reassembles `model/uncertainty_quantifier.pkl` if it is not already present locally.
3. **Run the 17-point verification suite:**
   ```bash
   python test_audit.py
   ```
4. **(Optional) Rebuild datasets and retrain all models from scratch:**
   ```bash
   python build_dataset_manifest.py
   python train_and_evaluate.py
   ```
