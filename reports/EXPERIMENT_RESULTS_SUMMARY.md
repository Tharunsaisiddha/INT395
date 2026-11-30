# Experiment Results Summary (`v2.0.0-sync`)

All metrics below are generated from and verified against Single-Source artifacts in `data/dataset_manifest.json`, `model/*.json`, and `model/*.csv` under `RANDOM_SEED = 42`. Zero manual overrides or external numbers are mixed with locally executed splits.

---

## 1. Frozen Chronological Dataset Manifest vs. Preserved Natural Archive

| Partition / Manifest | Period | Observations ($N$) | Positive Events ($\ge 64.5\text{ mm}$) | Positive Prevalence | SHA-256 Prefix (`data/dataset_manifest.json`) |
|---|---|---:|---:|---:|---|
| **Training Set (`benchmark_train_52500.parquet`)** | 2015–2021 | 52,500 | 11,224 | 21.38% | `644e2868...` |
| **Validation Set (`benchmark_val_7500.parquet`)** | 2022 | 7,500 | 1,629 | 21.72% | `9c0b7d71...` |
| **Held-Out Test Set (`benchmark_test_15000.parquet`)** | 2023–2024 | 15,000 | 3,269 | 21.79% | `01361efa...` |
| **Preserved Phase 1 Natural IMD Archive (13-Feat Only)** | 2023–2024 | 3,627,499 | 22,978 | 0.6334% | External Archive (`model/archive_natural_13feat.json`) |

- **Causal & Provenance Framing:** Antecedent precipitation lags (`rain_lag_1..3`, `rain_3day_sum`, `rain_7day_sum`, `rain_14day_sum`, `rain_7day_mean`, `cumulative_seasonal_rain`) reflect 24-h rainfall observed post-closure of Day $T$ (`t_issue` immediately after Day-$T$ accumulation completes and prior to Day $T+1$ onset) and exclude target-day rainfall $y(T+1)$. Atmospheric state (`temp_c`, `humidity_pct`, `wind_speed_kmh`) in the `75,000`-row benchmark consists of synthetically simulated target-day ($T+1$) physically coupled covariates (`generate_multi_variable_benchmark(seed=42)`), making offline 16/18-feature experiments **target-day-conditioned classification on synthetic physically coupled atmospheric fields** (no archived NWP runs or observed multi-variable station grids exist locally). Genuine operational next-day forecasting requires post-Day-$T$ closure (else `rain_lag_1` shifts back to $T-1$) and external calibrated Day $T+1$ NWP forecasts.
- **12-Anchor Sampling Schedule:** Annual anchor days `[15, 45, 75, 105, 135, 165, 185, 205, 225, 245, 285, 335]` across `625` grid coordinates (`75,000 = 10 years x 12 DOYs x 625 grids`), representing discrete monsoon-weighted snapshots rather than continuous 365-day daily coverage.
- **Training-Only IQR Winsorization Caps (`model/iqr_bounds.json`):** `rain_lag_1` = `170.73 mm`, `rain_3day_sum` = `842.13 mm`, `rain_7day_sum` = `2,152.25 mm`, `rain_14day_sum` = `4,323.20 mm`, `cumulative_seasonal_rain` = `3,811.10 mm`.

---

## 2. Binary Heavy-Rainfall Classification & Common-Manifest Feature Ablation

### A. Preserved Archive vs. Common-Manifest Feature Ablation (`benchmark_test_15000.parquet`, $N = 15,000$, $3,269$ positives)

| Model Configuration | Evaluation Set | Prev. | Thresh | Acc (%) | ROC-AUC | PR-AUC | Recall | Precision | F1 | F2 | FAR | Brier / MSE | ECE (10-bin) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Archive 13-Feat (Natural Archive Log)** | 3.627M IMD | 0.63% | 0.8636 | N/R | 0.9013 | 0.1205 | 32.95% | 10.20% | 0.1558 | 0.2278 | N/R | N/R | N/R |
| **Archive 13-Feat (Native Threshold)** | Common 15k | 21.79% | 0.8636 | 80.66% | 0.8422 | 0.5581 | 37.66% | 58.79% | N/R | 0.4057 | 7.36% | N/R | N/R |
| **Archive 13-Feat (Val-Tuned Cutoff)** | Common 15k | 21.79% | 0.2300 | 69.63% | 0.8422 | 0.5581 | 89.45% | 40.99% | N/R | 0.7234 | 35.89% | N/R | N/R |
| **In-Domain 13-Feat (Precip + Calendar)** | Common 15k | 21.79% | 0.3400 | 80.79% | 0.9282 | 0.7311 | 98.32% | 53.21% | N/R | 0.8407 | 24.09% | 0.1111 | 0.0958 |
| **In-Domain 16-Feat (+ Surface Weather)** | Common 15k | 21.79% | 0.5400 | 82.09% | 0.9309 | 0.7382 | 95.20% | 55.16% | N/R | 0.8313 | 21.57% | 0.1097 | 0.0943 |
| **In-Domain 18-Feat Final (+ Elev & Season Sum)** | Common 15k | 21.79% | 0.5300 | **82.10%** | **0.9310** | **0.7399** | **95.17%** | **55.18%** | **0.6986** | **0.8312** | **21.54%** | **0.1093** | **0.0935** |
| **In-Domain 18-Feat Final (2022 Validation)** | Val 7,500 | 21.72% | 0.5300 | **82.81%** | **0.9342** | **0.7457** | **96.07%** | **56.09%** | **0.7083** | **0.8409** | **20.87%** | **0.1073** | **0.0919** |

- **18-Feat Binary Test Confusion Counts:** `TP = 3,111`, `FP = 2,527`, `TN = 9,204`, `FN = 158` (`RMSE = 0.3305`, `MAE = 0.1810`).
- **18-Feat Binary Validation Confusion Counts:** `TP = 1,565`, `FP = 1,225`, `TN = 4,646`, `FN = 64` (`RMSE = 0.3276`, `MAE = 0.1772`).

---

### A2. Threshold-Controlled Feature Ablation (`model/feature_ablation_metrics.json`, Common $N = 15,000$ Test Manifest)

| Model Configuration | Acc ($t=0.5000$) | Rec ($t=0.5000$) | FAR ($t=0.5000$) | Val $\ge 95\%$ Cut | Match Val Rec | Match Test Acc | Match Test Rec | Match Test Prec | Match Test FAR | Match Test F2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Archive 13-Feat** | 76.09% | 72.90% | 23.02% | `0.104` | 95.03% | 63.89% | 95.93% | 37.24% | 45.04% | 0.7294 |
| **In-Domain 13-Feat** | 81.17% | 97.00% | 23.25% | `0.571` | 95.03% | 81.87% | 94.43% | 54.88% | 21.63% | 0.8254 |
| **In-Domain 16-Feat** | 81.67% | 96.60% | 22.49% | `0.561` | 95.03% | 82.40% | 94.25% | 55.68% | 20.90% | 0.8278 |
| **In-Domain 18-Feat** | **81.76%** | 96.27% | **22.28%** | `0.553` | 95.09% | **82.45%** | 94.00% | **55.78%** | **20.77%** | 0.8267 |

### B. Direct Same-Manifest Comparators vs. Segregated External Literature Context

| Comparator & Provenance | Acc (%) | Recall | Precision | F1 | F2 | ROC-AUC | PR-AUC | FAR | RMSE | MAE | Brier / MSE | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost 18-Feat ($t = 0.5300$)** *(Same-Manifest Local)* | 82.10% | 95.17% | 55.18% | 0.6986 | 0.8312 | 0.9310 | 0.7399 | 21.54% | 0.3305 | 0.1810 | 0.1093 | 0.0935 |
| **Random Forest 18-Feat ($t = 0.5000$)** *(Same-Manifest Local)* | 86.66% | 58.89% | 74.55% | 0.6580 | 0.6147 | 0.9321 | 0.7390 | 5.60% | 0.2942 | 0.1751 | 0.0866 | 0.0089 |
| **Random Forest 18-Feat ($t = 0.3000$)** *(Same-Manifest Local)* | 82.69% | 94.95% | 56.08% | 0.7051 | 0.8339 | 0.9321 | 0.7390 | 20.72% | 0.2942 | 0.1751 | 0.0866 | 0.0089 |
| **Lag-1 Persistence ($t = 0.5000$)** *(Same-Manifest Local)* | 82.59% | 60.35% | 59.99% | 0.6017 | 0.6028 | 0.8230 | 0.5463 | 11.22% | 0.3843 | 0.1798 | 0.1477 | 0.1268 |
| *Literature Ref Only: Kumar et al. [1] Table 4 Bihar LSTM* | *91.20%* | *N/R* | *N/R* | *N/R* | *N/R* | *N/R* | *N/R* | *N/R* | *0.1800* | *0.1400* | *0.0324* | *N/R* |

*(External Kumar et al. [1] Table 4 also reports `XGBoost = 94.5%` and `RF = 89.7%` on Bihar district data; kept strictly separate from local test results.)*

---

## 3. $B = 100$ Bootstrap Prediction Dispersion (`model/bootstrap_uq_validation.json`)

- **Configuration:** `B = 100` XGBoost estimators (`seeds 1000..1099`), matching production hyperparameters (`n_estimators = 120`, `max_depth = 6`, bootstrap-specific `scale_pos_weight`), paired with authentic `G = 20` stratified leave-one-fold-out training-data jackknife (`model/jackknife_estimators.pkl`, `mean |a| = 0.0223`) and tie-adjusted `z0`.
- **Dispersion Summary ($N = 15,000$):** Mean $\sigma = 0.0208$, Median $\sigma = 0.0036$, 95th-percentile $\sigma = 0.0768$.
- **Mean 95% Interval Widths & Point-in-Ensemble Containment (NOT Outcome Coverage):**
  - Normal Approximation: mean width = `0.0809` (`point_in_ensemble_normal_rate` = 100.00% centered on $\hat{p}$)
  - Empirical Percentile $[q_{0.025}, q_{0.975}]$: mean width = `0.0776`, point score $\hat{p}$ inside ensemble spread = **98.71%**
  - Training-Jackknife BCa (`G = 20`): mean width = `0.0653` (`16.06%` of test rows have $|z_0| > 1.0$), point score $\hat{p}$ inside ensemble spread = **99.11%**
  - *Statistical Clarification:* Intervals measure model-refit prediction dispersion around score $\hat{p}(x)$, **not** total predictive uncertainty (Bernoulli outcome variance + `scale_pos_weight = 3.5` offset, `Brier = 0.1093`, `ECE = 0.0935`) or empirical 95% outcome coverage against observed $Y \in \{0, 1\}$. Validated observed $Y=1$ rates rise monotonically across predicted score bins from `0.16%` (`< 0.10`) to `80.51%` (`>= 0.90`).
- **Two-Tier Alert Gating ($\hat{p} \ge 0.5300$, Percentile $\text{CI}_{\text{lower}} \ge 0.50$):**
  - **All Flagged ($\hat{p} \ge 0.5300$):** `5,638` alerts (`3,111 TP`, `2,527 FP`, Precision = `55.18%`, Recall = `95.17%`)
  - **Confirmed High-Confidence Alert ($\text{CI}_{\text{lower}} \ge 0.50$):** `4,724` alerts (`2,801 TP`, `1,923 FP`, Precision = **59.29%**, FAR contribution = **16.39%**)
  - **Precautionary Radar Watch ($\text{CI}_{\text{lower}} < 0.50$):** `914` alerts (`310 TP`, `604 FP`, Precision = **33.92%**)
- **Scenario Intervals:**
  - Mumbai Peak Monsoon (`elev=43.2 m, csr=1602.7 mm`): $\hat{y} = 0.8240$, $\sigma = 0.0631$, Percentile 95% CI `[0.5965, 0.8327]`, Normal `[0.7003, 0.9476]`, BCa `[0.8073, 0.8447]` (Confirmed Alert).
  - Dry Pre-Monsoon Delhi: $\hat{y} = 0.000114$, $\sigma = 0.000034$.

---

## 4. Seven-Class IMD Intensity Evaluation (`benchmark_test_15000.parquet`)

### A. Decision-Rule Comparison (Cost-Sensitive Class-Score Reweighting vs. Raw Softmax Argmax)

*Note: Multipliers `m = [0.85, 1.25, 1.20, 1.15, 1.25, 1.35, 1.40]` adjust argmax decision scores (`argmax_c m_c * P(y=c|x)`) rather than calibrating probabilities; per-class probabilities, OVR ROC-AUC, and OVR PR-AUC remain unchanged.*

| Mode | Val Acc (2022) | Test Acc (2023–24) | Trace / $N$ | Heavy+ Combined Recall (`C4–C6`) | Heavy+ Combined Precision | `C0` Dry Recall | Macro F1 | Weighted F1 | Projected Heavy+ ROC-AUC | Projected Heavy+ PR-AUC |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Cost-Reweighted Argmax (`[0.85, 1.25, 1.20, 1.15, 1.25, 1.35, 1.40]`)** | **49.12%** | **47.67%** | `7,150 / 15,000` | **84.00%** | 59.14% | 54.89% | 0.2922 | 0.5483 | 0.9314 | 0.7410 |
| **Raw Softmax Argmax (`[1.0]*7`)** | **58.67%** | **56.83%** | `8,524 / 15,000` | 75.74% | **62.76%** | **69.38%** | 0.3050 | 0.6154 | 0.9314 | 0.7410 |

### B. Per-Class Test Breakdown (Calibrated Mode, Total $N = 15,000$, `C4 + C5 + C6 = 3,269`)

| IMD Category | Support ($N$) | Precision | Recall | F1-Score | OVR ROC-AUC | OVR PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `C0`: No Rain (`0.0 mm`) | 9,601 | 96.29% | 54.89% | 0.6992 | 0.9160 | 0.9450 |
| `C1`: Very Light Rain (`0.1–2.4 mm`) | 232 | 2.12% | 18.53% | 0.0380 | 0.5817 | 0.0203 |
| `C2`: Light Rain (`2.5–15.5 mm`) | 636 | 9.19% | 21.70% | 0.1292 | 0.6792 | 0.0743 |
| `C3`: Moderate Rain (`15.6–64.4 mm`) | 1,262 | 22.56% | 24.17% | 0.2334 | 0.8059 | 0.2021 |
| `C4`: Heavy Rain (`64.5–115.5 mm`) | 945 | 18.04% | 26.14% | 0.2135 | 0.8242 | 0.1727 |
| `C5`: Very Heavy Rain (`115.6–204.4 mm`) | 970 | 15.90% | 19.48% | 0.1751 | 0.8334 | 0.1723 |
| `C6`: Extremely Heavy Rain (`> 204.4 mm`) | 1,354 | 45.95% | 70.75% | 0.5571 | 0.9245 | 0.4658 |

---

## 5. Mutually Exclusive Regional & Climatological Season Breakdown

Every partition sums strictly to **$15,000$ test observations** and **$3,269$ positive heavy-rain events ($\ge 64.5\text{ mm}$)**:

| Stratum / Partition | Observations ($N$) | Positive Events | PR-AUC | Precision | Recall | F2-Score |
|---|---:|---:|---:|---:|---:|---:|
| **Northern & Himalayan (`lat >= 28°N`)** | 4,200 | 1,108 | 0.8001 | 67.85% | 98.10% | 0.9007 |
| **Indo-Gangetic & East (`22–28°N, lon >= 75°E`)** | 2,400 | 584 | 0.7762 | 58.12% | 95.03% | 0.8432 |
| **Western Arid Belt (`22–28°N, lon < 75°E`)** | 600 | 58 | 0.4543 | 45.54% | 87.93% | 0.7413 |
| **Central India (`15–22°N`)** | 4,200 | 814 | 0.6312 | 47.37% | 95.09% | 0.7914 |
| **Southern Peninsular (`8–15°N`)** | 3,600 | 705 | 0.6878 | 48.24% | 91.35% | 0.7750 |
| **Southwest Monsoon (`Jun–Sep`)** | 6,250 | 3,219 | 0.7435 | 55.19% | 96.58% | 0.8399 |
| **Post-Monsoon (`Oct–Nov`)** | 1,875 | 49 | 0.1932 | 40.00% | 4.08% | 0.0498 |
| **Pre-Monsoon / Summer (`Mar–May`)** | 3,750 | 0 | N/A | N/A | N/A | N/A |
| **Winter (`Dec–Feb`)** | 3,125 | 1 | 0.0102 | N/A | 0.00% | 0.0000 |

*(Note: 12 annual anchor days `[15, 45, 75, 105, 135, 165, 185, 205, 225, 245, 285, 335]` assign DOY 335 to Dec 1 in non-leap 2023 and Nov 30 in leap 2024; `N/A` indicates undefined `0/0` rates when positive events or issued alerts equal 0.)*

---

## 6. Top Feature Attributions (`model/shap_and_importance.json`, $N = 15,000$ Test Rows)

- **XGBoost Split Gain Proportion (Top 5):** `humidity_pct` (`0.4334`), `rain_14day_sum` (`0.3593`), `rain_7day_mean` (`0.0240`), `rain_7day_sum` (`0.0239`), `month` (`0.0226`).
- **Exact TreeSHAP Mean $|\text{SHAP}|$ in Log-Odds Units via `pred_contribs=True` (Top 5):** `rain_14day_sum` (`2.0220`), `humidity_pct` (`1.4634`), `month` (`0.6759`), `wind_speed_kmh` (`0.2738`), `month_sin` (`0.1774`).
