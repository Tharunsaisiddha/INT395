# Final Scientific Audit Change Log & Verification Report (`FinalAudit`)

**Audited Manuscript (`.docx`):** [`paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_FinalAudit.docx`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_FinalAudit.docx) (`362,606` bytes)  
**Audited Final PDF (6 Pages Verified):** [`paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_FinalAudit.pdf`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/paper/Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_FinalAudit.pdf) (`708,568` bytes)  
**Builder & Audit Scripts:** [`paper/build_ieee_paper_audited.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/paper/build_ieee_paper_audited.py) | [`paper/audit_paper_audited.py`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/paper/audit_paper_audited.py)  
**Preserved Prior Versions:** `Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Revised.{docx,pdf}`, `...Final.{docx,pdf}`, and `...Submission.{docx,pdf}` remain untouched.

---

## 1. Detailed Corrections Across All 9 Scientific Audit Targets

### 1. Synthetic Target Validity (`build_dataset_manifest.py` lines 70–131)
- **Code Inspection Finding:** `generate_multi_variable_benchmark(seed=42)` generates `target_rainfall_mm` (`history[0]`) from structural equations directly driven by XGBoost inputs (`lat`, `lon`, `elevation`, `month`, `humidity_pct`, `wind_speed_kmh`):
  - `orographic_factor = 1.0 + (elev / 1200.0) * (0.8 if monsoon else 0.1)`
  - `synoptic_factor = season_scale * geo_scale * orographic_factor` (`season_scale` in `{4.5, 1.8, 0.35}`, `geo_scale` in `{2.4, 0.4, 1.0}`)
  - `moisture_index = (humidity_pct / 100.0) * 1.5 + (wind_speed_kmh / 40.0) * 0.7 + (elev / 1500.0) * 0.3`
  - `rain_prob = clip(0.12 * synoptic_factor * (moisture_index / 1.5), 0.02, 0.90)`
  - `history[0..14]` are drawn **conditionally i.i.d.** given those target-day parameters from zero-inflated `Gamma(0.95, 13.5 * synoptic_factor * humidity_pct / 70)` plus an `Exp(80.0)` convective burst when `humidity_pct > 80.0` and `wind_speed_kmh > 22.0` (`p_burst = 0.085 * synoptic_factor`).
- **Circularity / Shortcut Identified:** Because `history[1..14]` share the exact target-day regime parameters `(synoptic_factor, humidity_pct, wind_speed_kmh)` with `history[0]`, `rain_14day_sum` acts as a 14-sample empirical regime estimator rather than capturing true dynamical baroclinic persistence.
- **Paper Update (Abstract, Sections I, III-B, VII, VIII):** Added exact equations and stated explicitly that `75,000`-row benchmark metrics validate **surrogate-regime recoverability** rather than real-world rainfall forecast skill.

### 2. Title and Claims Review
- **Kept Existing Title:** Preserved *"Localized Heavy-Rainfall Risk and Multi-Tier Intensity Prediction Across India Using Regularized XGBoost and Bootstrap Uncertainty Quantification"* per instruction (`Keep the existing title unless a change is genuinely necessary`).
- **Explicit Scope Qualification Added (Abstract, Sections I, III-A, IV-B, VII):**
  - `"Across India"` is qualified as a **rectangular $25 \times 25$ bounding-box mesh (`8.5°N–34.5°N x 70.0°E–95.0°E`, 625 coordinates)** rather than verified land-masked IMD station records.
  - `"Bootstrap Uncertainty Quantification"` is qualified as **epistemic model-refit score dispersion** rather than total predictive outcome uncertainty.
- **Recommended Journal-Ready Title (If Revised for External Peer Review):**  
  *"Target-Day-Conditioned Heavy-Rainfall Risk and Seven-Tier Classification on a Synthetic India Bounding-Box Benchmark Using Regularized XGBoost and Exploratory Bootstrap Dispersion."*

### 3. Issue-Time Definition (`build_dataset_manifest.py` lines 64–65, `utils/feature_engineering.py` line 72)
- **Code Inspection Finding:** Dataset manifests and parquet files store **ISO calendar dates only** (`issue_date = T`, `target_date = T + 1 = T + 1 day`), with zero sub-daily wall-clock timestamps.
- **Paper Update (Section III-B, Table II footnote, Section VII):** Removed the contradictory `"08:30 IST / 23:59"` clock strings. Documented strictly that the discrete daily index treats antecedent Day-$T$ accumulations as complete prior to prediction issuance on `issue_date` $T$, and noted that live deployment prior to gauge closure must shift `rain_lag_1` to $T - 1$.

### 4. Base-Rate vs. Training-Distribution & Domain Shift (Section V-A, Table III)
- **Paper Update:** Separated two distinct effects:
  1. **Cross-Domain + Base-Rate Shift (`Archive 13-Feat` on `3.627M` IMD `0.6334%` vs `15k` `21.79%`):** `ROC-AUC` drops `0.9013 -> 0.8422` (`-0.0591`) due to cross-domain feature mismatch, while `PR-AUC` rises `0.1205 -> 0.5581` primarily from the `34.4x` prevalence increase.
  2. **Training-Distribution Shift at Identical `21.79%` Prevalence (`Archive 13-Feat` `0.5581` vs `In-Domain 13-Feat` `0.7311` on `15k`):** Both models share the exact same `21.79%` test set; `+0.1730` PR-AUC (`+0.0860` ROC-AUC) reflects `52,500`-row in-domain training alignment (`scale_pos_weight = 3.5` and fitting `(lat, lon, month, rain_lag_*)` to the synthetic generator's deterministic spatial/seasonal regime).

### 5. Bootstrap Upgrade (`B = 100` -> `B = 500`) & Grouped 20-Fold Jackknife BCa (`config/project_config.py`, `train_and_evaluate.py`, `utils/metrics_engine.py`, Sections IV-B, V-B)
- **Reproducible Execution (`B = 500`, seeds `1000..1499`):** Upgraded `BOOTSTRAP_N_ESTIMATORS = 500` (~`12.5` tail draws per `2.5%` bound vs ~`2.5` at `B = 100`) and retained `b100_convergence_reference` inside [`model/bootstrap_uq_validation.json`](file:///C:/Users/tharu/.gemini/antigravity/scratch/rainfall-risk-dashboard-revised/model/bootstrap_uq_validation.json):
  - `B = 500`: `mean_sigma = 0.0208`, widths `0.0811` (Normal), `0.0803` (Percentile), `0.0739` (BCa); `4,695` Confirmed Alerts (`59.70%` prec, `16.13%` FAR) vs `943` Watches (`32.66%` prec); Mumbai `0.8240` (`sigma = 0.0664`, Percentile `[0.5607, 0.8204]`), Delhi `0.0001` (`sigma = 0.000032`).
  - `B = 100` reference: `mean_sigma = 0.0208`, Percentile width `0.0776`, `4,724` Confirmed (`59.29%` prec) vs `914` Watches (`33.92%` prec).
- **Grouped 20-Fold Jackknife BCa Formula Documented:** Fold influence $I_g(x) = \bar{p}_{(\cdot)}(x) - \hat{p}_{(-g)}(x)$ across `G = 20` stratified leave-one-fold-out fits (`49,875` rows each), clipped acceleration $\hat{a}(x) = \operatorname{clip}(\sum_g I_g^3 / [6(\sum_g I_g^2)^{3/2}], -0.25, 0.25)$, and tie-adjusted $z_0$ clipped by $1/(2B)$.

### 6. Spatial Generalization (`build_dataset_manifest.py` lines 53–63, Sections III-A, V-E, VII)
- **Verified Overlap:** `625 / 625` grid coordinates overlap `100%` across `train` (2015–2021), `val` (2022), and `test` (2023–2024).
- **Paper Update:** Stated unambiguously that experiments establish **temporal out-of-year generalization at fixed, seen grid coordinates**, not unseen-location / spatial-block generalization.

### 7. Mathematical & Classification Details (`train_and_evaluate.py` lines 244–250, Section IV-B)
- Renamed Section IV-B from `"Validation F-Beta Calibration..."` to **`"Validation-Based Threshold Selection (β = 1.5) and B = 500 Bootstrap Dispersion"`**.
- Explicitly defined $\beta = 1.5$ ($F_{1.5}$ over `t in {0.40, 0.41, ..., 0.70}` subject to `Prec >= 40.0%`, yielding `t* = 0.5300`) in Eq. (4) and distinguished it from downstream evaluation metric $F_2$ ($\beta = 2.0$) and probability calibration (`ECE = 0.0935`).

### 8. Regional & Rainfall Boundaries (`config/project_config.py` lines 229–271, `build_dataset_manifest.py` line 121)
- Documented exact half-open latitude/longitude rules (`<15.0°N`, `[15.0, 22.0)°N`, `[22.0, 28.0)°N` split at `<75.0°E` vs `>=75.0°E`, `>=28.0°N`) and verified that exact grid latitudes `15.0°N` and `28.0°N` belong exclusively to Central India and Northern & Himalayan zones respectively.
- Documented `round(rain_mm, 2)` (`0.01 mm`) rounding prior to `rainfall_to_category`, noting exact inequalities (`<0.1, <=2.4, <=15.5, <64.5, <=115.5, <=204.4`) assign rare hundredth-mm boundary draws in `(2.4, 2.5)`, `(15.5, 15.6)`, and `(204.4, 204.5]` (`12`, `3`, and `2` test rows) to the next tier while keeping `64.5 mm` aligned across Tables I and V (`C0` label aligned to `< 0.1 mm`).

### 9. References & Formatting (References `[1]–[12]`, 6-Page IEEE Layout)
- Verified all 12 citations against original publications and added verified DOIs (`[2]` `10.1145/2939672.2939785`, `[3]` `10.1016/j.engappai.2022.105579`, `[5]` `10.3390/hydrology9120226`, `[7]` `10.1016/j.procs.2024.04.137`, `[8]` `10.3390/hydrology4020022`, `[9]` `10.1007/s12040-011-0082-5`, `[10]` `10.1007/3-540-44795-4_13`, `[11]` `10.1126/science.1132027`) plus exact series metadata (`[4]` 16th ICNC-FSKD / Springer 2021, `[6]` COLA Tech. Rep. No. 314).
- Polished spacing and Fig. 3 width (`4.95 in`) so all 6 pages render cleanly with `wraps=0`, no orphan table footnotes, Fig. 3 paired with its caption on Page 5, and all 12 references balanced inside Page 6.

---

## 2. Unresolved Issues That Could Not Be Verified From the Source Project

1. **Real Observed Multi-Variable Daily Weather Grids Across India:** No observed daily multi-variable weather grids (`temp_c`, `humidity_pct`, `wind_speed_kmh`) exist in this repository; only summary logs for `3,627,499` unstratified `13`-predictor 2023–2024 IMD rows are stored (`model/archive_natural_13feat.json`), leaving real-world 18-feature skill unverified.
2. **Operational Day-$T$ NWP Forecast Error:** No archived Day-$T$ NWP forecast runs valid for $T+1$ exist locally; live operational degradation under actual NWP forecast error cannot be tested from project artifacts.
3. **Unseen-Location Spatial Generalization:** Because all `625` grid coordinates repeat across `train`/`val`/`test`, spatial transferability to held-out meteorological stations or geographic regions remains untested.
4. **Full `18`-Feature Performance at `0.6334%` Natural Daily Prevalence & Pre-Closure Gauge Timing:** Precision/PR-AUC/FAR of the 18-feature model under unstratified ~`0.63%` prevalence and pre-closure $T - 1$ lag shifts were not benchmarked in code.
5. **Phase 1 `Archive 13-Feat` Raw Training Split Metadata:** Only the serialized `model/archive_13feat/*` pickle artifacts and summary JSON exist; the external Phase 1 raw `3.627M`-row training/test files themselves are absent from `data/`.
