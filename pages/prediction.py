import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datetime import date, timedelta
import numpy as np
import pandas as pd
import streamlit as st

from config.project_config import CI_ALERT_LOWER_GATE, assign_region
from utils.feature_engineering import (
    calculate_seasonal_features,
    construct_feature_dataframe,
    estimate_cumulative_seasonal_rain,
    estimate_elevation,
    validate_meteorological_inputs,
)
from utils.metrics_engine import compute_single_point_ci
from utils.model_loader import (
    load_bootstrap_validation,
    load_feature_columns,
    load_jackknife_estimators,
    load_metrics,
    load_model,
    load_multiclass_calibrated_metrics,
    load_multiclass_class_mapping,
    load_multiclass_feature_columns,
    load_multiclass_metrics,
    load_multiclass_model,
    load_threshold,
    load_uncertainty_quantifier,
)
from utils.visualizations import IMD_CLASS_COLORS, plot_multiclass_probabilities, plot_probability_gauge

PRESETS = {
    "Select a Scenario Preset (Optional)...": None,
    "🌊 Severe Monsoon Episode (High Risk - Mumbai, July 2024)": {
        "lat": 19.0760, "lon": 72.8777, "elevation": 43.2, "cumulative_seasonal_rain": 1602.7,
        "date": date(2024, 7, 15), "rain_lag_1": 78.4, "rain_lag_2": 52.0, "rain_lag_3": 44.6,
        "rain_3day_sum": 175.0, "rain_7day_sum": 310.5, "rain_14day_sum": 520.0, "rain_7day_mean": 44.36,
        "temp_c": 28.5, "humidity_pct": 89.0, "wind_speed_kmh": 34.0,
    },
    "🌦️ Moderate Rain Regime (Kochi Monsoon Transition)": {
        "lat": 9.9312, "lon": 76.2673, "elevation": 24.9, "cumulative_seasonal_rain": 450.0,
        "date": date(2024, 8, 22), "rain_lag_1": 18.0, "rain_lag_2": 12.5, "rain_lag_3": 9.5,
        "rain_3day_sum": 40.0, "rain_7day_sum": 75.0, "rain_14day_sum": 120.0, "rain_7day_mean": 10.71,
        "temp_c": 27.2, "humidity_pct": 81.0, "wind_speed_kmh": 22.0,
    },
    "☀️ Dry Pre-Monsoon / Clear (Low Risk - New Delhi, April 2024)": {
        "lat": 28.6139, "lon": 77.2090, "elevation": 216.0, "cumulative_seasonal_rain": 4.0,
        "date": date(2024, 4, 20), "rain_lag_1": 0.0, "rain_lag_2": 0.0, "rain_lag_3": 0.0,
        "rain_3day_sum": 0.0, "rain_7day_sum": 2.5, "rain_14day_sum": 4.0, "rain_7day_mean": 0.36,
        "temp_c": 41.5, "humidity_pct": 22.0, "wind_speed_kmh": 12.0,
    },
    "🌀 Western Ghats Orographic Event (Mahabaleshwar, July 2024)": {
        "lat": 17.9237, "lon": 73.6586, "elevation": 1350.0, "cumulative_seasonal_rain": 2850.0,
        "date": date(2024, 7, 28), "rain_lag_1": 65.2, "rain_lag_2": 72.0, "rain_lag_3": 58.0,
        "rain_3day_sum": 195.2, "rain_7day_sum": 380.0, "rain_14day_sum": 610.0, "rain_7day_mean": 54.29,
        "temp_c": 22.0, "humidity_pct": 96.0, "wind_speed_kmh": 40.0,
    },
}


def _resolve_feature_cols(model, fallback: list[str]) -> list[str]:
    """Returns ordered model feature names without triggering ndarray truthiness."""
    names = getattr(model, "feature_names_in_", None)
    return list(names) if names is not None else list(fallback)


def render_prediction():
    threshold_live = load_threshold()
    metrics_bin = load_metrics() or {}
    feats_18 = load_feature_columns()

    st.markdown("""
        <div style="padding: 1.25rem 0 0.5rem 0;">
            <h1 style="margin: 0; font-size: 2.1rem; font-weight: 800; color: #0f172a;">⛈️ Localized Rainfall Prediction Interface</h1>
            <p style="font-size: 1rem; color: #475569; margin-top: 0.35rem;">
                Production 18-feature XGBoost dual-engine forecasting with B=500 bootstrap uncertainty intervals and strict causal input validation.
            </p>
        </div>
    """, unsafe_allow_html=True)

    mode_col, advisory_col = st.columns([1.1, 1.9])
    with mode_col:
        pred_mode = st.radio(
            "🔮 Select Model Prediction Mode:",
            ["🌈 Multi-Class Rainfall Intensity (7 IMD Classes)", "⚠️ Binary Classification (Heavy Rain Alert >= 64.5 mm)"],
            index=0,
        )
    with advisory_col:
        if "Multi-Class" in pred_mode:
            st.info("**7-Class Mode:** Outputs full `multi:softprob` probabilities across IMD C0–C6 with toggleable **Cost-Sensitive Class-Score Reweighting** (arg-max adjustment, not probability calibration) vs **Raw Softmax Argmax**.")
        else:
            st.info(f"**Binary Alert Mode (Threshold {threshold_live:.4f}):** Pairs point probability with **B=500 Bootstrap Percentile 95% CI** (`CI_lower >= {CI_ALERT_LOWER_GATE:.2f}` for Confirmed Alert).")

    st.caption(
        "⏱️ **Post-Day-T Issue Window & Provenance Notice:** Precipitation history (`rain_lag_1..3`, rolling totals, `cumulative_seasonal_rain`) assumes prediction issue occurs **strictly after closure of Day T's 24-h accumulation window** (`target date - 1 day`); earlier mid-day issue times would require shifting complete 24-h rain to `T-1`. "
        "Offline training/benchmarking used **synthetically simulated target-day `T+1` atmospheric state** (no archived NWP forecast runs exist in this repository); live operational deployment requires external calibrated Day `T+1` NWP forecasts supplied post-Day-`T`."
    )

    col_preset, col_prov = st.columns([1.4, 1.6])
    with col_preset:
        preset_choice = st.selectbox("📋 Scenario Preset (Optional):", list(PRESETS.keys()))
    with col_prov:
        atmos_prov = st.selectbox(
            "🛰️ Target-Day Atmospheric Input Provenance:",
            [
                "Synthetic / Simulated Target-Day Scenario (Benchmark Match)",
                "External NWP Forecast valid for T+1 (Operational Mode; Issued Post-Day-T)",
            ],
            index=0,
        )
    preset_data = PRESETS.get(preset_choice)

    st.markdown("### 1. Geospatial & Causal Date Window")
    c_lat, c_lon, c_date = st.columns(3)
    with c_lat:
        lat = float(st.number_input("Latitude (°N)", min_value=6.0, max_value=38.0, value=float(preset_data["lat"]) if preset_data else 19.0760, step=0.25, format="%.4f"))
    with c_lon:
        lon = float(st.number_input("Longitude (°E)", min_value=68.0, max_value=98.0, value=float(preset_data["lon"]) if preset_data else 72.8777, step=0.25, format="%.4f"))
    with c_date:
        target_date = st.date_input("Target Prediction Date (T+1)", value=preset_data["date"] if preset_data else date(2024, 7, 15))

    seasonal_dict = calculate_seasonal_features(target_date)
    st.caption(f"Issue Date **T**: `{seasonal_dict['issue_date']}` &rarr; Target **T+1**: `{seasonal_dict['target_date']}` | Zone: **{assign_region(lat, lon)}** | `DOY={seasonal_dict['day_of_year']}`, `month_sin={seasonal_dict['month_sin']:.3f}`, `month_cos={seasonal_dict['month_cos']:.3f}`")

    st.markdown("### 2. Observed Antecedent Daily Lags (Available by Issue Day T)")
    c_l1, c_l2, c_l3 = st.columns(3)
    rain_lag_1 = float(c_l1.number_input("Issue Day T [rain_lag_1] (mm)", min_value=0.0, max_value=1500.0, value=float(preset_data["rain_lag_1"]) if preset_data else 25.0, step=1.0, format="%.2f"))
    rain_lag_2 = float(c_l2.number_input("Day T-1 [rain_lag_2] (mm)", min_value=0.0, max_value=1500.0, value=float(preset_data["rain_lag_2"]) if preset_data else 15.0, step=1.0, format="%.2f"))
    rain_lag_3 = float(c_l3.number_input("Day T-2 [rain_lag_3] (mm)", min_value=0.0, max_value=1500.0, value=float(preset_data["rain_lag_3"]) if preset_data else 10.0, step=1.0, format="%.2f"))

    st.markdown("### 3. Observed Rolling Antecedent Totals (Up to Issue Day T)")
    auto_sync = st.checkbox("Auto-synchronize 3-day sum and 7-day mean from inputs", value=True)
    c_s3, c_s7, c_s14, c_m7 = st.columns(4)
    exact_3d = round(rain_lag_1 + rain_lag_2 + rain_lag_3, 2)
    with c_s3:
        if auto_sync:
            rain_3day_sum = float(c_s3.number_input("3-Day Sum (mm)", min_value=0.0, max_value=4500.0, value=exact_3d, disabled=True, format="%.2f"))
        else:
            rain_3day_sum = float(c_s3.number_input("3-Day Sum (mm)", min_value=0.0, max_value=4500.0, value=float(preset_data["rain_3day_sum"]) if preset_data else exact_3d, step=1.0, format="%.2f"))
    with c_s7:
        def_7d = max(float(preset_data["rain_7day_sum"]) if preset_data else max(exact_3d, 70.0), rain_3day_sum)
        rain_7day_sum = float(c_s7.number_input("7-Day Sum (mm)", min_value=0.0, max_value=6000.0, value=def_7d, step=1.0, format="%.2f"))
    with c_s14:
        def_14d = max(float(preset_data["rain_14day_sum"]) if preset_data else max(rain_7day_sum, 120.0), rain_7day_sum)
        rain_14day_sum = float(c_s14.number_input("14-Day Sum (mm)", min_value=0.0, max_value=12000.0, value=def_14d, step=1.0, format="%.2f"))
    with c_m7:
        calc_mean = round(rain_7day_sum / 7.0, 2)
        if auto_sync:
            rain_7day_mean = float(c_m7.number_input("7-Day Mean (mm/d)", min_value=0.0, max_value=1000.0, value=calc_mean, disabled=True, format="%.2f"))
        else:
            rain_7day_mean = float(c_m7.number_input("7-Day Mean (mm/d)", min_value=0.0, max_value=1000.0, value=calc_mean, step=0.1, format="%.2f"))

    st.markdown("### 4. Topographical & Monsoon Accumulation State")
    c_el, c_csr = st.columns(2)
    auto_el = estimate_elevation(lat, lon)
    elevation = float(c_el.number_input("Elevation [elevation] (m)", min_value=0.0, max_value=8848.0, value=float(preset_data["elevation"]) if (preset_data and "elevation" in preset_data) else auto_el, step=10.0, format="%.1f"))
    auto_csr = estimate_cumulative_seasonal_rain(seasonal_dict["day_of_year"], rain_14day_sum, lat, lon)
    cumulative_seasonal_rain = float(c_csr.number_input("Cumulative Seasonal Rain from Jun 1 (<= T) (mm)", min_value=0.0, max_value=10000.0, value=float(preset_data["cumulative_seasonal_rain"]) if (preset_data and "cumulative_seasonal_rain" in preset_data) else auto_csr, step=25.0, format="%.1f"))

    st.markdown("### 5. Target-Day T+1 Atmospheric Covariates (Simulated Benchmark State or External Post-Day-T NWP Forecast)")
    c_t, c_rh, c_w = st.columns(3)
    temp_c = float(c_t.number_input("Mean Temperature [temp_c] (°C)", min_value=-10.0, max_value=55.0, value=float(preset_data["temp_c"]) if preset_data else 28.5, step=0.5, format="%.1f"))
    humidity_pct = float(c_rh.number_input("Relative Humidity [humidity_pct] (%)", min_value=0.0, max_value=100.0, value=float(preset_data["humidity_pct"]) if preset_data else 82.0, step=1.0, format="%.1f"))
    wind_speed_kmh = float(c_w.number_input("Wind Speed [wind_speed_kmh] (km/h)", min_value=0.0, max_value=250.0, value=float(preset_data["wind_speed_kmh"]) if preset_data else 24.0, step=1.0, format="%.1f"))

    st.markdown("<br>", unsafe_allow_html=True)
    btn_lbl = "🌈 Predict Multi-Class Rainfall Category" if "Multi-Class" in pred_mode else "🚀 Predict Heavy Rainfall Risk"
    predict_btn = st.button(btn_lbl, type="primary", use_container_width=True)

    if predict_btn:
        st.session_state["active_prediction_mode"] = pred_mode
        st.session_state["active_preset_choice"] = preset_choice
    elif (
        st.session_state.get("active_preset_choice") != preset_choice
        or st.session_state.get("active_prediction_mode") != pred_mode
    ):
        st.session_state["active_prediction_mode"] = None

    if predict_btn or st.session_state.get("active_prediction_mode") == pred_mode:
        raw_inputs = {
            "lat": lat, "lon": lon, "elevation": elevation,
            "rain_lag_1": rain_lag_1, "rain_lag_2": rain_lag_2, "rain_lag_3": rain_lag_3,
            "rain_3day_sum": rain_3day_sum, "rain_7day_sum": rain_7day_sum,
            "rain_14day_sum": rain_14day_sum, "rain_7day_mean": rain_7day_mean,
            "cumulative_seasonal_rain": cumulative_seasonal_rain,
            "month": seasonal_dict["month"], "day_of_year": seasonal_dict["day_of_year"],
            "month_sin": seasonal_dict["month_sin"], "month_cos": seasonal_dict["month_cos"],
            "temp_c": temp_c, "humidity_pct": humidity_pct, "wind_speed_kmh": wind_speed_kmh,
            "forecast_regime": "operational" if "Operational" in atmos_prov else "retrospective",
            "atmospheric_source": "nwp_forecast_issued_at_T" if "Operational" in atmos_prov else "retrospective_synoptic_state",
        }
        is_valid, errs = validate_meteorological_inputs(raw_inputs)
        if not is_valid:
            st.error("❌ **Input Validation Failed:**")
            for e in errs:
                st.markdown(f"- {e}")
            return

        st.markdown("---")
        if "Multi-Class" in pred_mode:
            model_multi = load_multiclass_model()
            mapping = load_multiclass_class_mapping()
            if model_multi is None or mapping is None:
                st.error("Multiclass artifacts missing.")
                return
            m_cols = _resolve_feature_cols(model_multi, load_multiclass_feature_columns())
            df_input = construct_feature_dataframe(raw_inputs, m_cols, strict=True)
            probs = model_multi.predict_proba(df_input)[0]

            cal_data = load_multiclass_calibrated_metrics() or {}
            raw_data = load_multiclass_metrics() or {}
            mult_list = cal_data.get("calibrated_multipliers", [0.85, 1.25, 1.20, 1.15, 1.25, 1.35, 1.40])
            mult_arr = np.array(mult_list)

            st.markdown("### ⚙️ Decision Boundary Strategy")
            c_st1, c_st2 = st.columns([1.2, 1.8])
            with c_st1:
                strat = st.radio(
                    "Decision Selection Mode:",
                    ["🎯 Class-Score Reweighting (High Heavy+ Recall; Not Prob. Calibration)", "⚖️ Standard Argmax (Raw Softmax)"],
                    index=0, key="multiclass_strat_choice"
                )
            with c_st2:
                if "Reweighting" in strat:
                    om, vm = cal_data.get("overall_test_metrics", {}), cal_data.get("validation_metrics", {})
                    st.success(
                        f"**Active: Cost-Sensitive Class-Score Reweighting ({len(m_cols)}-Feat)** | Multipliers `{mult_list}`\n\n"
                        f"Val Acc `{vm.get('accuracy_calibrated', 0):.2%}` | Test Acc `{om.get('accuracy', 0):.2%}` | Heavy+ Recall `{om.get('heavy_rain_combined_recall', 0):.2%}` (`{om.get('heavy_rain_combined_precision', 0):.2%}` prec). Multipliers alter `argmax` rules only (not probability calibration)."
                    )
                else:
                    om, vm = raw_data.get("overall_test_metrics", {}), raw_data.get("validation_metrics", {})
                    st.info(
                        f"**Active: Raw Softmax Argmax ({len(m_cols)}-Feat)**\n\n"
                        f"Val Acc `{vm.get('accuracy', 0):.2%}` | Test Acc `{om.get('accuracy', 0):.2%}` | Heavy+ Recall `{om.get('heavy_rain_combined_recall', 0):.2%}` (`{om.get('heavy_rain_combined_precision', 0):.2%}` prec)"
                    )

            pred_id = int(np.argmax(probs * mult_arr)) if "Reweighting" in strat else int(np.argmax(probs))
            p_info = mapping[str(pred_id)]
            p_col = IMD_CLASS_COLORS.get(pred_id, "#0284c7")
            heavy_sum = float(np.sum(probs[4:]))

            st.markdown(f"""
                <div style="background:#ffffff;border:2px solid {p_col};border-radius:12px;padding:1.35rem;margin-bottom:1.25rem;">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <span style="background:{p_col};color:#fff;padding:4px 14px;border-radius:999px;font-weight:700;font-size:0.85rem;">CLASS {pred_id} &bull; {p_info['name'].upper()}</span>
                        <span style="color:#475569;font-weight:600;">Range: <strong>{p_info['range']}</strong> &bull; Projected P(>=64.5 mm): <strong>{heavy_sum:.2%}</strong></span>
                    </div>
                    <h2 style="color:#0f172a;margin:0.75rem 0 0.35rem 0;">Predicted Target (T+1): <span style="color:{p_col};">{p_info['name']}</span></h2>
                    <p style="color:#475569;margin:0;">{p_info['description']} Forecast valid {target_date.isoformat()} (issued {seasonal_dict['issue_date']}) at ({lat:.2f}°N, {lon:.2f}°E).</p>
                </div>
            """, unsafe_allow_html=True)

            cc, ct = st.columns([1.3, 1.0])
            cc.plotly_chart(plot_multiclass_probabilities(probs, mapping), use_container_width=True)
            with ct:
                rows = [{"Class": i, "Category": mapping[str(i)]["name"], "Range": mapping[str(i)]["range"], "Softmax": f"{float(probs[i]):.2%}"} for i in range(len(probs))]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        else:
            model_bin = load_model()
            if model_bin is None:
                st.error("Binary model artifact missing.")
                return
            b_cols = _resolve_feature_cols(model_bin, feats_18)
            df_input = construct_feature_dataframe(raw_inputs, b_cols, strict=True)
            proba = float(model_bin.predict_proba(df_input)[0, 1])

            boot_models = load_uncertainty_quantifier() or []
            jk_models = load_jackknife_estimators() or []
            if boot_models:
                b_probs = [float(bm.predict_proba(df_input)[0, 1]) for bm in boot_models]
                j_probs = [float(jm.predict_proba(df_input)[0, 1]) for jm in jk_models] if jk_models else None
                ci = compute_single_point_ci(proba, b_probs, jackknife_probs=j_probs)
            else:
                ci = compute_single_point_ci(proba, [proba])

            is_flagged = proba >= threshold_live
            # Gate via B=100 Percentile lower bound >= 0.50
            is_confirmed = is_flagged and (ci["percentile_low"] >= CI_ALERT_LOWER_GATE)
            is_watch = is_flagged and not is_confirmed

            c_g, c_r = st.columns([1.15, 1.85])
            with c_g:
                st.plotly_chart(plot_probability_gauge(proba, threshold_live), use_container_width=True)
            with c_r:
                if is_confirmed:
                    st.error(
                        f"### 🚨 CONFIRMED HIGH-CONFIDENCE ALERT (`P = {proba:.2%}` >= `{threshold_live:.4f}`)\n"
                        f"Both point score and `B={ci['n_estimators']}` Bootstrap Percentile lower bound (`{ci['percentile_low']:.2%} >= {CI_ALERT_LOWER_GATE:.2%}`) confirm severe hazard (>= 64.5 mm) for `{target_date.isoformat()}` under `{atmos_prov}`."
                    )
                elif is_watch:
                    st.warning(
                        f"### ⚠️ PRECAUTIONARY RADAR WATCH (`P = {proba:.2%}` >= `{threshold_live:.4f}`, Low-Bound Uncertain)\n"
                        f"Point score crosses `{threshold_live:.4f}`, but `B={ci['n_estimators']}` Bootstrap Percentile lower bound (`{ci['percentile_low']:.2%} < {CI_ALERT_LOWER_GATE:.2%}`) reflects model dispersion (`σ = ±{ci['sigma']:.2%}`). Track Doppler radar before issuing public sirens."
                    )
                else:
                    st.success(
                        f"### ✅ NO HEAVY RAINFALL ALERT (`P = {proba:.2%}` < `{threshold_live:.4f}`)\n"
                        f"Predicted heavy-rainfall score remains below the calibrated `{threshold_live:.4f}` decision threshold (`{atmos_prov}`)."
                    )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Point Score (p̂)", f"{proba:.2%}")
                m2.metric("Percentile 95% Interval", f"[{ci['percentile_low']:.1%}, {ci['percentile_high']:.1%}]")
                bca_lbl = "BCa 95% Interval" if ci.get("has_jackknife_bca") else "BC 95% Interval"
                m3.metric(bca_lbl, f"[{ci['bca_low']:.1%}, {ci['bca_high']:.1%}]", f"Norm ±{1.96*ci['sigma']:.1%}")
                m4.metric("Refit Dispersion (σ)", f"±{ci['sigma']:.2%}", f"B={ci['n_estimators']} trees")

                uq_val = load_bootstrap_validation() or {}
                pg = uq_val.get("tier_validation_percentile_gate", {})
                st.caption(
                    f"Bootstrap validation context (Common Test N=15k, B={ci['n_estimators']}): Confirmed Alerts achieve **{pg.get('confirmed_alert', {}).get('precision', 0.5929):.2%}** precision (`FAR {pg.get('confirmed_alert', {}).get('false_alarm_rate_contrib', 0.1639):.2%}`), vs **{pg.get('precautionary_watch', {}).get('precision', 0.3392):.2%}** precision in Precautionary Watch. "
                    "Bootstrap intervals measure prediction dispersion across resampled training fits (epistemic model stability), not total predictive uncertainty or 95% outcome coverage for Y∈{0,1}."
                )

        with st.expander(f"🔍 Inspect Exact Synchronized {len(df_input.columns)}-Feature Vector"):
            st.dataframe(df_input.style.format(precision=4), use_container_width=True)
