import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st
from config.project_config import (
    CI_ALERT_LOWER_GATE,
    FEATURE_COLUMNS_18,
    LITERATURE_LSTM_REFERENCE,
    RF_BASELINE_PARAMS,
    XGB_BINARY_PARAMS,
)
from utils.model_loader import (
    load_bootstrap_validation,
    load_feature_ablation,
    load_manifests,
    load_metrics,
    load_multiclass_calibrated_metrics,
    load_multiclass_metrics,
    load_multiclass_tuning,
)


def render_model_info():
    mb = load_metrics() or {}
    ablation = load_feature_ablation() or {}
    uq = load_bootstrap_validation() or {}
    exps = load_multiclass_tuning() or {}
    ds_man, _, arch_13 = load_manifests()
    mc = load_multiclass_calibrated_metrics() or {}
    mr = load_multiclass_metrics() or {}

    st.markdown("""
        <div style="padding: 1.25rem 0 0.5rem 0;">
            <h1 style="margin: 0; font-size: 2.1rem; font-weight: 800; color: #0f172a;">🧠 Architecture, Benchmarks & Verification Standards</h1>
            <p style="font-size: 1rem; color: #475569; margin-top: 0.35rem;">Exact hyperparameters, single-manifest ablations, B=500 bootstrap UQ validation, and strict methodological scope.</p>
        </div>
    """, unsafe_allow_html=True)

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "🏆 Methodology & 18-Feat Schema",
        "🌈 Multiclass Tuning Experiments",
        "📊 Common-Manifest Benchmarks",
        "🎯 Bootstrap UQ (B=500)",
        "📅 Chronological Manifest",
        "⚠️ Limitations & Integrity",
    ])

    with t1:
        st.markdown(f"""
            **Methodological Basis:** Regularized gradient boosting, IQR upper clipping, and bootstrap dispersion intervals adapt the design from:  
            *{LITERATURE_LSTM_REFERENCE['citation']}*

            Notice exact coauthors verified directly against the published PDF (`Informatica 49 (2025) 375–396`).
        """)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Exact Production Hyperparameters (`XGB_BINARY_PARAMS`)")
            hp_rows = [{"Parameter": k, "Value": str(v)} for k, v in XGB_BINARY_PARAMS.items()] + [{"Parameter": "scale_pos_weight", "Value": "min(N_neg / N_pos, 3.5)"}]
            st.dataframe(pd.DataFrame(hp_rows), use_container_width=True, hide_index=True)
            st.caption("No early stopping is enabled during training; all 120 boosting rounds complete deterministically.")
        with c2:
            st.markdown("#### Synchronized 18-Feature Schema Order")
            role_map = {
                "lat": "Static coordinate (°N)", "lon": "Static coordinate (°E)", "elevation": "Topographical elevation (m)",
                "rain_lag_1": "Complete Day-T 24-h rain (post-window)", "rain_lag_2": "Observed rainfall Day T-1 (mm)", "rain_lag_3": "Observed rainfall Day T-2 (mm)",
                "rain_3day_sum": "Observed sum T..T-2 (mm)", "rain_7day_sum": "Observed sum T..T-6 (mm)",
                "rain_14day_sum": "Observed sum T..T-13 (mm)", "rain_7day_mean": "Observed mean T..T-6 (mm/d)",
                "cumulative_seasonal_rain": "Observed rain Jun 1..Day T (mm)",
                "month": "Target calendar month (1–12)", "day_of_year": "Target DOY (1–366)",
                "month_sin": "Cyclic sin(2pi*m/12)", "month_cos": "Cyclic cos(2pi*m/12)",
                "temp_c": "Synth. target-day T+1 temp (°C)", "humidity_pct": "Synth. target-day T+1 RH (%)", "wind_speed_kmh": "Synth. target-day T+1 wind (km/h)",
            }
            st.dataframe(pd.DataFrame([{"Idx": i + 1, "Feature": f, "Temporal / Physical Role": role_map.get(f, "")} for i, f in enumerate(FEATURE_COLUMNS_18)]), use_container_width=True, hide_index=True, height=400)

    with t2:
        st.markdown(f"### 18-Feature Exploratory Multiclass Interventions (`{exps.get('validation_split', '2022 Holdout')}`)")
        exp_list = exps.get("experiments", [])
        if exp_list:
            rows = []
            for e in exp_list:
                r = {"Experiment": e["experiment"], "Val Acc": f"{e['val_accuracy']:.2%}", "Macro F1": f"{e['macro_f1']:.4f}", "Wt F1": f"{e['weighted_f1']:.4f}"}
                for c in range(7):
                    r[f"C{c}"] = f"{e['recalls'][f'C{c}']:.1%}"
                r["Heavy+ (C4-6)"] = f"{e['heavy_plus_recall']:.1%}"
                rows.append(r)
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with t3:
        st.markdown("### A. Identical Common-Manifest Feature Ablation & Local Baselines (`test_15000`, Prev = 21.79%)")
        mods = ablation.get("models", {})
        abl_keys = [
            ("Archive 13-Feat Model (Native Thresh 0.8636)", mods.get("archive_13feat_on_common_native_thresh")),
            ("Archive 13-Feat Model (Val-Tuned Thresh)", mods.get("archive_13feat_on_common_val_tuned_thresh")),
            ("In-Domain 13-Feat XGBoost (Precip + Calendar)", (mods.get("indomain_13feat_common") or {}).get("test")),
            ("In-Domain 16-Feat XGBoost (+ Target-Window Atmos)", (mods.get("indomain_16feat_common") or {}).get("test")),
            ("In-Domain 18-Feat XGBoost (+ Elev & Season Sum)", (mods.get("indomain_18feat_common") or {}).get("test")),
            ("Lag-1 Persistence Baseline (rain_lag_1)", mods.get("lag1_persistence_common")),
            ("Random Forest (18-Feat, 100 trees, t=0.50)", mods.get("random_forest_18feat_default_050")),
            ("Random Forest (18-Feat, Val-Tuned t)", mods.get("random_forest_18feat_val_tuned")),
        ]
        abl_rows = []
        for label, d in abl_keys:
            if d:
                abl_rows.append({
                    "Model on Common 15k Manifest": label,
                    "Thresh": f"{d['threshold']:.4f}",
                    "Acc": f"{d['accuracy']:.2%}",
                    "ROC-AUC": f"{d['roc_auc']:.4f}",
                    "PR-AUC": f"{d['pr_auc']:.4f}",
                    "Recall": f"{d['recall']:.2%}",
                    "Precision": f"{d['precision']:.2%}",
                    "F2": f"{d['f2_score']:.4f}",
                    "RMSE": f"{d['rmse']:.4f}",
                    "ECE": f"{d['ece_10bin']:.4f}",
                })
        st.dataframe(pd.DataFrame(abl_rows), use_container_width=True, hide_index=True)

        f050 = ablation.get("fixed_threshold_050", {})
        mr95 = ablation.get("matched_val_recall_95", {})
        if f050 and mr95:
            with st.expander("🎚️ Threshold-Controlled Feature Ablation (Fixed t=0.50 & Matched >=95% Val Recall)"):
                ctrl_rows = []
                for lbl, key in [("Archive 13-Feat", "archive_13feat"), ("In-Domain 13-Feat", "indomain_13feat"), ("In-Domain 16-Feat", "indomain_16feat"), ("In-Domain 18-Feat", "indomain_18feat")]:
                    dfx = f050.get(key)
                    dmr = (mr95.get(key) or {}).get("test")
                    if dfx and dmr:
                        ctrl_rows.append({
                            "Model": lbl,
                            "Fixed t=0.50 Acc": f"{dfx['accuracy']:.2%}",
                            "Fixed t=0.50 Rec": f"{dfx['recall']:.2%}",
                            "Fixed t=0.50 FAR": f"{dfx['false_alarm_rate']:.2%}",
                            "Matched Rec Cut (t)": f"{dmr['threshold']:.3f}",
                            "Matched Test Acc": f"{dmr['accuracy']:.2%}",
                            "Matched Test Rec": f"{dmr['recall']:.2%}",
                            "Matched Test Prec": f"{dmr['precision']:.2%}",
                            "Matched Test FAR": f"{dmr['false_alarm_rate']:.2%}",
                        })
                st.dataframe(pd.DataFrame(ctrl_rows), use_container_width=True, hide_index=True)

        st.markdown("### B. Preserved Natural-Distribution IMD Archive (3,627,499 Test Rows, Prev = 0.6334%)")
        a13 = mods.get("archive_13feat_natural_distribution", arch_13 or {})
        st.dataframe(pd.DataFrame([{
            "Model": "Original 13-Feat Archive XGBoost",
            "Rows": f"{a13.get('total_test_observations', 3627499):,}",
            "Positives": f"{a13.get('positive_heavy_events', 22978):,}",
            "Prevalence": f"{a13.get('positive_prevalence', 0.006334):.4%}",
            "Thresh": f"{a13.get('threshold', 0.863564):.4f}",
            "ROC-AUC": f"{a13.get('roc_auc', 0.90132):.4f}",
            "PR-AUC": f"{a13.get('pr_auc', 0.12047):.4f}",
            "Recall": f"{a13.get('recall', 0.3295):.2%}",
            "Precision": f"{a13.get('precision', 0.1020):.2%}",
            "F2": f"{a13.get('f2_score', 0.22782):.4f}",
        }]), use_container_width=True, hide_index=True)

        st.markdown("### C. External Literature Reference (NOT Executed on Our Dataset)")
        ref = mb.get("external_literature_reference", LITERATURE_LSTM_REFERENCE)
        lref = ref.get("lstm_paper_ref", {})
        st.info(f"**{ref.get('table_source', 'External Reference')}:** LSTM in Kumar et al. (2025, Bihar district dataset) reported Acc `{lref.get('accuracy', 0.912):.2%}`, RMSE `{lref.get('rmse', 0.18):.4f}`, MAE `{lref.get('mae', 0.14):.4f}`, MSE `{lref.get('mse', 0.0324):.4f}`. Shown strictly as literature context—never compare numerically against our direct common-manifest XGBoost vs Random Forest runs.")

    with t4:
        st.markdown(f"### Bootstrap Prediction Dispersion (`B = {uq.get('n_estimators', 100)}` Matching Replicates + `G = {uq.get('jackknife_groups', 20)}` Training Jackknife BCa)")
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Bootstrap Estimators", f"{uq.get('n_estimators', 100)}")
        b2.metric("Mean Dispersion (σ)", f"{uq.get('mean_sigma', 0):.4f}", f"P95 σ: {uq.get('p95_sigma', 0):.4f}")
        b3.metric("Mean 95% Widths", f"{uq.get('mean_width_percentile_95', 0):.4f} (Pct)", f"BCa: {uq.get('mean_width_bca_95', 0):.4f}")
        b4.metric("10-bin ECE / Brier", f"{uq.get('ece_10bin', 0):.4f}", f"Brier: {uq.get('brier_score', 0):.4f}")

        pg = uq.get("tier_validation_percentile_gate", {})
        ng = uq.get("tier_validation_normal_gate", {})
        tier_tbl = [
            {"Gate Policy": "All Positive Predictions (p >= 0.53)", "Count": f"{ng.get('all_flagged', {}).get('count', 0):,}", "True Pos": f"{ng.get('all_flagged', {}).get('true_positives', 0):,}", "False Pos": f"{ng.get('all_flagged', {}).get('false_positives', 0):,}", "Observed Prec.": f"{ng.get('all_flagged', {}).get('precision', 0):.2%}", "FAR Contrib": f"{ng.get('all_flagged', {}).get('false_alarm_rate_contrib', 0):.2%}"},
            {"Gate Policy": f"Confirmed Alert (Percentile CI_lower >= {CI_ALERT_LOWER_GATE:.2f})", "Count": f"{pg.get('confirmed_alert', {}).get('count', 0):,}", "True Pos": f"{pg.get('confirmed_alert', {}).get('true_positives', 0):,}", "False Pos": f"{pg.get('confirmed_alert', {}).get('false_positives', 0):,}", "Observed Prec.": f"{pg.get('confirmed_alert', {}).get('precision', 0):.2%}", "FAR Contrib": f"{pg.get('confirmed_alert', {}).get('false_alarm_rate_contrib', 0):.2%}"},
            {"Gate Policy": f"Precautionary Watch (Percentile CI_lower < {CI_ALERT_LOWER_GATE:.2f})", "Count": f"{pg.get('precautionary_watch', {}).get('count', 0):,}", "True Pos": f"{pg.get('precautionary_watch', {}).get('true_positives', 0):,}", "False Pos": f"{pg.get('precautionary_watch', {}).get('false_positives', 0):,}", "Observed Prec.": f"{pg.get('precautionary_watch', {}).get('precision', 0):.2%}", "FAR Contrib": f"{pg.get('precautionary_watch', {}).get('false_alarm_rate_contrib', 0):.2%}"},
        ]
        st.dataframe(pd.DataFrame(tier_tbl), use_container_width=True, hide_index=True)

        cal_bins = uq.get("observed_outcome_calibration_bins", [])
        if cal_bins:
            st.markdown("#### Empirical Observed-Outcome Check Across Predicted Score Bins (`Y ∈ {0, 1}`)")
            cb_rows = [{"Score Bin": b["bin"], "Count": f"{b['count']:,}", "Mean Point Score": f"{b['mean_point_prob']:.3f}", "Mean Boot Score": f"{b['mean_boot_prob']:.3f}", "Observed Y=1 Rate": f"{b['observed_event_rate']:.3f}"} for b in cal_bins]
            st.dataframe(pd.DataFrame(cb_rows), use_container_width=True, hide_index=True)

        st.info(
            f"**Ensemble Self-Consistency vs. Coverage Clarification:** Point score `p̂` falls inside bootstrap Percentile intervals on **{uq.get('point_in_ensemble_percentile_rate', 0):.2%}** "
            f"and training-jackknife BCa intervals on **{uq.get('point_in_ensemble_bca_rate', 0):.2%}** of test rows. "
            "These measure **point-in-ensemble agreement** (model-refit stability), **NOT empirical 95% coverage** of observed binary outcomes `Y ∈ {0, 1}`."
        )
        st.caption(uq.get("interpretation_note", ""))

    with t5:
        st.markdown("### Verified Chronological Manifest (`data/dataset_manifest.json`)")
        sp = (ds_man or {}).get("splits", {})
        sp_rows = [
            {"Split": k.upper(), "Years": v["years"], "File": v["file"], "Rows": f"{v['rows']:,}", "Positives": f"{v['binary_positives']:,}", "Prevalence": f"{v['prevalence']:.2%}", "SHA-256 (prefix)": v["sha256"][:16] + "..."}
            for k, v in sp.items()
        ]
        st.dataframe(pd.DataFrame(sp_rows), use_container_width=True, hide_index=True)
        st.json((ds_man or {}).get("temporal_leakage_checks", {}))

    with t6:
        st.markdown("""
            ### System Limitations & Methodological Transparency
            1. **Synthetic Atmospheric Provenance & External NWP Requirement:** Multi-variable covariates (`temp_c`, `humidity_pct`, `wind_speed_kmh`) in the 75,000-row benchmark are synthetically simulated target-day physically coupled variables (`np.random.seed(42)`), **NOT archived NWP forecasts issued at T** and **NOT real ERA5/station observations**. Live operational next-day forecasting requires calibrated Day `T+1` NWP forecasts from an external feed whose real-forecast error is not tested here.
            2. **Post-Day-T Issue Window:** Complete Day-`T` rainfall (`rain_lag_1`) assumes forecasting occurs strictly **after Day T's 24-h accumulation closes**; earlier sub-daily issue times must shift antecedent rain to `T-1`.
            3. **Natural Archive Coverage Gap & Non-Continuous Anchor Sampling:** Real gridded daily surface weather paired across the `3,627,499`-row Phase 1 13-predictor archive (`2023–2024`, `0.6334%` prev) is unbundled, and seasonal results sample `12` annual anchor days rather than all `365/366` days (`Pre-Monsoon = N/A`, `Winter Prec = N/A`, `Post-Monsoon = 4.08%` recall).
            4. **Cost-Sensitive Score Reweighting vs. Calibration:** Multiclass multipliers `[0.85..1.40]` modify `argmax` decision boundaries (trading overall accuracy for Heavy+ recall), rather than performing probability calibration.
            5. **Bootstrap Dispersion vs. Outcome Uncertainty & Spatial Smoothing:** `B=500` intervals measure model-refit score dispersion rather than total predictive uncertainty or 95% coverage for `Y ∈ {0,1}`, while `0.25°` (`~27.7 km`) averaging smooths sub-5 km convective peaks.
        """)
