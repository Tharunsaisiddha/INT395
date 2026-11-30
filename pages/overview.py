import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st
from config.project_config import PROJECT_VERSION
from utils.model_loader import (
    check_artifact_status,
    load_manifests,
    load_metrics,
    load_multiclass_calibrated_metrics,
    load_multiclass_class_mapping,
    load_multiclass_metrics,
)


def render_overview():
    metrics_bin = load_metrics() or {}
    metrics_multi_cal = load_multiclass_calibrated_metrics() or {}
    metrics_multi_raw = load_multiclass_metrics() or {}
    class_mapping = load_multiclass_class_mapping() or {}
    ds_manifest, registry, archive_13 = load_manifests()
    status = check_artifact_status()

    st.markdown(f"""
        <div style="padding: 1.25rem 0 0.75rem 0;">
            <h1 style="margin: 0; font-size: 2.15rem; font-weight: 800; color: #0f172a;">
                Localized Heavy-Rainfall Risk Prediction System
            </h1>
            <p style="font-size: 1rem; color: #475569; margin-top: 0.4rem; line-height: 1.6;">
                Single-source workspace (<strong>{PROJECT_VERSION}</strong>) integrating target-day-conditioned heavy-rain classification (&ge; 64.5 mm), seven-class IMD intensity categorization (raw &amp; cost-reweighted), and B=500 bootstrap prediction dispersion.
            </p>
        </div>
    """, unsafe_allow_html=True)

    all_ok = all(item["exists"] for item in status.values())
    b_thresh = metrics_bin.get("best_probability_threshold", 0.53)
    b_feats = len(metrics_bin.get("features", []))
    if all_ok:
        st.markdown(f"""
            <div style="background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 8px; padding: 0.75rem 1.25rem; margin-bottom: 1.25rem; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;">
                <span style="color: #065f46; font-weight: 600; font-size: 0.95rem;">● Single-Source Pipeline Active ({PROJECT_VERSION} &bull; {b_feats} Synchronized Features)</span>
                <span style="color: #475569; font-size: 0.85rem;"><strong>Binary XGBoost</strong> (Thresh {b_thresh:.4f}) &bull; <strong>Multiclass XGBoost</strong> (7 IMD Tiers) &bull; <strong>UQ Ensemble</strong> (B=500)</span>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("Some expected artifacts in `model/` are missing.")

    te_meta = (ds_manifest or {}).get("splits", {}).get("test", {})
    tr_meta = (ds_manifest or {}).get("splits", {}).get("train", {})
    va_meta = (ds_manifest or {}).get("splits", {}).get("val", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"<div class='kpi-card'><div class='kpi-label'>Active Model Schema</div><div class='kpi-value'>{b_feats} Features</div><div class='kpi-sub'>X(T + Atmos) &rarr; Rain(T+1)</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='kpi-card'><div class='kpi-label'>Common Test Manifest</div><div class='kpi-value'>{te_meta.get('rows', 15000):,} Rows</div><div class='kpi-sub'>{te_meta.get('binary_positives', 3269):,} Positives ({te_meta.get('prevalence', 0.2179):.2%} prev)</div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='kpi-card'><div class='kpi-label'>Chronological Partition</div><div class='kpi-value'>2015–2024</div><div class='kpi-sub'>Train {tr_meta.get('rows', 52500):,} | Val {va_meta.get('rows', 7500):,} | Test {te_meta.get('rows', 15000):,}</div></div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='kpi-card'><div class='kpi-label'>Natural 13-Feat Archive</div><div class='kpi-value'>{(archive_13 or {}).get('total_test_observations', 3627499):,}</div><div class='kpi-sub'>0.63% prev ({(archive_13 or {}).get('positive_heavy_events', 22978):,} pos)</div></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Independent Test Evaluation (2023–2024 Common 15,000-Row Manifest)")

    tab_multi, tab_bin = st.tabs(["🌈 7-Class Intensity Model", "⚠️ Binary Heavy-Rain Alert Model (>= 64.5 mm)"])

    with tab_multi:
        om_cal = metrics_multi_cal.get("overall_test_metrics", {})
        vm_cal = metrics_multi_cal.get("validation_metrics", {})
        om_raw = metrics_multi_raw.get("overall_test_metrics", {})
        vm_raw = metrics_multi_raw.get("validation_metrics", {})

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.markdown(f"<div class='metric-card'><div class='metric-title'>Validation Acc</div><div class='metric-number' style='color:#7c3aed;'>{vm_cal.get('accuracy_calibrated', 0):.2%}</div><div class='metric-desc'>Raw Softmax: {vm_raw.get('accuracy', 0):.2%}</div></div>", unsafe_allow_html=True)
        m2.markdown(f"<div class='metric-card'><div class='metric-title'>Test Accuracy</div><div class='metric-number' style='color:#0284c7;'>{om_cal.get('accuracy', 0):.2%}</div><div class='metric-desc'>Trace {om_cal.get('trace', 0):,}/{om_cal.get('total', 15000):,} | Raw: {om_raw.get('accuracy', 0):.2%}</div></div>", unsafe_allow_html=True)
        m3.markdown(f"<div class='metric-card'><div class='metric-title'>Heavy+ Recall</div><div class='metric-number' style='color:#dc2626;'>{om_cal.get('heavy_rain_combined_recall', 0):.2%}</div><div class='metric-desc'>Prec {om_cal.get('heavy_rain_combined_precision', 0):.2%} (C4–C6, N={om_cal.get('heavy_rain_support', 0):,})</div></div>", unsafe_allow_html=True)
        m4.markdown(f"<div class='metric-card'><div class='metric-title'>Weighted F1</div><div class='metric-number' style='color:#059669;'>{om_cal.get('weighted_f1', 0):.4f}</div><div class='metric-desc'>Raw: {om_raw.get('weighted_f1', 0):.4f}</div></div>", unsafe_allow_html=True)
        m5.markdown(f"<div class='metric-card'><div class='metric-title'>Macro F1</div><div class='metric-number' style='color:#d97706;'>{om_cal.get('macro_f1', 0):.4f}</div><div class='metric-desc'>Raw: {om_raw.get('macro_f1', 0):.4f}</div></div>", unsafe_allow_html=True)
        m6.markdown(f"<div class='metric-card'><div class='metric-title'>Heavy Equiv ROC</div><div class='metric-number' style='color:#0369a1;'>{om_cal.get('heavy_rain_projected_roc_auc', 0):.4f}</div><div class='metric-desc'>PR-AUC: {om_cal.get('heavy_rain_projected_pr_auc', 0):.4f}</div></div>", unsafe_allow_html=True)

        if class_mapping:
            st.markdown("<br>", unsafe_allow_html=True)
            rows = [{"Class": c["id"], "Category": c["name"], "24-h Range": c["range"], "Description": c["description"]} for _, c in sorted(class_mapping.items(), key=lambda kv: int(kv[0]))]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_bin:
        vm = metrics_bin.get("validation_metrics", {})
        em = metrics_bin.get("error_metrics", {})
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.markdown(f"<div class='metric-card'><div class='metric-title'>Validation Acc</div><div class='metric-number' style='color:#7c3aed;'>{vm.get('accuracy', 0):.2%}</div><div class='metric-desc'>2022 Val (N={vm.get('n_samples', 7500):,})</div></div>", unsafe_allow_html=True)
        m2.markdown(f"<div class='metric-card'><div class='metric-title'>Test Accuracy</div><div class='metric-number' style='color:#0284c7;'>{metrics_bin.get('test_accuracy', 0):.2%}</div><div class='metric-desc'>2023–24 Test (FAR: {metrics_bin.get('false_alarm_rate', 0):.2%})</div></div>", unsafe_allow_html=True)
        m3.markdown(f"<div class='metric-card'><div class='metric-title'>Test Recall</div><div class='metric-number' style='color:#059669;'>{metrics_bin.get('recall', 0):.2%}</div><div class='metric-desc'>Captures C4–C6 >= 64.5 mm</div></div>", unsafe_allow_html=True)
        m4.markdown(f"<div class='metric-card'><div class='metric-title'>Test Precision</div><div class='metric-number' style='color:#d97706;'>{metrics_bin.get('precision', 0):.2%}</div><div class='metric-desc'>Prevalence: {metrics_bin.get('baseline_event_prevalence', 0.2179):.2%}</div></div>", unsafe_allow_html=True)
        m5.markdown(f"<div class='metric-card'><div class='metric-title'>ROC-AUC</div><div class='metric-number' style='color:#0369a1;'>{metrics_bin.get('roc_auc', 0):.4f}</div><div class='metric-desc'>PR-AUC: {metrics_bin.get('pr_auc', 0):.4f}</div></div>", unsafe_allow_html=True)
        m6.markdown(f"<div class='metric-card'><div class='metric-title'>F2 / RMSE</div><div class='metric-number' style='color:#ec4899;'>{metrics_bin.get('f2_score', 0):.4f}</div><div class='metric-desc'>RMSE {em.get('rmse', 0):.4f} | Brier {em.get('brier_score', 0):.4f}</div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.info(
            f"**Dataset Provenance & Operational Scope Notice:** Metrics above evaluate the frozen `75,000`-row **synthetic physically coupled chronological benchmark** "
            f"(`test prevalence = {metrics_bin.get('baseline_event_prevalence', 0.2179):.2%}` across 12 annual anchor days), pairing post-Day-`T` rainfall history with synthetically simulated target-day `T+1` atmospheric covariates (no archived NWP forecast runs on disk). "
            f"Real-time operational forecasting at post-Day-`T` issue time requires calibrated NWP covariates for `T+1`. Under natural all-India prevalence (`0.63%` in the preserved `3,627,499`-row Phase 1 archive of 13 precipitation and calendar predictors), precision and PR-AUC are intrinsically much lower than `21.79%` anchor benchmarks."
        )
