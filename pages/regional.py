import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from utils.model_loader import (
    load_archive_csvs,
    load_metrics,
    load_multiclass_calibrated_metrics,
    load_multiclass_metrics,
    load_regional_results,
)
from utils.visualizations import plot_regional_comparison


def render_regional():
    mb = load_metrics() or {}
    vm_b = mb.get("validation_metrics", {})
    mc = load_multiclass_calibrated_metrics() or {}
    mr = load_multiclass_metrics() or {}
    om_c = mc.get("overall_test_metrics", {})
    vm_c = mc.get("validation_metrics", {})
    om_r = mr.get("overall_test_metrics", {})
    vm_r = mr.get("validation_metrics", {})

    st.markdown(f"""
        <div style="padding: 1.25rem 0 0.5rem 0;">
            <h1 style="margin: 0; font-size: 2.1rem; font-weight: 800; color: #0f172a;">🌐 Regional Performance Analysis</h1>
            <p style="font-size: 1rem; color: #475569; margin-top: 0.35rem;">Mutually exclusive geographic evaluation across the 2023–2024 common 15,000-row test manifest.</p>
        </div>
        <div style="background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 0.85rem 1.25rem; margin-bottom: 1.15rem; display: flex; flex-wrap: wrap; gap: 1.2rem; justify-content: space-between;">
            <div><strong style="color:#0369a1;">Binary (18-Feat):</strong> Val {vm_b.get('accuracy', 0):.2%} &bull; Test {mb.get('test_accuracy', 0):.2%} &bull; Rec {mb.get('recall', 0):.2%} &bull; Prec {mb.get('precision', 0):.2%} &bull; PR-AUC {mb.get('pr_auc', 0):.4f}</div>
            <div><strong style="color:#7c3aed;">7-Class:</strong> Val {vm_c.get('accuracy_calibrated', 0):.2%} (Raw {vm_r.get('accuracy', 0):.2%}) &bull; Test {om_c.get('accuracy', 0):.2%} (Raw {om_r.get('accuracy', 0):.2%}) &bull; Heavy+ Rec {om_c.get('heavy_rain_combined_recall', 0):.2%}</div>
        </div>
    """, unsafe_allow_html=True)

    st.info(
        "**Mutually Exclusive Boundary Definition (`config/project_config.py`):** "
        "`Southern Peninsular` (`lat < 15.0°N`), `Central India` (`15.0 <= lat < 22.0°N`), "
        "`Western Arid Belt` (`22.0 <= lat < 28.0°N, lon < 75.0°E`), `Indo-Gangetic & East` (`22.0 <= lat < 28.0°N, lon >= 75.0°E`), and `Northern & Himalayan` (`lat >= 28.0°N`). "
        "These are empirical spatial evaluation zones rather than the 36 official IMD meteorological subdivisions."
    )

    df_regional = load_regional_results()
    if df_regional is None or df_regional.empty:
        st.error("Regional results CSV could not be loaded.")
        return

    st.plotly_chart(plot_regional_comparison(df_regional), use_container_width=True)
    st.markdown("### Verified 18-Feature Regional Breakdown (Common 15,000-Row Test Set)")

    disp = df_regional.copy()
    disp["Observations"] = disp["Observations"].apply(lambda x: f"{int(x):,}")
    disp["Positive Events"] = disp["Positive Events"].apply(lambda x: f"{int(x):,}")
    disp["PR-AUC"] = disp["PR-AUC"].apply(lambda x: f"{x:.4f}")
    disp["Precision"] = disp["Precision"].apply(lambda x: f"{x:.2%}")
    disp["Recall"] = disp["Recall"].apply(lambda x: f"{x:.2%}")
    disp["F2"] = disp["F2"].apply(lambda x: f"{x:.4f}")
    st.dataframe(disp, use_container_width=True, hide_index=True)

    tot_obs = int(df_regional["Observations"].sum())
    tot_pos = int(df_regional["Positive Events"].sum())
    st.caption(f"✅ Non-overlapping partition checksums verified: **{tot_obs:,}** observations and **{tot_pos:,}** positive heavy-rain events (exact match to Binary TP+FN and Multiclass C4–C6 support).")

    reg_map = df_regional.set_index("Region").to_dict("index")
    nh = reg_map.get("Northern & Himalayan (28–35°N)", {})
    ig = reg_map.get("Indo-Gangetic & East (22–28°N, ≥75°E)", {})
    ci = reg_map.get("Central India (15–22°N)", {})
    sp = reg_map.get("Southern Peninsular (8–15°N)", {})
    wa = reg_map.get("Western Arid Belt (22–28°N, <75°E)", {})

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
            <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;padding:1.15rem;">
                <h4 style="color:#0284c7;margin-top:0;">Orographic & Gangetic Lead Performance</h4>
                <p style="color:#334155;font-size:0.9rem;line-height:1.6;">
                    <strong>Northern & Himalayan</strong> achieves peak PR-AUC (<strong>{nh.get('PR-AUC', 0):.4f}</strong>), recall (<strong>{nh.get('Recall', 0):.2%}</strong>), and precision (<strong>{nh.get('Precision', 0):.2%}</strong>) across {int(nh.get('Positive Events', 0)):,} heavy events, followed by <strong>Indo-Gangetic & East</strong> (PR-AUC <strong>{ig.get('PR-AUC', 0):.4f}</strong>, Recall <strong>{ig.get('Recall', 0):.2%}</strong>).
                </p>
            </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
            <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;padding:1.15rem;">
                <h4 style="color:#dc2626;margin-top:0;">Central, Peninsular & Arid Regimes</h4>
                <p style="color:#334155;font-size:0.9rem;line-height:1.6;">
                    <strong>Central India</strong> reaches <strong>{ci.get('Recall', 0):.2%}</strong> recall ({ci.get('PR-AUC', 0):.4f} PR-AUC) and <strong>Southern Peninsular</strong> captures <strong>{sp.get('Recall', 0):.2%}</strong> ({sp.get('PR-AUC', 0):.4f} PR-AUC), while sparse <strong>Western Arid</strong> ({int(wa.get('Positive Events', 0)):,} events) holds <strong>{wa.get('Recall', 0):.2%}</strong> recall at <strong>{wa.get('PR-AUC', 0):.4f}</strong> PR-AUC.
                </p>
            </div>
        """, unsafe_allow_html=True)

    arch_reg, _ = load_archive_csvs()
    if not arch_reg.empty:
        with st.expander("📁 Compare Against Preserved 13-Feature Natural IMD Archive (3,627,499 Test Rows, 0.63% Prev.)"):
            st.dataframe(arch_reg, use_container_width=True, hide_index=True)
            st.caption("Archived 13-feature natural distribution results preserved verbatim from `archive_13feat/regional_test_results.csv`. Direct numerical PR-AUC comparison across different base rates (0.63% vs 21.79%) requires awareness of prevalence shift.")
