import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

st.set_page_config(
    page_title="Localized Heavy-Rainfall Risk Prediction System (v2.0.0-sync)",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', system-ui, -apple-system, sans-serif; }
    .stApp { background-color: #f8fafc; color: #0f172a; }
    section[data-testid="stSidebar"] { background-color: #ffffff !important; border-right: 1px solid #e2e8f0; }
    section[data-testid="stSidebar"] a { font-weight: 500; font-size: 0.95rem; color: #334155 !important; }
    .kpi-card {
        background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 1.15rem 1rem; box-shadow: 0 1px 3px 0 rgba(0,0,0,0.05);
    }
    .kpi-label { color: #64748b; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.35rem; }
    .kpi-value { color: #0f172a; font-size: 1.45rem; font-weight: 700; letter-spacing: -0.3px; }
    .kpi-sub { color: #0284c7; font-size: 0.78rem; font-weight: 500; margin-top: 0.3rem; }
    .metric-card {
        background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 1rem 0.85rem; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .metric-title { color: #475569; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
    .metric-number { font-size: 1.7rem; font-weight: 800; margin: 0.3rem 0; letter-spacing: -0.5px; }
    .metric-desc { color: #64748b; font-size: 0.75rem; }
    .content-box { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.35rem; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
    .top-banner { background: linear-gradient(90deg, #0284c7 0%, #38bdf8 50%, #0369a1 100%); height: 3px; width: 100%; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="top-banner"></div>', unsafe_allow_html=True)

from config.project_config import PROJECT_VERSION
from pages.overview import render_overview
from pages.prediction import render_prediction
from pages.india_map import render_india_map
from pages.analytics import render_analytics
from pages.regional import render_regional
from pages.seasonal import render_seasonal
from pages.model_info import render_model_info
from utils.model_loader import check_artifact_status, load_threshold

pages = [
    st.Page(render_overview, title="Overview", icon="📊", default=True, url_path="overview"),
    st.Page(render_prediction, title="Predict Rainfall Risk", icon="⛈️", url_path="predict"),
    st.Page(render_india_map, title="India Rainfall Map", icon="🗺️", url_path="india-map"),
    st.Page(render_analytics, title="Historical Analytics", icon="📈", url_path="analytics"),
    st.Page(render_regional, title="Regional Performance", icon="🌐", url_path="regional"),
    st.Page(render_seasonal, title="Seasonal Analysis", icon="🌦️", url_path="seasonal"),
    st.Page(render_model_info, title="Model Information", icon="🧠", url_path="model-info"),
]

pg = st.navigation(pages)

with st.sidebar:
    st.markdown(f"""
        <div style="padding: 0.5rem 0 0.5rem 0;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <div style="background: #e0f2fe; border: 1px solid #bae6fd; border-radius: 8px; width: 38px; height: 38px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem;">🌦️</div>
                <div>
                    <h2 style="margin: 0; font-size: 1.15rem; font-weight: 700; color: #0f172a;">RAIN-RISK AI</h2>
                    <span style="font-size: 0.72rem; color: #0284c7; font-weight: 600;">Single-Source {PROJECT_VERSION}</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown("<hr style='border: 0; border-top: 1px solid #e2e8f0; margin: 0.5rem 0 1rem 0;'>", unsafe_allow_html=True)

    threshold = load_threshold()
    artifact_status = check_artifact_status()
    all_ok = all(v["exists"] for v in artifact_status.values())

    st.markdown("### SYSTEM STATUS")
    if all_ok:
        st.markdown(f"""
            <div style="background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 8px; padding: 0.75rem 0.9rem; margin-bottom: 0.75rem;">
                <div style="color: #065f46; font-size: 0.82rem; font-weight: 600;">● Single-Source Registry Verified</div>
                <div style="color: #475569; font-size: 0.75rem; margin-top: 0.25rem;">Version: {PROJECT_VERSION}</div>
                <div style="color: #0284c7; font-size: 0.75rem;">Decision Thresh: <strong>{threshold:.4f}</strong></div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("<div style='background:#fef2f2;padding:0.75rem;border-radius:8px;color:#991b1b;font-size:0.82rem;'>⚠️ Artifacts Incomplete</div>", unsafe_allow_html=True)

    with st.expander("📦 Artifacts Checklist"):
        for _, info in artifact_status.items():
            icon = "✅" if info["exists"] else "❌"
            size_kb = f"({info['size_bytes'] / 1024:.1f} KB)" if info["exists"] else "(Missing)"
            st.markdown(f"<div style='font-size: 0.78rem; color: #334155;'>{icon} <code>{info['filename']}</code> {size_kb}</div>", unsafe_allow_html=True)

pg.run()
