import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from config.project_config import assign_region
from utils.feature_engineering import estimate_elevation
from utils.model_loader import load_regional_results
from utils.visualizations import plot_india_grid_map

KEY_STATIONS = [
    {"Station": "Nagpur (Central IMD Center)", "lat": 21.1458, "lon": 79.0882, "Description": "Central monsoon trough synoptic observatory"},
    {"Station": "Bhopal (Central Plateau)", "lat": 23.2599, "lon": 77.4126, "Description": "Plateau corridor impacted by monsoon lows"},
    {"Station": "Dehradun (Doonghati)", "lat": 30.3165, "lon": 78.0322, "Description": "Foothill station prone to orographic cloudbursts"},
    {"Station": "Shimla (Himachal Hills)", "lat": 31.1048, "lon": 77.1734, "Description": "High-altitude western Himalayan ridge"},
    {"Station": "New Delhi (Safdarjung)", "lat": 28.6139, "lon": 77.2090, "Description": "Northern alluvial plain reference station"},
    {"Station": "Lucknow (Central Gangetic)", "lat": 26.8467, "lon": 80.9462, "Description": "Gangetic trough plains observatory"},
    {"Station": "Bengaluru (Deccan Plateau)", "lat": 12.9716, "lon": 77.5946, "Description": "Southern interior plateau with dual-monsoon surges"},
    {"Station": "Chennai (Meenambakkam)", "lat": 13.0827, "lon": 80.2707, "Description": "Coromandel coast Northeast-monsoon observatory"},
    {"Station": "Kochi (Malabar Coast)", "lat": 9.9312, "lon": 76.2673, "Description": "Southwest monsoon landfall corridor"},
    {"Station": "Mumbai (Colaba / Santacruz)", "lat": 19.0760, "lon": 72.8777, "Description": "Konkan coast heavy monsoon hotspot"},
    {"Station": "Kolkata (Alipore)", "lat": 22.5726, "lon": 88.3639, "Description": "Gangetic delta near Bay of Bengal cyclonic tracks"},
    {"Station": "Guwahati (Brahmaputra Valley)", "lat": 26.1445, "lon": 91.7362, "Description": "Eastern Brahmaputra basin observatory"},
    {"Station": "Jodhpur (Thar / Western Arid)", "lat": 26.2389, "lon": 73.0243, "Description": "Semiarid western monsoon margin"},
    {"Station": "Mahabaleshwar (Ghats Crest)", "lat": 17.9237, "lon": 73.6586, "Description": "High-elevation Western Ghats ridge"},
    {"Station": "Cherrapunji / Sohra (Khasi Hills)", "lat": 25.2744, "lon": 91.7323, "Description": "High-relief windward Khasi Hills belt"},
]


def render_india_map():
    st.markdown("""
        <div style="padding: 1.25rem 0 0.5rem 0;">
            <h1 style="margin: 0; font-size: 2.1rem; font-weight: 800; color: #0f172a;">🗺️ India Grid Coverage & Regional Zone Map</h1>
            <p style="font-size: 1rem; color: #475569; margin-top: 0.35rem; line-height: 1.5;">
                Inspect reference coordinates, terrain estimates, and mutually exclusive evaluation zones across India (4,964 archive grids; 625 benchmark coordinates).
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.info(
        "**Data Integrity Notice:** Station markers illustrate coordinate geometry and mutually exclusive `assign_region(lat, lon)` zone assignments. "
        "**No live real-time rain-gauge or station feeds are fabricated here**; zone benchmarks reflect the held-out `15,000`-row chronological test table."
    )

    df_reg = load_regional_results()
    reg_lookup = df_reg.set_index("Region").to_dict("index") if (df_reg is not None and not df_reg.empty) else {}

    c_opt, c_meta = st.columns([1, 1])
    with c_opt:
        selected_name = st.selectbox("Select Reference Observatory Station:", [s["Station"] for s in KEY_STATIONS], index=0)
        station = next(s for s in KEY_STATIONS if s["Station"] == selected_name)
        use_custom = st.checkbox("Pinpoint custom coordinates", value=False)
        if use_custom:
            c1, c2 = st.columns(2)
            active_lat = float(c1.number_input("Custom Latitude (°N)", min_value=6.0, max_value=38.0, value=float(station["lat"]), step=0.25, format="%.4f"))
            active_lon = float(c2.number_input("Custom Longitude (°E)", min_value=68.0, max_value=98.0, value=float(station["lon"]), step=0.25, format="%.4f"))
            active_label = f"Custom ({active_lat:.2f}°N, {active_lon:.2f}°E)"
            desc = "Custom user coordinate queried via model elevation & zone rules."
        else:
            active_lat, active_lon = float(station["lat"]), float(station["lon"])
            active_label = selected_name
            desc = station["Description"]

    zone = assign_region(active_lat, active_lon)
    zone_stats = reg_lookup.get(zone, {})
    elev_m = estimate_elevation(active_lat, active_lon)

    with c_meta:
        st.markdown(f"""
            <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.05rem 1.25rem;">
                <div style="color: #0284c7; font-weight: 700; font-size: 1.08rem; margin-bottom: 0.45rem;">{active_label}</div>
                <div style="color: #334155; font-size: 0.9rem; line-height: 1.65;">
                    <strong>Assigned Evaluation Zone:</strong> <span style="color:#059669; font-weight:600;">{zone}</span><br>
                    <strong>Coordinates:</strong> {active_lat:.4f}° N, {active_lon:.4f}° E &bull; <strong>Model Elevation:</strong> {elev_m:.1f} m<br>
                    <strong>Setting:</strong> {desc}<br>
                    <strong>Zone Benchmark (2023–24 Test):</strong> PR-AUC <strong>{zone_stats.get('PR-AUC', 0):.4f}</strong> | Recall <strong>{zone_stats.get('Recall', 0):.2%}</strong> | Prec <strong>{zone_stats.get('Precision', 0):.2%}</strong> ({int(zone_stats.get('Positive Events', 0)):,} / {int(zone_stats.get('Observations', 0)):,} obs)
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.plotly_chart(plot_india_grid_map(active_lat, active_lon, active_label), use_container_width=True)
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Archive IMD Resolution", "0.25° × 0.25°", "~27.7 km (4,964 cells)")
    g2.metric("Benchmark Grid Mesh", "25 × 25 = 625", "8.5°–34.5°N, 70°–95°E")
    g3.metric("Regional Partitions", "5 Zones", "Mutually Exclusive Bounds")
    g4.metric("Zone Test Events", f"{int(zone_stats.get('Positive Events', 0)):,}", "Held-Out 2023–2024")
