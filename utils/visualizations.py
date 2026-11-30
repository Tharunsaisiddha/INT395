"""
Interactive Plotly visualizations driven strictly by Single-Source-of-Truth
JSON/CSV artifacts and actual trained model outputs.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config.project_config import assign_region

IMD_CLASS_COLORS = {
    0: "#94a3b8",
    1: "#38bdf8",
    2: "#2563eb",
    3: "#06b6d4",
    4: "#f97316",
    5: "#ef4444",
    6: "#991b1b",
}


def apply_plotly_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, sans-serif", color="#0f172a"),
        title_font=dict(size=16, color="#0f172a", family="Inter, sans-serif"),
        margin=dict(l=40, r=30, t=50, b=40),
        hoverlabel=dict(bgcolor="#ffffff", font_size=13, font_family="Inter, sans-serif", bordercolor="#cbd5e1"),
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="#f1f5f9", zeroline=False)
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="#f1f5f9", zeroline=False)
    return fig


def plot_probability_gauge(probability: float, threshold: float) -> go.Figure:
    prob_pct = probability * 100.0
    thresh_pct = threshold * 100.0
    bar_color = "#dc2626" if probability >= threshold else ("#d97706" if probability >= threshold * 0.7 else "#0284c7")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={"suffix": "%", "font": {"size": 34, "color": "#0f172a"}},
        title={"text": f"<b>Next-Day Heavy Rain Probability (>= 64.5 mm)</b><br><span style='font-size:12px;color:#64748b'>Threshold: {thresh_pct:.2f}%</span>", "font": {"size": 15, "color": "#0f172a"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b", "tickfont": {"color": "#334155"}},
            "bar": {"color": bar_color, "thickness": 0.35},
            "bgcolor": "#f1f5f9",
            "borderwidth": 1,
            "bordercolor": "#cbd5e1",
            "steps": [
                {"range": [0, thresh_pct * 0.6], "color": "#ecfdf5"},
                {"range": [thresh_pct * 0.6, thresh_pct], "color": "#fffbeb"},
                {"range": [thresh_pct, 100], "color": "#fef2f2"},
            ],
            "threshold": {"line": {"color": "#dc2626", "width": 3}, "thickness": 0.8, "value": thresh_pct},
        },
    ))
    fig.update_layout(height=300, margin=dict(l=25, r=25, t=60, b=20))
    return apply_plotly_theme(fig)


def plot_multiclass_probabilities(probs: np.ndarray, class_mapping: dict, multipliers: np.ndarray | None = None) -> go.Figure:
    names, colors, ranges, values = [], [], [], []
    for i in range(len(probs)):
        c_info = class_mapping.get(str(i), {})
        names.append(c_info.get("name", f"Class {i}"))
        ranges.append(c_info.get("range", ""))
        colors.append(IMD_CLASS_COLORS.get(i, "#0284c7"))
        values.append(float(probs[i]) * 100.0)

    hover_texts = [f"<b>{n}</b> ({r})<br>Raw Softmax Probability: <b>{v:.2f}%</b>" for n, r, v in zip(names, ranges, values)]
    fig = go.Figure(go.Bar(
        x=values,
        y=names,
        orientation="h",
        marker=dict(color=colors, line=dict(color="#ffffff", width=1.5)),
        text=[f"{v:.1f}% ({r})" for v, r in zip(values, ranges)],
        textposition="outside",
        hovertext=hover_texts,
        hoverinfo="text",
    ))
    fig.update_layout(
        title="Multiclass Predicted Softmax Probabilities (7 IMD Tiers)",
        xaxis=dict(title="Probability (%)", range=[0, max(max(values) + 14, 42)]),
        yaxis=dict(title="Rainfall Category", autorange="reversed"),
        height=330,
        margin=dict(l=30, r=45, t=40, b=30),
    )
    return apply_plotly_theme(fig)


def plot_confusion_matrix(cm_data: list[list[int]], class_names: list[str]) -> go.Figure:
    cm_arr = np.array(cm_data)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr, dtype=float), where=row_sums != 0) * 100.0

    annotations = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            raw_cnt = int(cm_arr[i][j])
            pct = float(cm_norm[i][j])
            annotations.append(dict(
                x=class_names[j],
                y=class_names[i],
                text=f"{raw_cnt:,}<br>({pct:.1f}%)",
                showarrow=False,
                font=dict(color="#ffffff" if pct > 45 else "#0f172a", size=9),
            ))

    fig = go.Figure(data=go.Heatmap(
        z=cm_norm,
        x=class_names,
        y=class_names,
        colorscale="Blues",
        showscale=True,
        colorbar=dict(title=dict(text="% Recall", side="right")),
    ))
    fig.update_layout(
        title="7x7 Multiclass Confusion Matrix (Independent Test Set 2023–2024)",
        xaxis_title="Predicted IMD Category",
        yaxis_title="True IMD Category",
        yaxis_autorange="reversed",
        annotations=annotations,
        height=520,
        margin=dict(l=50, r=30, t=50, b=50),
    )
    return apply_plotly_theme(fig)


def plot_multiclass_performance(per_class_metrics: dict) -> go.Figure:
    classes, precisions, recalls, f1_scores = [], [], [], []
    for cid in sorted(per_class_metrics.keys(), key=lambda x: int(x)):
        m = per_class_metrics[cid]
        classes.append(m["name"])
        precisions.append(m["precision"])
        recalls.append(m["recall"])
        f1_scores.append(m["f1_score"])

    fig = go.Figure()
    fig.add_trace(go.Bar(x=classes, y=precisions, name="Precision", marker=dict(color="#0284c7"), text=[f"{v:.1%}" for v in precisions], textposition="auto"))
    fig.add_trace(go.Bar(x=classes, y=recalls, name="Recall", marker=dict(color="#059669"), text=[f"{v:.1%}" for v in recalls], textposition="auto"))
    fig.add_trace(go.Bar(x=classes, y=f1_scores, name="F1-Score", marker=dict(color="#d97706"), text=[f"{v:.3f}" for v in f1_scores], textposition="auto"))
    fig.update_layout(barmode="group", title="Per-Class Multiclass Metrics (Test Set 2023–2024)", xaxis_title="IMD Category", yaxis_title="Score / Proportion", height=390)
    return apply_plotly_theme(fig)


def plot_regional_comparison(df_regional: pd.DataFrame) -> go.Figure:
    regions = df_regional["Region"].tolist()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=regions, y=df_regional["PR-AUC"], name="PR-AUC", marker=dict(color="#0284c7"), text=[f"{v:.4f}" for v in df_regional["PR-AUC"]], textposition="auto"))
    fig.add_trace(go.Bar(x=regions, y=df_regional["Recall"], name="Recall", marker=dict(color="#059669"), text=[f"{v:.1%}" for v in df_regional["Recall"]], textposition="auto"))
    fig.add_trace(go.Bar(x=regions, y=df_regional["F2"], name="F2-Score", marker=dict(color="#d97706"), text=[f"{v:.4f}" for v in df_regional["F2"]], textposition="auto"))
    fig.add_trace(go.Bar(x=regions, y=df_regional["Precision"], name="Precision", marker=dict(color="#dc2626"), text=[f"{v:.1%}" for v in df_regional["Precision"]], textposition="auto"))
    fig.update_layout(barmode="group", title="Mutually Exclusive Regional Performance (Test Set 2023–2024)", xaxis_title="Geographical Zone", yaxis_title="Score / Proportion", height=400)
    return apply_plotly_theme(fig)


def plot_seasonal_comparison(df_seasonal: pd.DataFrame) -> go.Figure:
    seasons = df_seasonal["Season"].tolist()
    fig = go.Figure()
    pr_y = [float(v) if pd.notna(v) else None for v in df_seasonal["PR-AUC"]]
    rec_y = [float(v) if pd.notna(v) else None for v in df_seasonal["Recall"]]
    f2_y = [float(v) if pd.notna(v) else None for v in df_seasonal["F2"]]
    prec_y = [float(v) if pd.notna(v) else None for v in df_seasonal["Precision"]]
    fig.add_trace(go.Bar(x=seasons, y=pr_y, name="PR-AUC", marker=dict(color="#0284c7"), text=[f"{v:.4f}" if pd.notna(v) else "N/A" for v in df_seasonal["PR-AUC"]], textposition="auto"))
    fig.add_trace(go.Bar(x=seasons, y=rec_y, name="Recall", marker=dict(color="#059669"), text=[f"{v:.1%}" if pd.notna(v) else "N/A" for v in df_seasonal["Recall"]], textposition="auto"))
    fig.add_trace(go.Bar(x=seasons, y=f2_y, name="F2-Score", marker=dict(color="#d97706"), text=[f"{v:.4f}" if pd.notna(v) else "N/A" for v in df_seasonal["F2"]], textposition="auto"))
    fig.add_trace(go.Bar(x=seasons, y=prec_y, name="Precision", marker=dict(color="#dc2626"), text=[f"{v:.1%}" if pd.notna(v) else "N/A" for v in df_seasonal["Precision"]], textposition="auto"))
    fig.update_layout(barmode="group", title="Seasonal Performance Breakdown (Test Set 2023–2024)", xaxis_title="Climatological Season", yaxis_title="Metric Score (Blank = N/A Undefined 0/0)", height=390)
    return apply_plotly_theme(fig)


def plot_seasonal_events_pie(df_seasonal: pd.DataFrame) -> go.Figure:
    fig = px.pie(
        df_seasonal,
        names="Season",
        values="Positive Events",
        title="Heavy-Rainfall Events (>= 64.5 mm) by Season",
        color="Season",
        color_discrete_map={
            "Southwest Monsoon (Jun–Sep)": "#0284c7",
            "Post-Monsoon (Oct–Nov)": "#6366f1",
            "Pre-Monsoon / Summer (Mar–May)": "#d97706",
            "Winter (Dec–Feb)": "#64748b",
        },
        hole=0.45,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label+value")
    fig.update_layout(height=390)
    return apply_plotly_theme(fig)


def plot_feature_importance_from_df(df_imp: pd.DataFrame) -> go.Figure:
    df_sorted = df_imp.sort_values("Importance", ascending=True)
    top_feat = df_sorted.iloc[-1]["Feature"] if not df_sorted.empty else ""
    fig = go.Figure(go.Bar(
        y=df_sorted["Feature"],
        x=df_sorted["Importance"],
        orientation="h",
        marker=dict(
            color=["#d97706" if f == top_feat else "#0284c7" for f in df_sorted["Feature"]],
            line=dict(color="#cbd5e1", width=1),
        ),
        text=[f"{v:.4f}" for v in df_sorted["Importance"]],
        textposition="outside",
    ))
    fig.update_layout(title="Actual Trained 18-Feature Split Gain Importance", xaxis_title="Relative Split Gain", yaxis_title="Feature", height=480)
    return apply_plotly_theme(fig)


def plot_shap_summary_from_data(shap_rows: list[dict]) -> go.Figure:
    """Renders real TreeSHAP mean |SHAP| values extracted directly via pred_contribs=True."""
    df_shap = pd.DataFrame(shap_rows).sort_values("mean_abs_shap", ascending=True)
    top_feat = df_shap.iloc[-1]["feature"] if not df_shap.empty else ""
    fig = go.Figure(go.Bar(
        y=df_shap["feature"],
        x=df_shap["mean_abs_shap"],
        orientation="h",
        marker=dict(
            color=["#db2777" if f == top_feat else "#7c3aed" for f in df_shap["feature"]],
            line=dict(color="#cbd5e1", width=1),
        ),
        text=[f"{v:.3f}" for v in df_shap["mean_abs_shap"]],
        textposition="outside",
    ))
    fig.update_layout(title="Exact 18-Feature TreeSHAP Mean |SHAP| (15,000 Test Rows)", xaxis_title="Mean |SHAP| (Log-Odds Contribution)", yaxis_title="Feature", height=480)
    return apply_plotly_theme(fig)


def plot_india_grid_map(selected_lat: float = 21.1458, selected_lon: float = 79.0882, label: str = "Selected Location") -> go.Figure:
    """Interactive map categorizing observatory anchors strictly via canonical assign_region(lat, lon)."""
    raw_stations = [
        {"name": "Nagpur (Central IMD Center)", "lat": 21.1458, "lon": 79.0882},
        {"name": "Bhopal (Central Plateau)", "lat": 23.2599, "lon": 77.4126},
        {"name": "Dehradun (Doonghati)", "lat": 30.3165, "lon": 78.0322},
        {"name": "Shimla (Himachal Hills)", "lat": 31.1048, "lon": 77.1734},
        {"name": "New Delhi (Safdarjung)", "lat": 28.6139, "lon": 77.2090},
        {"name": "Lucknow (Central Gangetic)", "lat": 26.8467, "lon": 80.9462},
        {"name": "Bengaluru (Deccan Plateau)", "lat": 12.9716, "lon": 77.5946},
        {"name": "Chennai (Meenambakkam)", "lat": 13.0827, "lon": 80.2707},
        {"name": "Kochi (Malabar Coast)", "lat": 9.9312, "lon": 76.2673},
        {"name": "Mumbai (Colaba / Santacruz)", "lat": 19.0760, "lon": 72.8777},
        {"name": "Kolkata (Alipore)", "lat": 22.5726, "lon": 88.3639},
        {"name": "Guwahati (Brahmaputra Valley)", "lat": 26.1445, "lon": 91.7362},
        {"name": "Jodhpur (Thar / Western Arid)", "lat": 26.2389, "lon": 73.0243},
        {"name": "Mahabaleshwar (Ghats Crest)", "lat": 17.9237, "lon": 73.6586},
        {"name": "Cherrapunji / Sohra (Khasi Hills)", "lat": 25.2744, "lon": 91.7323},
    ]
    for s in raw_stations:
        s["region"] = assign_region(s["lat"], s["lon"])
    df_refs = pd.DataFrame(raw_stations)

    region_colors = {
        "Northern & Himalayan (28–35°N)": "#7c3aed",
        "Indo-Gangetic & East (22–28°N, ≥75°E)": "#059669",
        "Western Arid Belt (22–28°N, <75°E)": "#d97706",
        "Central India (15–22°N)": "#0284c7",
        "Southern Peninsular (8–15°N)": "#dc2626",
    }

    fig = go.Figure()
    for region, group in df_refs.groupby("region"):
        fig.add_trace(go.Scattergeo(
            lon=group["lon"],
            lat=group["lat"],
            text=group["name"],
            mode="markers+text",
            textposition="top center",
            name=region,
            marker=dict(size=9, color=region_colors.get(region, "#0284c7"), symbol="circle", line=dict(width=1.5, color="#ffffff")),
        ))

    fig.add_trace(go.Scattergeo(
        lon=[selected_lon],
        lat=[selected_lat],
        text=[f"Target: {label} ({selected_lat:.2f}°N, {selected_lon:.2f}°E)"],
        mode="markers+text",
        textposition="bottom right",
        name=f"Target ({assign_region(selected_lat, selected_lon)})",
        marker=dict(size=16, color="#dc2626", symbol="star", line=dict(width=2, color="#ffffff")),
    ))

    fig.update_geos(
        fitbounds="locations",
        visible=True,
        resolution=50,
        showcountries=True,
        countrycolor="#64748b",
        showsubunits=True,
        subunitcolor="#cbd5e1",
        showcoastlines=True,
        coastlinecolor="#0284c7",
        showland=True,
        landcolor="#f1f5f9",
        showocean=True,
        oceancolor="#e0f2fe",
        center=dict(lat=22.0, lon=82.0),
        projection_scale=3.8,
    )
    fig.update_layout(title="Observatory Anchor Points Across Mutually Exclusive Regional Zones", height=540, margin=dict(l=10, r=10, t=40, b=10))
    return apply_plotly_theme(fig)
