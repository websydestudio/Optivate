"""
Phase 7 — Streamlit Dashboard
==============================
6 screens as specified in TRD §6:
  1. 🏠 Home / Overview            — KPI cards + Golden Signature identity
  2. 🔬 Golden Signature           — Full parameter profile + radar + Pareto scatter
  3. 🧪 Predict Quality            — Parameter form → XGBoost → SHAP bar chart
  4. 📡 Live Monitor               — Real-time simulated batch stream + DTW gauge
  5. 🚨 Anomaly Detection          — Phase-level anomaly heatmap
  6. 📋 Decision Log               — Recommendation history + accept/reject/defer

Design language (PRD / TRD): industrial-clean dark UI, charcoal #1C1C1E, gold #C9A84C
Streamlit Cloud constraint: no external DB connections; reads local SQLite only.
"""

import os
import sys
import time
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Make src importable from dashboard/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

DB_PATH   = os.path.join(os.path.dirname(__file__), '..', 'db', 'golden_signature.db')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

# ─── Design tokens ─────────────────────────────────────────────────────────
BG         = '#111113'
BG2        = '#1E1E22'
BG3        = '#27272C'
GOLD       = '#D4A843'
GOLD_LIGHT = '#F0C96A'
GOLD_DIM   = '#8A6B28'
TEXT       = '#EEEEF0'
TEXT_MUTED = '#7A7A85'
RED        = '#E5534B'
GREEN      = '#3FB950'
BLUE       = '#4D9EF5'
TEAL       = '#26B5A5'
BORDER     = '#2E2E35'

st.set_page_config(
    page_title="Golden Signature Engine",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,opsz,wght@0,14..32,300;0,14..32,400;0,14..32,500;0,14..32,600;0,14..32,700;1,14..32,400&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    background-color: {BG};
    color: {TEXT};
}}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background: {BG2} !important;
    border-right: 1px solid {BORDER} !important;
}}
section[data-testid="stSidebar"] > div {{
    padding-top: 0 !important;
}}

/* ── Nav radio ── */
div[role="radiogroup"] label {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 9px 14px;
    border-radius: 8px;
    font-size: 0.875rem;
    font-weight: 500;
    color: {TEXT_MUTED};
    transition: background 0.15s, color 0.15s;
    cursor: pointer;
}}
div[role="radiogroup"] label:hover {{
    background: {BG3};
    color: {TEXT};
}}
div[role="radiogroup"] label[data-checked="true"],
div[role="radiogroup"] input:checked + div label {{
    background: linear-gradient(90deg, {GOLD}18 0%, transparent 100%);
    color: {GOLD_LIGHT};
    border-left: 2px solid {GOLD};
}}
div[role="radiogroup"] input {{ display: none; }}

/* ── KPI metric card ── */
.metric-card {{
    background: {BG2};
    border: 1px solid {BORDER};
    border-top: 2px solid {GOLD}60;
    border-radius: 10px;
    padding: 16px 18px 14px;
    margin-bottom: 12px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.18s, transform 0.18s;
}}
.metric-card::before {{
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse at top left, {GOLD}09 0%, transparent 60%);
    pointer-events: none;
}}
.metric-card:hover {{
    border-color: {GOLD}55;
    transform: translateY(-1px);
}}
.metric-icon {{
    font-size: 1.1rem;
    margin-bottom: 8px;
    display: block;
    opacity: 0.7;
}}
.metric-label {{
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: {TEXT_MUTED};
    margin-bottom: 6px;
}}
.metric-value {{
    font-size: 1.85rem;
    font-weight: 700;
    color: {TEXT};
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
}}
.metric-sub {{
    font-size: 0.72rem;
    color: {TEXT_MUTED};
    margin-top: 5px;
    letter-spacing: 0.02em;
}}

/* ── Inline stat row (Golden Signature profile) ── */
.stat-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid {BORDER};
    font-size: 0.875rem;
}}
.stat-row:last-child {{ border-bottom: none; }}
.stat-label {{ color: {TEXT_MUTED}; }}
.stat-value {{
    font-weight: 600;
    color: {GOLD_LIGHT};
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
}}

/* ── Badges ── */
.badge {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: {GOLD}15;
    border: 1px solid {GOLD}50;
    color: {GOLD_LIGHT};
    border-radius: 5px;
    padding: 3px 10px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
}}
.badge-green {{
    background: {GREEN}15;
    border: 1px solid {GREEN}50;
    color: {GREEN};
}}
.badge-red {{
    background: {RED}15;
    border: 1px solid {RED}50;
    color: {RED};
}}
.badge-blue {{
    background: {BLUE}15;
    border: 1px solid {BLUE}50;
    color: {BLUE};
}}

/* ── Section headers ── */
.section-header {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.78rem;
    font-weight: 700;
    color: {TEXT_MUTED};
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 22px 0 10px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid {BORDER};
}}
.section-header::before {{
    content: '';
    display: inline-block;
    width: 3px;
    height: 13px;
    background: {GOLD};
    border-radius: 2px;
    flex-shrink: 0;
}}

/* ── Page title ── */
.page-title {{
    font-size: 1.55rem;
    font-weight: 700;
    color: {TEXT};
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin-bottom: 3px;
}}
.page-subtitle {{
    font-size: 0.82rem;
    color: {TEXT_MUTED};
    margin-bottom: 22px;
    letter-spacing: 0.01em;
}}

/* ── Primary button ── */
.stButton > button {{
    background: linear-gradient(135deg, {GOLD} 0%, {GOLD_DIM} 100%) !important;
    color: #0E0D0B !important;
    border: none !important;
    font-weight: 700 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.03em !important;
    border-radius: 7px !important;
    padding: 9px 20px !important;
    box-shadow: 0 2px 8px {GOLD}30 !important;
    transition: opacity 0.18s, transform 0.18s !important;
}}
.stButton > button:hover {{
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}}

/* ── Streamlit metric overrides ── */
div[data-testid="stMetricValue"] {{
    color: {GOLD_LIGHT} !important;
    font-weight: 700 !important;
    font-variant-numeric: tabular-nums;
}}
div[data-testid="stMetricLabel"] {{
    color: {TEXT_MUTED} !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}}
div[data-testid="stMetricDelta"] svg {{ display: none; }}

/* ── Selectbox / inputs ── */
.stSelectbox > div > div {{
    background-color: {BG2} !important;
    border-color: {BORDER} !important;
    border-radius: 7px !important;
}}
.stSlider > div > div > div {{ background: {GOLD} !important; }}
div[data-testid="stDataFrame"] table {{
    font-size: 0.82rem;
}}

/* ── Tabs ── */
button[data-baseweb="tab"] {{
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    color: {TEXT_MUTED} !important;
    padding: 8px 16px !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: {GOLD_LIGHT} !important;
    border-bottom-color: {GOLD} !important;
}}

/* ── Horizontal rule ── */
hr {{ border-color: {BORDER} !important; }}

/* ── Info / success / error boxes ── */
div[data-testid="stAlert"] {{
    border-radius: 8px !important;
    border-left-width: 3px !important;
    font-size: 0.85rem !important;
}}
</style>
""", unsafe_allow_html=True)


# ─── DB Helpers ────────────────────────────────────────────────────────────
@st.cache_resource
def get_db():
    return DB_PATH

def query(sql, params=()):
    conn = sqlite3.connect(get_db())
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()

def execute(sql, params=()):
    conn = sqlite3.connect(get_db())
    try:
        r = conn.execute(sql, params)
        conn.commit()
        return r.lastrowid
    finally:
        conn.close()

@st.cache_data(ttl=30)
def load_batches():
    return pd.DataFrame(query("SELECT * FROM batches ORDER BY batch_id"))

@st.cache_data(ttl=10)
def load_golden_signature():
    rows = query(
        "SELECT * FROM golden_signature_history WHERE status='active' ORDER BY version_id DESC LIMIT 1"
    )
    return rows[0] if rows else None

@st.cache_data(ttl=10)
def load_pareto_ids():
    gs = load_golden_signature()
    if not gs:
        return []
    return json.loads(gs.get('pareto_set_json', '[]'))

@st.cache_data(ttl=10)
def load_telemetry(batch_id: str):
    return pd.DataFrame(query(
        "SELECT * FROM process_telemetry WHERE batch_id=? ORDER BY time_minutes",
        (batch_id,)
    ))

@st.cache_data(ttl=300)
def load_model_metrics():
    path = os.path.join(MODEL_DIR, 'model_metrics.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


# ─── Plotly theme ──────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter', color=TEXT),
    margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(bgcolor='rgba(0,0,0,0)'),
)

def gold_line(name, x, y, dash=None):
    return go.Scatter(
        x=x, y=y, mode='lines', name=name,
        line=dict(color=GOLD, width=2, dash=dash)
    )

def blue_line(name, x, y):
    return go.Scatter(x=x, y=y, mode='lines', name=name,
                      line=dict(color=BLUE, width=2))


# ─── Welcome Dialog ─────────────────────────────────────────────────────────
@st.dialog("Welcome to Optivate - Golden Signature Engine")
def show_welcome_dialog():
    st.markdown("""
    **What is this project?**  
    The Golden Signature Engine is an AI-powered pharmaceutical manufacturing batch optimization tool. It is designed to identify the best historical process parameters (the "Golden Signature") and provide real-time advisory for new batches.

    **What problem does it solve?**  
    Pharmaceutical manufacturing involves complex processes where slight deviations in parameters (e.g., temperature, pressure, impeller speed) can significantly affect the final drug quality (hardness, dissolution rate, friability, moisture content). This tool helps operators maintain optimal quality by comparing live telemetry to the established "Golden Signature" and recommending adjustments using machine learning and anomaly detection.

    **Key Features:**
    - **Golden Signature:** Profiles the best historical batch based on multi-objective Pareto optimization.
    - **Predict Quality:** Simulates the final quality of a batch based on input parameters.
    - **Live Monitor:** Tracks real-time batch telemetry against the Golden Signature using Dynamic Time Warping (DTW).
    - **Anomaly Detection:** Flags abnormal behavior in specific manufacturing phases.
    """)
    if st.button("Get Started", use_container_width=True):
        st.session_state.welcome_shown = True
        st.rerun()

if "welcome_shown" not in st.session_state:
    show_welcome_dialog()


# ─── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='padding: 24px 20px 20px; border-bottom: 1px solid {BORDER}; margin-bottom: 12px;'>
        <div style='display:flex; align-items:center; gap:12px;'>
            <svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect width="36" height="36" rx="8" fill="{GOLD}18"/>
                <path d="M13 8h10v8l4 10a2 2 0 01-1.86 2.74H10.86A2 2 0 019 26l4-10V8z" stroke="{GOLD}" stroke-width="1.5" stroke-linejoin="round" fill="none"/>
                <path d="M11 20h14" stroke="{GOLD}" stroke-width="1.2" stroke-linecap="round"/>
                <path d="M15 24h6" stroke="{GOLD_DIM}" stroke-width="1.2" stroke-linecap="round"/>
                <line x1="13" y1="8" x2="23" y2="8" stroke="{GOLD}" stroke-width="1.5" stroke-linecap="round"/>
            </svg>
            <div>
                <div style='font-size:0.9rem; font-weight:700; color:{TEXT}; letter-spacing:-0.01em;'>Golden Signature</div>
                <div style='font-size:0.65rem; color:{TEXT_MUTED}; letter-spacing:0.1em; text-transform:uppercase; margin-top:1px;'>Engine · v1.0</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("Navigation", [
        "🏠  Home / Overview",
        "🔬  Golden Signature",
        "🧪  Predict Quality",
        "📡  Live Monitor",
        "🚨  Anomaly Detection",
        "📋  Decision Log",
    ], label_visibility="collapsed")

    gs = load_golden_signature()
    if gs:
        st.markdown(f"""
        <div style='margin: 18px 4px 0; padding: 12px 14px; background:{BG3}; border-radius:8px; border:1px solid {BORDER};'>
            <div style='font-size:0.65rem; font-weight:700; color:{TEXT_MUTED}; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:6px;'>Active Golden Batch</div>
            <div style='font-size:1.25rem; font-weight:700; color:{GOLD_LIGHT}; font-family:"JetBrains Mono",monospace;'>{gs['batch_id']}</div>
            <div style='font-size:0.68rem; color:{TEXT_MUTED}; margin-top:3px;'>version {gs['version_id']} &nbsp;·&nbsp; {gs['status']}</div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# SCREEN 1 — Home / Overview
# ═══════════════════════════════════════════════════════════════════════════
if page.startswith("🏠"):
    st.markdown(f"""
    <div class='page-title'>Optivate - Golden Signature Engine</div>
    <div class='page-subtitle'>AI-powered pharmaceutical batch optimization &nbsp;·&nbsp; Advisory — all recommendations require human review</div>
    """, unsafe_allow_html=True)

    with st.expander("ℹ️ About this Project", expanded=False):
        st.markdown("""
        **What is this project?**  
        The Golden Signature Engine is an AI-powered pharmaceutical manufacturing batch optimization tool. It is designed to identify the best historical process parameters (the "Golden Signature") and provide real-time advisory for new batches.

        **What problem does it solve?**  
        Pharmaceutical manufacturing involves complex processes where slight deviations in parameters (e.g., temperature, pressure, impeller speed) can significantly affect the final drug quality (hardness, dissolution rate, friability, moisture content). This tool helps operators maintain optimal quality by comparing live telemetry to the established "Golden Signature" and recommending adjustments using machine learning and anomaly detection.

        **Key Features:**
        - **Golden Signature:** Profiles the best historical batch based on multi-objective Pareto optimization.
        - **Predict Quality:** Simulates the final quality of a batch based on input parameters.
        - **Live Monitor:** Tracks real-time batch telemetry against the Golden Signature using Dynamic Time Warping (DTW).
        - **Anomaly Detection:** Flags abnormal behavior in specific manufacturing phases.
        """)

    df = load_batches()
    gs = load_golden_signature()
    pareto_ids = load_pareto_ids()
    metrics = load_model_metrics()

    # ── KPI row ──
    hist = df[df['source'] == 'historical']
    sim  = df[df['source'] == 'simulated']

    c1, c2, c3, c4, c5 = st.columns(5)

    ICONS = ["🗂", "◈", "✦", "⊕", "R²"]
    def kpi(col, label, value, sub="", icon="·"):
        col.markdown(f"""
        <div class='metric-card'>
            <span class='metric-icon'>{icon}</span>
            <div class='metric-label'>{label}</div>
            <div class='metric-value'>{value}</div>
            <div class='metric-sub'>{sub}</div>
        </div>
        """, unsafe_allow_html=True)

    gs_batch_id = gs['batch_id'] if gs else "—"
    gs_row = df[df['batch_id'] == gs_batch_id].iloc[0] if gs and len(df[df['batch_id'] == gs_batch_id]) > 0 else None

    kpi(c1, "Historical Batches",  f"{len(hist)}",  "real lab data",   "🗂")
    kpi(c2, "Pareto Front",        f"{len(pareto_ids)}/{len(hist)}", "non-dominated", "◈")
    kpi(c3, "Golden Signature",    gs_batch_id,    "active best batch", "✦")
    kpi(c4, "Simulated Batches",   f"{len(sim)}",   "live stream",     "⊕")
    kpi(c5, "Model R² (Test)",
        f"{metrics['cv_results']['hardness']['xgboost']['mean_test_r2']:.4f}" if metrics else "—",
        "XGBoost · hardness", "R²")

    st.markdown("---")
    cola, colb = st.columns([3, 2])

    with cola:
        st.markdown("<div class='section-header'>Historical Batch Quality Landscape</div>", unsafe_allow_html=True)
        if not hist.empty:
            pareto_mask = hist['batch_id'].isin(pareto_ids)
            fig = go.Figure()
            # Non-Pareto
            non_pareto = hist[~pareto_mask]
            fig.add_trace(go.Scatter(
                x=non_pareto['dissolution_rate'], y=non_pareto['hardness'],
                mode='markers', name='Historical',
                marker=dict(color='#555', size=8),
                text=non_pareto['batch_id'], hovertemplate='%{text}<br>Dissolution=%{x:.1f}%<br>Hardness=%{y:.1f}'
            ))
            # Pareto
            pareto_hist = hist[pareto_mask]
            fig.add_trace(go.Scatter(
                x=pareto_hist['dissolution_rate'], y=pareto_hist['hardness'],
                mode='markers', name='Pareto Front',
                marker=dict(color=BLUE, size=10, symbol='diamond'),
                text=pareto_hist['batch_id'], hovertemplate='%{text}<br>Dissolution=%{x:.1f}%<br>Hardness=%{y:.1f}'
            ))
            # Golden Signature
            if gs_row is not None:
                fig.add_trace(go.Scatter(
                    x=[gs_row['dissolution_rate']], y=[gs_row['hardness']],
                    mode='markers+text', name='Golden Signature',
                    text=[gs_batch_id], textposition='top right',
                    marker=dict(color=GOLD, size=16, symbol='star',
                                line=dict(color='white', width=1.5)),
                ))

            fig.update_layout(**PLOT_LAYOUT,
                xaxis_title='Dissolution Rate (%)', yaxis_title='Hardness (N)',
                height=340)
            st.plotly_chart(fig, use_container_width=True)

    with colb:
        st.markdown("<div class='section-header'>Golden Signature Profile</div>", unsafe_allow_html=True)
        if gs_row is not None:
            kpis = [
                ("Hardness",         f"{gs_row['hardness']:.1f} N"),
                ("Dissolution Rate", f"{gs_row['dissolution_rate']:.1f}%"),
                ("Friability",       f"{gs_row['friability']:.3f}%"),
                ("Moisture Content", f"{gs_row['moisture_content']:.2f}%"),
                ("Avg Power",        f"{gs_row['avg_power_consumption']:.2f} kW"),
                ("Duration",         f"{gs_row['duration_minutes']:.0f} min"),
            ]
            rows_html = "".join(
                f"<div class='stat-row'><span class='stat-label'>{label}</span><span class='stat-value'>{val}</span></div>"
                for label, val in kpis
            )
            st.markdown(f"<div style='padding:4px 0;'>{rows_html}</div>", unsafe_allow_html=True)

    # Bottom row: model accuracy table
    if metrics:
        st.markdown("---")
        st.markdown("<div class='section-header'>Model Performance Summary</div>", unsafe_allow_html=True)
        rows = []
        for t in ['hardness', 'dissolution_rate', 'friability']:
            xgb  = metrics['cv_results'][t]['xgboost']
            rid  = metrics['cv_results'][t]['ridge']
            rows.append({
                'Target': t.replace('_', ' ').title(),
                'XGB Train R²': f"{xgb['mean_train_r2']:.4f}",
                'XGB Test R²': f"{xgb['mean_test_r2']:.4f}",
                'Train–Test Gap': f"{(xgb['mean_train_r2']-xgb['mean_test_r2']):.4f}",
                'Ridge Test R²': f"{rid['mean_test_r2']:.4f}",
                'PRD (>0.85)': '✓' if xgb['mean_test_r2'] >= 0.85 else '✗',
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# SCREEN 2 — Golden Signature
# ═══════════════════════════════════════════════════════════════════════════
elif page.startswith("🔬"):
    st.markdown(f"<div class='page-title'>Golden Signature Analysis</div>", unsafe_allow_html=True)

    gs = load_golden_signature()
    if not gs:
        st.error("No active Golden Signature. Run Phase 2.")
        st.stop()

    df = load_batches()
    gs_id = gs['batch_id']
    gs_row = df[df['batch_id'] == gs_id].iloc[0]
    pareto_ids = load_pareto_ids()

    st.markdown(f"<span class='badge'>Active: {gs_id}</span> &nbsp; "
                f"<span class='badge'>Version {gs['version_id']}</span> &nbsp; "
                f"<span class='badge'>Pareto set: {len(pareto_ids)} batches</span>",
                unsafe_allow_html=True)
    st.markdown(f"<div style='color:#666; margin:8px 0 16px 0; font-size:0.8rem;'>"
                f"Tiebreaker: {gs['tiebreaker_rule'][:120]}…</div>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Radar Profile", "Pareto Scatter", "Telemetry Curves"])

    with tab1:
        RADAR_DIMS = ['hardness', 'dissolution_rate', 'friability', 'moisture_content', 'avg_power_consumption']
        hist = df[df['source'] == 'historical']
        pareto = hist[hist['batch_id'].isin(pareto_ids)]

        # Normalise 0-1 (min=best for friability/moisture/power inverted)
        col_mins = hist[RADAR_DIMS].min()
        col_maxs = hist[RADAR_DIMS].max()
        signs = [1, 1, -1, -1, -1]

        def normalise_batch(row):
            vals = []
            for col, sign in zip(RADAR_DIMS, signs):
                mn, mx = col_mins[col], col_maxs[col]
                n = (float(row[col]) - mn) / max(mx - mn, 1e-9)
                vals.append(n if sign == 1 else 1 - n)
            return vals

        gs_norm = normalise_batch(gs_row)

        fig = go.Figure()
        labels = [d.replace('_', ' ').title() for d in RADAR_DIMS]

        # All Pareto batches (faint)
        for _, r in pareto.iterrows():
            vals = normalise_batch(r)
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=labels + [labels[0]],
                mode='lines', line=dict(color=BLUE, width=1),
                opacity=0.25, showlegend=False,
                name=r['batch_id']
            ))

        # Golden Signature (bright gold)
        fig.add_trace(go.Scatterpolar(
            r=gs_norm + [gs_norm[0]], theta=labels + [labels[0]],
            mode='lines+markers', fill='toself',
            fillcolor='rgba(201,168,76,0.12)',
            line=dict(color=GOLD, width=3),
            name=f'{gs_id} (Golden Signature)',
        ))
        fig.update_layout(**PLOT_LAYOUT, polar=dict(
            bgcolor=BG2,
            radialaxis=dict(visible=True, range=[0, 1], color='#555'),
            angularaxis=dict(color='#888')
        ), height=420)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("<div class='section-header'>5D Pareto Quality–Energy Scatter</div>", unsafe_allow_html=True)
        hist = df[df['source'] == 'historical'].dropna(subset=['hardness', 'dissolution_rate', 'avg_power_consumption'])
        pareto_mask = hist['batch_id'].isin(pareto_ids)

        fig = px.scatter(
            hist, x='dissolution_rate', y='hardness',
            color='avg_power_consumption',
            size='friability',
            size_max=20,
            hover_name='batch_id',
            color_continuous_scale='YlOrRd',
            labels={
                'dissolution_rate': 'Dissolution Rate (%)',
                'hardness': 'Hardness (N)',
                'avg_power_consumption': 'Avg Power (kW)',
            }
        )
        # Highlight Golden Signature
        if gs_row is not None:
            fig.add_trace(go.Scatter(
                x=[gs_row['dissolution_rate']], y=[gs_row['hardness']],
                mode='markers+text', text=[gs_id], textposition='top right',
                marker=dict(color=GOLD, size=18, symbol='star',
                            line=dict(color='white', width=2)),
                name='Golden Signature', showlegend=True
            ))
        fig.update_layout(**PLOT_LAYOUT, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        telem = load_telemetry(gs_id)
        if telem.empty:
            st.info("No telemetry data for Golden Signature batch.")
        else:
            for col, color, ylabel in [
                ('temperature_c', GOLD, 'Temperature (°C)'),
                ('compression_force_kn', BLUE, 'Compression Force (kN)'),
                ('power_consumption_kw', GREEN, 'Power (kW)'),
            ]:
                fig = go.Figure()
                for phase, grp in telem.groupby('phase'):
                    fig.add_trace(go.Scatter(
                        x=grp['time_minutes'], y=grp[col],
                        mode='lines', name=phase,
                        line=dict(width=2)
                    ))
                fig.update_layout(**PLOT_LAYOUT,
                    title=f"{gs_id} — {ylabel}",
                    xaxis_title='Time (min)', yaxis_title=ylabel,
                    height=220)
                st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# SCREEN 3 — Predict Quality
# ═══════════════════════════════════════════════════════════════════════════
elif page.startswith("🧪"):
    st.markdown(f"<div class='page-title'>Quality Prediction</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='page-subtitle'>Adjust process parameters below — XGBoost predicts hardness, dissolution rate, and friability in real time.</div>", unsafe_allow_html=True)

    # Load Golden Signature as defaults
    df = load_batches()
    gs = load_golden_signature()
    gs_id = gs['batch_id'] if gs else None
    gs_defaults = df[df['batch_id'] == gs_id].iloc[0].to_dict() if gs_id else {}

    with st.form("predict_form"):
        st.markdown("<div class='section-header'>Process Parameters</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)

        PARAMS = {
            'granulation_time':  ('Granulation Time (min)', 10.0, 120.0),
            'binder_amount':     ('Binder Amount (kg)',      1.0,  20.0),
            'drying_temp':       ('Drying Temperature (°C)',40.0,  90.0),
            'drying_time':       ('Drying Time (min)',       20.0, 200.0),
            'compression_force': ('Compression Force (kN)',  5.0,  30.0),
            'machine_speed':     ('Machine Speed (RPM)',     50.0, 400.0),
            'lubricant_conc':    ('Lubricant Conc (%)',       0.1,   5.0),
            'moisture_content':  ('Moisture Content (%)',     0.5,   6.0),
        }

        inputs = {}
        for i, (key, (label, lo, hi)) in enumerate(PARAMS.items()):
            col = c1 if i % 2 == 0 else c2
            default = float(gs_defaults.get(key, (lo + hi) / 2)) if gs_defaults.get(key) else (lo + hi) / 2
            inputs[key] = col.slider(label, lo, hi, default)

        submitted = st.form_submit_button("⚡ Predict Quality Outcomes")

    if submitted:
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
            from models import predict_all_targets, explain_prediction

            predictions = predict_all_targets(inputs)
            st.markdown("---")
            st.markdown("<div class='section-header'>Predicted Quality Outcomes</div>", unsafe_allow_html=True)

            c1, c2, c3 = st.columns(3)
            for col, (target, pred) in zip([c1, c2, c3], predictions.items()):
                col.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-label'>{target.replace('_', ' ').title()}</div>
                    <div class='metric-value'>{pred:.3f}</div>
                </div>
                """, unsafe_allow_html=True)

            # SHAP bar charts
            st.markdown("<div class='section-header'>SHAP Feature Importance</div>", unsafe_allow_html=True)
            cols = st.columns(3)
            for col, target in zip(cols, ['hardness', 'dissolution_rate', 'friability']):
                try:
                    exp = explain_prediction(inputs, target)
                    top = exp['top_3_features']
                    fig = go.Figure(go.Bar(
                        x=[t['shap_value'] for t in top],
                        y=[t['feature'].replace('_', ' ').title() for t in top],
                        orientation='h',
                        marker_color=[GOLD if v['shap_value'] > 0 else RED for v in top],
                    ))
                    fig.update_layout(**PLOT_LAYOUT, title=target.replace('_', ' ').title(), height=200)
                    col.plotly_chart(fig, use_container_width=True)
                except Exception:
                    col.warning(f"SHAP unavailable for {target}")

        except FileNotFoundError:
            st.error("Models not found. Run `python src/models.py` first.")
        except Exception as e:
            st.error(f"Prediction error: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# SCREEN 4 — Live Monitor
# ═══════════════════════════════════════════════════════════════════════════
elif page.startswith("📡"):
    st.markdown(f"<div class='page-title'>Live Batch Monitor</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='page-subtitle'>Real-time telemetry overlay against the Golden Signature reference &nbsp;·&nbsp; DTW deviation scoring</div>", unsafe_allow_html=True)

    df = load_batches()
    sim = df[df['source'] == 'simulated'].sort_values('batch_id', ascending=False)

    col1, col2 = st.columns([2, 3])
    with col1:
        st.markdown("<div class='section-header'>Select Batch</div>", unsafe_allow_html=True)
        all_batches = df['batch_id'].tolist()

        # Auto-select newly generated batch if one was just created
        default_batch = st.session_state.get('last_generated_batch', None)
        if default_batch and default_batch in all_batches:
            default_index = all_batches.index(default_batch)
        else:
            default_index = 0

        selected = st.selectbox("Batch ID", all_batches, index=default_index)

        if st.button("🔄 Generate New Simulated Batch"):
            try:
                from simulator import emit_batches
                import numpy as np
                np.random.seed(None)
                ids = emit_batches(count=1, anomaly_rate=0.25, speed_multiplier=10.0)
                st.session_state['last_generated_batch'] = ids[0]
                st.success(f"Generated: {ids[0]}")
                st.cache_data.clear()
                st.rerun()
            except Exception as e:
                st.error(f"Simulator error: {e}")

    with col2:
        batch_meta = df[df['batch_id'] == selected]
        if not batch_meta.empty:
            row = batch_meta.iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("Source", row['source'].upper())
            c2.metric("Duration", f"{row['duration_minutes']:.0f} min" if pd.notna(row.get('duration_minutes')) else "—")
            c3.metric("Anomaly Injected", "⚠ YES" if row.get('is_anomaly_injected') else "✓ No")

    # Telemetry plots
    st.markdown("<div class='section-header'>Telemetry Signals</div>", unsafe_allow_html=True)
    telem = load_telemetry(selected)
    if telem.empty:
        st.info("No telemetry for this batch.")
    else:
        CHANNELS = [
            ('temperature_c', 'Temperature (°C)', GOLD),
            ('motor_speed_rpm', 'Motor Speed (RPM)', BLUE),
            ('compression_force_kn', 'Compression Force (kN)', GREEN),
            ('power_consumption_kw', 'Power (kW)', '#FF9F0A'),
        ]
        gs_id = load_golden_signature()['batch_id'] if load_golden_signature() else None
        gs_telem = load_telemetry(gs_id) if gs_id else pd.DataFrame()

        for ch, label, color in CHANNELS:
            fig = go.Figure()
            # Golden Signature reference
            if not gs_telem.empty and ch in gs_telem.columns:
                fig.add_trace(go.Scatter(
                    x=gs_telem['time_minutes'], y=gs_telem[ch],
                    mode='lines', name=f'GS ({gs_id})',
                    line=dict(color=GOLD, width=1.5, dash='dot'),
                    opacity=0.6
                ))
            # Selected batch
            fig.add_trace(go.Scatter(
                x=telem['time_minutes'], y=telem[ch],
                mode='lines', name=selected,
                line=dict(color=color, width=2)
            ))
            fig.update_layout(**PLOT_LAYOUT,
                xaxis_title='Time (min)', yaxis_title=label,
                title=label, height=200)
            st.plotly_chart(fig, use_container_width=True)

    # DTW deviation gauge
    if load_golden_signature():
        st.markdown("<div class='section-header'>DTW Deviation from Golden Signature</div>", unsafe_allow_html=True)
        try:
            from recommender import compute_dtw_deviation
            gs_id = load_golden_signature()['batch_id']
            with st.spinner("Computing DTW…"):
                dtw_result = compute_dtw_deviation(selected, gs_id)

            total = dtw_result.get('total_dtw')
            if total is not None:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=total,
                    title={'text': f"Total DTW Score (vs {gs_id})", 'font': {'color': TEXT}},
                    gauge={
                        'axis': {'range': [0, 300], 'tickcolor': '#555'},
                        'bar': {'color': GOLD},
                        'bgcolor': BG2,
                        'steps': [
                            {'range': [0,   80],  'color': '#1d4f2b'},
                            {'range': [80,  160],  'color': '#4f3a1a'},
                            {'range': [160, 300],  'color': '#4f1a1a'},
                        ],
                        'threshold': {'line': {'color': RED, 'width': 3}, 'value': 160}
                    }
                ))
                fig.update_layout(**PLOT_LAYOUT, height=280)
                st.plotly_chart(fig, use_container_width=True)

            per_phase = dtw_result.get('per_phase', {})
            if per_phase:
                phases = [p for p, v in per_phase.items() if v is not None]
                vals   = [per_phase[p] for p in phases]
                fig2 = go.Figure(go.Bar(x=phases, y=vals,
                    marker_color=[GOLD if v < 20 else RED for v in vals]))
                fig2.update_layout(**PLOT_LAYOUT, xaxis_title='Phase',
                    yaxis_title='DTW', height=200, title='Per-Phase DTW Deviation')
                st.plotly_chart(fig2, use_container_width=True)
        except Exception as e:
            st.warning(f"DTW computation: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# SCREEN 5 — Anomaly Detection
# ═══════════════════════════════════════════════════════════════════════════
elif page.startswith("🚨"):
    st.markdown(f"<div class='page-title'>Anomaly Detection</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='page-subtitle'>Isolation Forest scores each batch phase &nbsp;·&nbsp; ground-truth labels shown for simulated batches</div>", unsafe_allow_html=True)

    df = load_batches()
    selected = st.selectbox("Select batch to inspect", df['batch_id'].tolist())

    if st.button("🔍 Run Isolation Forest"):
        try:
            from recommender import detect_anomalies
            flags = detect_anomalies(selected)
            if flags:
                st.markdown(f"<span class='badge-red'>{len(flags)} anomalous readings detected</span>", unsafe_allow_html=True)
                flags_df = pd.DataFrame(flags)

                # Phase-level count heatmap
                phase_counts = flags_df.groupby('phase').size().reset_index(name='count')
                all_phases = ['Preparation', 'Granulation', 'Drying', 'Milling',
                              'Blending', 'Compression', 'Coating', 'Quality_Testing']
                full = pd.DataFrame({'phase': all_phases}).merge(phase_counts, on='phase', how='left').fillna(0)

                fig = go.Figure(go.Bar(
                    x=full['phase'], y=full['count'],
                    marker_color=[RED if v > 0 else BG2 for v in full['count']],
                    text=full['count'].astype(int), textposition='auto'
                ))
                fig.update_layout(**PLOT_LAYOUT,
                    title='Anomalous Readings per Phase',
                    xaxis_title='Phase', yaxis_title='Count', height=300)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(flags_df[['time_minute', 'phase', 'anomaly_score']],
                             use_container_width=True, hide_index=True)
            else:
                st.markdown("<span class='badge-green'>✓ No anomalies detected</span>", unsafe_allow_html=True)

        except FileNotFoundError:
            st.error("Isolation Forest not trained. Run `python src/recommender.py` first.")
        except Exception as e:
            st.error(f"Error: {e}")

    # Evaluation table on all simulated batches
    st.markdown("---")
    st.markdown("<div class='section-header'>Evaluation on Simulated Batches (Ground Truth)</div>", unsafe_allow_html=True)
    sim = df[df['source'] == 'simulated']
    if not sim.empty:
        rows = []
        for _, r in sim.iterrows():
            rows.append({
                'Batch': r['batch_id'],
                'Anomaly Injected': '⚠ YES' if r.get('is_anomaly_injected') else 'No',
                'Anomaly Type': r.get('source', ''),
                'Avg Power (kW)': f"{r['avg_power_consumption']:.2f}" if pd.notna(r.get('avg_power_consumption')) else '—',
                'Duration (min)': f"{r['duration_minutes']:.0f}" if pd.notna(r.get('duration_minutes')) else '—',
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# SCREEN 6 — Decision Log
# ═══════════════════════════════════════════════════════════════════════════
elif page.startswith("📋"):
    st.markdown(f"<div class='page-title'>Decision Log</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='page-subtitle'>Operator review history &nbsp;·&nbsp; accept · reject · defer recommendations</div>", unsafe_allow_html=True)

    # Load recommendations
    recs = query("""
        SELECT r.*, dl.action, dl.operator_note, dl.logged_at as decision_at
        FROM recommendations r
        LEFT JOIN decision_log dl ON dl.recommendation_id = r.recommendation_id
        ORDER BY r.created_at DESC
        LIMIT 50
    """)

    if not recs:
        st.info("No recommendations yet. Use the Live Monitor screen to generate one.")
        st.stop()

    recs_df = pd.DataFrame(recs)

    # Summary metrics
    n_total   = len(recs_df)
    n_accept  = (recs_df['action'] == 'accept').sum()
    n_pending = recs_df['action'].isna().sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Recommendations", n_total)
    c2.metric("Accepted",  n_accept)
    c3.metric("Pending",   n_pending)

    st.markdown("---")

    for _, rec in recs_df.iterrows():
        with st.expander(f"#{rec['recommendation_id']} — {rec['batch_id']} → {rec['parameter_changed']}"):
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(f"**Rationale:** {rec['rationale_text']}")
                st.markdown(f"**Parameter:** `{rec['parameter_changed']}` · "
                            f"**Delta:** `{rec['suggested_delta']:+.4f}` · "
                            f"**DTW:** `{rec['dtw_deviation_score']}`")
                st.markdown(f"*Created: {rec['created_at']}*")

            with c2:
                current_action = rec.get('action')
                if current_action:
                    badge_cls = 'badge-green' if current_action == 'accept' else 'badge-red'
                    st.markdown(f"<span class='{badge_cls}'>{current_action.upper()}</span>",
                                unsafe_allow_html=True)
                    if rec.get('operator_note'):
                        st.markdown(f"*Note: {rec['operator_note']}*")
                else:
                    with st.form(f"decision_form_{rec['recommendation_id']}"):
                        action = st.selectbox("Action", ["accept", "reject", "defer"])
                        note   = st.text_input("Operator Note (optional)")
                        if st.form_submit_button("Log Decision"):
                            execute('''
                                INSERT INTO decision_log
                                (recommendation_id, action, operator_note, logged_at)
                                VALUES (?,?,?,?)
                            ''', (int(rec['recommendation_id']), action, note,
                                  datetime.utcnow().isoformat()))
                            st.success("Decision logged!")
                            st.cache_data.clear()
                            st.rerun()
