"""
Sri Lanka CCPI Inflation Forecasting — Streamlit Frontend  v2.0
Dark editorial aesthetic with teal accents and data-driven design.
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import json

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LK Inflation Forecaster",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ───────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=Inter:wght@300;400;500;600&display=swap');

/* ── Root variables ─────────────────────────────────────────────── */
:root {
  --bg:        #0d1117;
  --surface:   #161b22;
  --surface2:  #1e2530;
  --border:    #30363d;
  --teal:      #00d4a8;
  --teal-dim:  #00a884;
  --amber:     #f0a500;
  --red:       #f85149;
  --text:      #e6edf3;
  --muted:     #8b949e;
  --serif:     'DM Serif Display', Georgia, serif;
  --mono:      'DM Mono', 'Courier New', monospace;
  --sans:      'Inter', system-ui, sans-serif;
}

/* ── Global resets ──────────────────────────────────────────────── */
html, body, [class*="css"] {
  font-family: var(--sans) !important;
  background-color: var(--bg) !important;
  color: var(--text) !important;
}

/* ── Hide Streamlit chrome ──────────────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem 3rem 2rem !important; max-width: 1400px !important; }

/* ── Sidebar ────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: var(--surface) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1.2rem !important; }

/* ── Selectbox & number inputs ──────────────────────────────────── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] input {
  background: var(--surface2) !important;
  border: 1px solid var(--border) !important;
  color: var(--text) !important;
  border-radius: 6px !important;
  font-family: var(--mono) !important;
  font-size: 0.85rem !important;
}
[data-testid="stSelectbox"] > div > div:hover,
[data-testid="stNumberInput"] input:focus {
  border-color: var(--teal) !important;
  box-shadow: 0 0 0 2px rgba(0,212,168,0.15) !important;
}

/* ── Checkbox ───────────────────────────────────────────────────── */
[data-testid="stCheckbox"] span { color: var(--muted) !important; font-size: 0.82rem !important; }

/* ── Buttons ────────────────────────────────────────────────────── */
[data-testid="baseButton-secondary"],
.stButton > button {
  background: transparent !important;
  border: 1px solid var(--teal) !important;
  color: var(--teal) !important;
  font-family: var(--mono) !important;
  font-size: 0.8rem !important;
  letter-spacing: 0.08em !important;
  border-radius: 4px !important;
  transition: all 0.2s !important;
}
.stButton > button:hover {
  background: var(--teal) !important;
  color: var(--bg) !important;
}

/* ── Metric cards (custom, not native) ─────────────────────────── */
.metric-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1.2rem 1.4rem;
  position: relative;
  overflow: hidden;
  transition: border-color 0.2s;
}
.metric-card:hover { border-color: var(--teal-dim); }
.metric-card::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  background: linear-gradient(90deg, var(--teal), transparent);
}
.metric-label {
  font-size: 0.68rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted);
  font-family: var(--mono);
  margin-bottom: 0.5rem;
}
.metric-value {
  font-family: var(--serif);
  font-size: 2.4rem;
  line-height: 1;
  color: var(--teal);
  margin-bottom: 0.3rem;
}
.metric-value.neutral { color: var(--text); }
.metric-value.negative { color: var(--red); }
.metric-value.small { font-size: 1.5rem; color: var(--muted); }
.metric-sub {
  font-size: 0.72rem;
  color: var(--muted);
  font-family: var(--mono);
}

/* ── Section headers ────────────────────────────────────────────── */
.section-label {
  font-family: var(--mono);
  font-size: 0.65rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--teal);
  border-bottom: 1px solid var(--border);
  padding-bottom: 0.5rem;
  margin-bottom: 1rem;
}

/* ── Divider ────────────────────────────────────────────────────── */
.thin-divider {
  border: none;
  border-top: 1px solid var(--border);
  margin: 1.5rem 0;
}

/* ── Model breakdown row ────────────────────────────────────────── */
.model-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.55rem 0.9rem;
  border-radius: 6px;
  margin-bottom: 0.4rem;
  background: var(--surface2);
  border: 1px solid var(--border);
  font-family: var(--mono);
  font-size: 0.83rem;
}
.model-name { color: var(--muted); font-size: 0.75rem; letter-spacing: 0.06em; }
.model-val  { color: var(--text); font-weight: 500; }
.model-weight { color: var(--teal); font-size: 0.7rem; }
.model-row.ensemble {
  background: linear-gradient(90deg, rgba(0,212,168,0.08), transparent);
  border-color: var(--teal-dim);
}
.model-row.ensemble .model-val { color: var(--teal); font-size: 0.95rem; }

/* ── Trend bar ──────────────────────────────────────────────────── */
.trend-bar-wrap {
  background: var(--surface2);
  border-radius: 4px;
  height: 4px;
  width: 100%;
  margin-top: 0.5rem;
  overflow: hidden;
}
.trend-bar-fill {
  height: 100%;
  border-radius: 4px;
  transition: width 0.6s ease;
}

/* ── History table ──────────────────────────────────────────────── */
.hist-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.45rem 0.7rem;
  border-bottom: 1px solid var(--border);
  font-family: var(--mono);
  font-size: 0.8rem;
}
.hist-row:last-child { border-bottom: none; }
.hist-period { color: var(--muted); }
.hist-val { color: var(--text); }
.hist-val.low  { color: var(--teal); }
.hist-val.high { color: var(--red); }

/* ── Alert box ──────────────────────────────────────────────────── */
.alert {
  background: rgba(240,165,0,0.08);
  border: 1px solid rgba(240,165,0,0.3);
  border-left: 3px solid var(--amber);
  border-radius: 6px;
  padding: 0.8rem 1rem;
  font-size: 0.8rem;
  color: var(--muted);
  margin: 0.8rem 0;
}

/* ── Spinner ────────────────────────────────────────────────────── */
[data-testid="stSpinner"] { color: var(--teal) !important; }

/* ── Sidebar labels ─────────────────────────────────────────────── */
[data-testid="stSidebar"] label {
  color: var(--muted) !important;
  font-size: 0.75rem !important;
  letter-spacing: 0.05em !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# IMPORT MODEL  (lazy — only after page loads)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pipeline():
    from inflation_model import CCPIForecastingPipeline
    p = CCPIForecastingPipeline("Book3.xlsx")
    p.run()
    return p

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def color_for(val: float | None) -> str:
    if val is None:        return "neutral"
    if val < 0:            return "negative"
    if val < 3:            return "low"
    return ""

def fmt(val: float | None, dp: int = 2) -> str:
    if val is None: return "—"
    return f"{val:+.{dp}f}%" if val < 0 else f"{val:.{dp}f}%"

def forecast_months() -> list[str]:
    now = datetime.now()
    months = []
    for i in range(0, 13):  # Start from 0 to include current month
        y, m = divmod(now.month - 1 + i, 12)
        months.append(f"{now.year + y}-{m+1:02d}")
    return months

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="margin-bottom:1.5rem">
      <div style="font-family:'DM Serif Display',serif; font-size:1.3rem;
                  color:#e6edf3; line-height:1.2">
        LK Inflation<br>Forecaster
      </div>
      <div style="font-family:'DM Mono',monospace; font-size:0.62rem;
                  color:#00d4a8; letter-spacing:0.14em; margin-top:0.3rem">
        CCPI · BASE YEAR 2021
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">Forecast Period</div>', unsafe_allow_html=True)
    months = forecast_months()
    selected = st.selectbox("Target month", months,
                            format_func=lambda x: x, label_visibility="collapsed")

    st.markdown('<hr class="thin-divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Macro Inputs <span style="color:#30363d">(optional)</span></div>',
                unsafe_allow_html=True)

    use_custom = st.checkbox("Override exogenous variables", value=False)

    petrol = lpgas = lkr_usd = policy_rate = brent = m2 = chicken = coconut = None

    if use_custom:
        col_a, col_b = st.columns(2)
        with col_a:
            petrol      = st.number_input("Petrol (LKR/L)",  min_value=100.0, max_value=600.0, value=309.0, step=1.0)
            lkr_usd     = st.number_input("LKR/USD",         min_value=200.0, max_value=500.0, value=311.0, step=1.0)
            policy_rate = st.number_input("Policy rate (%)", min_value=1.0,   max_value=20.0,  value=8.0,   step=0.25)
            chicken     = st.number_input("Chicken (LKR/kg)",min_value=500.0, max_value=3000.0,value=1270.0,step=10.0)
        with col_b:
            lpgas       = st.number_input("LP Gas (LKR)",    min_value=1000.0,max_value=8000.0,value=4126.0,step=50.0)
            brent       = st.number_input("Brent (USD/bbl)", min_value=30.0,  max_value=150.0, value=72.0,  step=1.0)
            m2          = st.number_input("M2 growth (%)",   min_value=-5.0,  max_value=30.0,  value=0.9,   step=0.1)
            coconut     = st.number_input("Coconut (LKR/ea)",min_value=50.0,  max_value=500.0, value=171.0, step=5.0)

    st.markdown('<hr class="thin-divider">', unsafe_allow_html=True)
    run_btn = st.button("▶  RUN FORECAST", use_container_width=True)

    st.markdown("""
    <div style="margin-top:2rem; font-family:'DM Mono',monospace;
                font-size:0.65rem; color:#30363d; line-height:1.8">
      Data: DCS · CBSL · FAO<br>
      Models: ARIMA · SARIMAX · XGBoost<br>
      Basket: HIES 2019 · 426 items
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex; align-items:baseline; gap:1rem; margin-bottom:0.3rem">
  <span style="font-family:'DM Serif Display',serif; font-size:2rem; color:#e6edf3">
    Sri Lanka Consumer Price Forecast
  </span>
  <span style="font-family:'DM Mono',monospace; font-size:0.7rem;
               color:#00d4a8; letter-spacing:0.12em">YoY CCPI INFLATION</span>
</div>
<div style="font-size:0.8rem; color:#8b949e; margin-bottom:1.5rem; font-family:'Inter',sans-serif">
  Ensemble model — Auto-ARIMA · SARIMAX · XGBoost with inverse-RMSE weighting
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("Initialising models…"):
    try:
        pipeline = load_pipeline()
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# BUILD INPUT FEATURES DICT
# ─────────────────────────────────────────────────────────────────────────────
input_feats: dict | None = None
if use_custom:
    input_feats = {}
    pairs = [
        ("petrol", petrol), ("lpgas", lpgas), ("lkr_usd", lkr_usd),
        ("policy_rate", policy_rate / 100.0 if policy_rate else None),
        ("brent", brent), ("m2_growth", m2 / 100.0 if m2 else None),
        ("chicken", chicken), ("coconut", coconut),
    ]
    for k, v in pairs:
        if v is not None:
            input_feats[k] = v
    if not input_feats:
        input_feats = None

# ─────────────────────────────────────────────────────────────────────────────
# RUN FORECAST
# ─────────────────────────────────────────────────────────────────────────────
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_month"  not in st.session_state:
    st.session_state.last_month  = None

# Auto-run on load or when button pressed
if run_btn or st.session_state.last_result is None or st.session_state.last_month != selected:
    with st.spinner(f"Forecasting {selected} …"):
        try:
            result = pipeline.predict_yoy_month(selected, input_feats)
            st.session_state.last_result = result
            st.session_state.last_month  = selected
        except Exception as e:
            st.error(f"Forecast error: {e}")
            st.stop()

result = st.session_state.last_result
if result is None:
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# MAIN LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
left, right = st.columns([5, 3], gap="large")

with left:
    # ── Primary metric ────────────────────────────────────────────────────
    ens   = result.get("ensemble_yoy", 0.0) or 0.0
    trend = result.get("recent_trend_yoy", ens)
    delta = ens - trend
    css_class = "negative" if ens < 0 else ("neutral" if ens < 1.5 else "")

    bar_pct = min(max((ens / 10) * 100, 2), 100)
    bar_col = "#f85149" if ens > 6 else ("#f0a500" if ens > 3 else "#00d4a8")

    st.markdown(f"""
    <div class="metric-card" style="margin-bottom:1rem">
      <div class="metric-label">Ensemble YoY Forecast · {selected}</div>
      <div class="metric-value {css_class}">{ens:.2f}%</div>
      <div class="metric-sub">
        6-month trend: {trend:.2f}%
        &nbsp;·&nbsp;
        Δ trend: {"+" if delta >= 0 else ""}{delta:.2f} pp
      </div>
      <div class="trend-bar-wrap">
        <div class="trend-bar-fill"
             style="width:{bar_pct:.1f}%; background:{bar_col}"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Model breakdown ───────────────────────────────────────────────────
    st.markdown('<div class="section-label" style="margin-top:1.2rem">Model Breakdown</div>',
                unsafe_allow_html=True)

    w = result.get("ensemble_weights", {})
    models = [
        ("Auto-ARIMA",  result.get("arima_yoy"),   w.get("arima",  0)),
        ("SARIMAX",     result.get("sarimax_yoy"),  w.get("sarimax",0)),
        ("XGBoost",     result.get("xgb_yoy"),      w.get("xgb",   0)),
    ]
    for name, val, weight in models:
        disp = fmt(val) if val is not None else "—"
        st.markdown(f"""
        <div class="model-row">
          <span class="model-name">{name}</span>
          <span style="display:flex; gap:1.5rem; align-items:center">
            <span class="model-weight">w={weight:.3f}</span>
            <span class="model-val">{disp}</span>
          </span>
        </div>
        """, unsafe_allow_html=True)

    # Ensemble total
    st.markdown(f"""
    <div class="model-row ensemble">
      <span class="model-name" style="color:#e6edf3">Ensemble</span>
      <span style="display:flex; gap:1.5rem; align-items:center">
        <span class="model-weight">← recommended</span>
        <span class="model-val">{fmt(ens)}</span>
      </span>
    </div>
    """, unsafe_allow_html=True)

    # ── CBSL context note ─────────────────────────────────────────────────
    if ens > 5:
        note_text = "Forecast above CBSL 5%±2% comfort band."
        note_col  = "#f85149"
    elif ens < 0:
        note_text = "Deflationary territory — verify component inputs."
        note_col  = "#f0a500"
    else:
        note_text = f"Within CBSL 5%±2% target range." if abs(ens - 5) < 2 else \
                    f"Below CBSL 5%±2% inflation target band."
        note_col  = "#00d4a8"

    st.markdown(f"""
    <div class="alert">
      <span style="color:{note_col}; font-weight:600">◉</span>&nbsp;
      {note_text}
      CBSL target band: <strong>3–7%</strong>.
    </div>
    """, unsafe_allow_html=True)

    # ── Input overrides shown ─────────────────────────────────────────────
    used = result.get("input_used", {})
    if used:
        st.markdown('<div class="section-label" style="margin-top:1rem">Applied Overrides</div>',
                    unsafe_allow_html=True)
        pairs_str = "&nbsp;·&nbsp;".join(
            f'<span style="color:#e6edf3">{k}</span>=<span style="color:#00d4a8">{v}</span>'
            for k, v in used.items()
        )
        st.markdown(f"""
        <div style="font-family:'DM Mono',monospace; font-size:0.75rem;
                    color:#8b949e; line-height:2; background:var(--surface2);
                    border:1px solid var(--border); border-radius:6px;
                    padding:0.7rem 1rem; word-break:break-all">
          {pairs_str}
        </div>
        """, unsafe_allow_html=True)

with right:
    # ── Historical YoY panel ──────────────────────────────────────────────
    st.markdown('<div class="section-label">Recent History</div>', unsafe_allow_html=True)

    try:
        hist = pipeline.get_historical_yoy()
        recent = hist.tail(12)

        yoy_vals = recent["yoy"].values
        max_val  = max(abs(yoy_vals.max()), abs(yoy_vals.min()), 0.1)

        for _, row in recent.iterrows():
            period = row["date"]
            val    = row["yoy"]
            bar_w  = min(abs(val) / max_val * 100, 100)
            col    = "#00d4a8" if val < 4 else ("#f0a500" if val < 8 else "#f85149")
            css    = "low" if val < 4 else ("" if val < 8 else "high")

            st.markdown(f"""
            <div class="hist-row">
              <span class="hist-period">{period}</span>
              <div style="display:flex; align-items:center; gap:0.6rem">
                <div style="width:60px; height:3px; background:#1e2530; border-radius:2px; overflow:hidden">
                  <div style="width:{bar_w:.0f}%; height:100%; background:{col}; border-radius:2px"></div>
                </div>
                <span class="hist-val {css}">{val:.2f}%</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

    except Exception as e:
        st.caption(f"Could not load history: {e}")

    # ── Mini stat cards ───────────────────────────────────────────────────
    st.markdown('<div class="section-label" style="margin-top:1.2rem">Snapshot</div>',
                unsafe_allow_html=True)

    try:
        last_yoy  = float(hist["yoy"].iloc[-1])
        last_ccpi = float(hist["ccpi"].iloc[-1]) if "ccpi" in hist.columns else None
        yoy_12    = hist["yoy"].tail(12)
        peak_12   = float(yoy_12.max())
        low_12    = float(yoy_12.min())

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Latest YoY</div>
              <div class="metric-value small">{last_yoy:.2f}%</div>
              <div class="metric-sub">Mar 2026</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">CCPI Index</div>
              <div class="metric-value small">{last_ccpi:.1f}</div>
              <div class="metric-sub">Base 2021=100</div>
            </div>
            """, unsafe_allow_html=True)

        c3, c4 = st.columns(2)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">12m Peak</div>
              <div class="metric-value small" style="color:#f0a500">{peak_12:.2f}%</div>
              <div class="metric-sub">trailing 12 months</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">12m Low</div>
              <div class="metric-value small" style="color:#00d4a8">{low_12:.2f}%</div>
              <div class="metric-sub">trailing 12 months</div>
            </div>
            """, unsafe_allow_html=True)

    except Exception as e:
        st.caption(f"Stats error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# BOTTOM SECTION — FULL FORECAST RANGE
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<hr class="thin-divider">', unsafe_allow_html=True)
st.markdown('<div class="section-label">12-Month Forward Forecast</div>',
            unsafe_allow_html=True)

with st.spinner("Building 12-month outlook …"):
    rows = []
    for m in forecast_months():
        try:
            r = pipeline.predict_yoy_month(m, input_feats)
            rows.append({
                "Month":    m,
                "ARIMA":    r.get("arima_yoy"),
                "SARIMAX":  r.get("sarimax_yoy"),
                "XGBoost":  r.get("xgb_yoy"),
                "Ensemble": r.get("ensemble_yoy"),
            })
        except Exception:
            rows.append({"Month": m, "ARIMA": None, "SARIMAX": None,
                         "XGBoost": None, "Ensemble": None})

fwd_df = pd.DataFrame(rows)

# Render as styled HTML table
def table_row(row, highlight: bool = False) -> str:
    bg = "background:rgba(0,212,168,0.06);" if highlight else ""
    ens = row["Ensemble"]
    ens_col = "#f85149" if ens and ens > 6 else ("#f0a500" if ens and ens > 3 else "#00d4a8")

    def cell(v):
        if v is None: return '<td style="color:#30363d">—</td>'
        col = "#8b949e"
        return f'<td style="color:{col}; font-family:DM Mono,monospace">{v:.2f}%</td>'

    ens_cell = (f'<td style="color:{ens_col}; font-family:DM Mono,monospace;'
                f'font-weight:600">{ens:.2f}%</td>') if ens is not None else \
               '<td style="color:#30363d">—</td>'

    return (f'<tr style="{bg}">'
            f'<td style="font-family:DM Mono,monospace; color:#e6edf3; padding:0.45rem 0.8rem">'
            f'{row["Month"]}</td>'
            + cell(row["ARIMA"]) + cell(row["SARIMAX"]) + cell(row["XGBoost"])
            + ens_cell + '</tr>')

header = """
<thead>
<tr style="border-bottom:2px solid #30363d">
  <th style="text-align:left; padding:0.4rem 0.8rem; font-family:DM Mono,monospace;
             font-size:0.65rem; letter-spacing:0.1em; color:#8b949e; text-transform:uppercase">
    Month</th>
  <th style="text-align:left; padding:0.4rem 0.8rem; font-family:DM Mono,monospace;
             font-size:0.65rem; letter-spacing:0.1em; color:#8b949e; text-transform:uppercase">
    ARIMA</th>
  <th style="text-align:left; padding:0.4rem 0.8rem; font-family:DM Mono,monospace;
             font-size:0.65rem; letter-spacing:0.1em; color:#8b949e; text-transform:uppercase">
    SARIMAX</th>
  <th style="text-align:left; padding:0.4rem 0.8rem; font-family:DM Mono,monospace;
             font-size:0.65rem; letter-spacing:0.1em; color:#8b949e; text-transform:uppercase">
    XGBoost</th>
  <th style="text-align:left; padding:0.4rem 0.8rem; font-family:DM Mono,monospace;
             font-size:0.65rem; letter-spacing:0.1em; color:#00d4a8; text-transform:uppercase">
    Ensemble ▲</th>
</tr>
</thead>"""

body_rows = "".join(
    table_row(row, highlight=(row["Month"] == selected))
    for _, row in fwd_df.iterrows()
)

st.markdown(f"""
<div style="background:var(--surface, #161b22); border:1px solid #30363d;
            border-radius:10px; overflow:hidden">
  <table style="width:100%; border-collapse:collapse; font-size:0.83rem">
    {header}
    <tbody>{body_rows}</tbody>
  </table>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-top:2.5rem; padding-top:1rem; border-top:1px solid #21262d;
            display:flex; justify-content:space-between; align-items:center;
            font-family:'DM Mono',monospace; font-size:0.65rem; color:#30363d">
  <span>DCS · CBSL · FAO · World Bank · CPC  |  CCPI Base 2021=100  |  426 items</span>
  <span>Forecasts are for research purposes only · Not financial advice</span>
</div>
""", unsafe_allow_html=True)