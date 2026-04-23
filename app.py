"""
app.py — Sri Lanka CCPI Inflation Forecasting Dashboard
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dateutil.relativedelta import relativedelta
from datetime import date

from model_pipeline import (
    CCPI_FILE,
    load_and_clean_data,
    load_and_validate_upload,
    train_models,
    generate_forecast,
    sanity_check_forecast,
)

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Inflation Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── STYLES ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
html, body, [class*="css"] {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', sans-serif;
  background: #080E14;
  color: #C8D8E8;
}
.stApp {
  background: radial-gradient(ellipse 140% 70% at 0% 0%, #0D1E2E 0%, #080E14 55%);
}
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] { background: transparent !important; }
[data-testid="stSidebar"] { display: none !important; }
section[data-testid="stSidebarContent"] { display: none !important; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1400px; }

/* ── HEADER ── */
.dash-eyebrow {
  font-family: 'Segoe UI', Arial, sans-serif;
  font-size: .75rem; letter-spacing: .2em; text-transform: uppercase;
  color: #2A7AAF; margin-bottom: .5rem; font-weight: 600;
}
.dash-title {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 2.4rem; font-weight: 700;
  color: #EAF2FA; line-height: 1.1; margin: 0;
}
.dash-sub {
  font-family: 'Segoe UI', Arial, sans-serif; font-size: .8rem;
  color: #2D4A5E; margin-top: .5rem; letter-spacing: .08em;
}
.header-divider {
  border: none; border-top: 1px solid #1A2D40;
  margin: 1.5rem 0 1.8rem;
}

/* ── SELECT BOXES (month/year dropdowns + history) ── */
[data-testid="stSelectbox"] > div > div {
  background: #0C1826 !important;
  border: 1px solid #1E3549 !important;
  border-radius: 5px !important;
  color: #C8D8E8 !important;
}
[data-testid="stSelectbox"] label {
  font-family: 'Segoe UI', Arial, sans-serif !important;
  font-size: .75rem !important; letter-spacing: .12em !important;
  text-transform: uppercase !important; color: #3A6A8A !important; font-weight: 600 !important;
}
[data-baseweb="select"] { background: transparent !important; }
[data-baseweb="popover"] { background: #0C1826 !important; border: 1px solid #1E3549 !important; }
[data-baseweb="menu"] { background: #0C1826 !important; }
[data-baseweb="option"]:hover { background: #132030 !important; }

/* ── CHECKBOX ── */
div[data-testid="stCheckbox"] label { 
  font-family: 'Segoe UI', Arial, sans-serif !important;
  font-size: .8rem !important; color: #5A8AAA !important;
  letter-spacing: 0 !important; font-weight: 500 !important;
}

/* ── KPI CARDS ── */
.kpi-row {
  display: flex; gap: 1px; margin-bottom: 2rem;
  background: #131F2B; border-radius: 8px; overflow: hidden;
  border: 1px solid #1A2D40;
}
.kpi {
  flex: 1; background: #0A1520; padding: 1.4rem 1.8rem;
  position: relative; transition: background .18s;
}
.kpi:hover { background: #0D1C2C; }
.kpi::before {
  content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
  background: #1A4A6A;
}
.kpi.hi::before { background: linear-gradient(90deg, #1A6A9A, #3AAFE0); }
.kpi-lbl {
  font-family: 'Segoe UI', Arial, sans-serif; font-size: .7rem;
  letter-spacing: .12em; text-transform: uppercase; color: #2D4A5E; margin-bottom: .55rem; font-weight: 600;
}
.kpi-val {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 2rem; font-weight: 700;
  color: #EAF2FA; line-height: 1;
}
.kpi-note { font-family: 'Segoe UI', Arial, sans-serif; font-size: .75rem; color: #2D4A5E; margin-top: .4rem; }
.kpi-note.up { color: #2EAA6A; }
.kpi-note.dn { color: #AA3A2E; }

/* ── SECTION DIVIDER LABEL ── */
.sec-lbl {
  font-family: 'Segoe UI', Arial, sans-serif; font-size: .75rem;
  letter-spacing: .15em; text-transform: uppercase; color: #2A7AAF;
  display: flex; align-items: center; gap: .8rem; margin-bottom: 1.2rem; font-weight: 600;
}
.sec-lbl::after { content: ''; flex: 1; height: 1px; background: #1A2D40; }

/* ── FORECAST CARDS ── */
.fc-row { display: flex; gap: 1rem; margin-bottom: 2rem; flex-wrap: wrap; }
.fc {
  flex: 1; min-width: 170px; background: #0A1520;
  border: 1px solid #1A2D40; border-radius: 6px;
  padding: 1.3rem 1.6rem; position: relative; overflow: hidden;
}
.fc.primary { border-color: #1A4A6A; background: #0C1A28; }
.fc-model {
  font-family: 'Segoe UI', Arial, sans-serif; font-size: .7rem;
  letter-spacing: .12em; text-transform: uppercase; color: #2D4A5E; margin-bottom: .5rem; font-weight: 600;
}
.fc-val {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 2.1rem;
  font-weight: 700; color: #2EAADF; line-height: 1;
}
.fc.primary .fc-val { color: #4DCFF5; font-size: 2.4rem; }
.fc-ci {
  font-family: 'Segoe UI', Arial, sans-serif; font-size: .72rem;
  color: #2D4A5E; margin-top: .4rem; font-weight: 500;
}

/* ── UPLOAD BUTTON (expander-style) ── */
[data-testid="stExpander"] {
  background: #0A1520 !important;
  border: 1px solid #1A2D40 !important;
  border-radius: 6px !important;
}
[data-testid="stExpander"] summary {
  font-family: 'Segoe UI', Arial, sans-serif !important;
  font-size: .8rem !important; letter-spacing: .1em !important;
  text-transform: uppercase !important; color: #3A8EBF !important;
  padding: .8rem 1rem !important; font-weight: 600 !important;
}
[data-testid="stExpander"] summary:hover { color: #5ACFF0 !important; }
[data-testid="stExpander"] summary svg { fill: #3A8EBF !important; }

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] {
  background: #060E18 !important; border: 1px dashed #1A3A50 !important;
  border-radius: 5px !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] * { color: #2D4A5E !important; }
[data-testid="stFileUploader"] button {
  background: #0D2035 !important; color: #3AAFE0 !important;
  border: 1px solid #1A4A6A !important; border-radius: 4px !important;
  font-family: 'Segoe UI', Arial, sans-serif !important;
  font-size: .8rem !important; letter-spacing: .08em !important; font-weight: 600 !important;
}

/* ── MISC ── */
hr { border-color: #1A2D40 !important; margin: 1.5rem 0 !important; }
[data-testid="stAlert"] {
  background: #0C1C2A !important; border: 1px solid #1A3A50 !important;
  color: #8AAABF !important; border-radius: 5px !important;
}
.js-plotly-plot { border-radius: 6px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ── DATA LOADING ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…", ttl=3600)
def get_data():
    return load_and_clean_data()

@st.cache_resource(show_spinner="Training models…", ttl=3600)
def get_models(_df):
    return train_models(_df)

try:
    df     = get_data()
    models = get_models(df)
except FileNotFoundError as e:
    st.error(f"**Data file not found.** {e}")
    st.stop()
except Exception as e:
    st.error(f"**Setup error:** {e}")
    st.stop()

# ── HEADER ROW ────────────────────────────────────────────────────────────────
last_date   = models["last_date"]
last_date_d = last_date.date() if hasattr(last_date, "date") else last_date

col_title, col_controls = st.columns([2, 3])

with col_title:
    st.markdown(f"""
    <div class="dash-eyebrow">Central Bank of Sri Lanka · Monetary Analysis</div>
    <div class="dash-title">Inflation Forecasting</div>
    <div class="dash-sub">CCPI · Latest data: {df.index[-1].strftime('%B %Y')} · YoY %</div>
    """, unsafe_allow_html=True)

with col_controls:
    st.markdown("<div style='height:.2rem'></div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns([2, 2, 2, 2])

    # Build month/year options starting from 1 month after last data
    MONTHS = ["January","February","March","April","May","June",
              "July","August","September","October","November","December"]

    default_target = last_date_d + relativedelta(months=1)
    year_options   = list(range(default_target.year, default_target.year + 6))

    with c1:
        sel_month = st.selectbox(
            "Forecast Month",
            MONTHS,
            index=default_target.month - 1,
        )
    with c2:
        sel_year = st.selectbox(
            "Forecast Year",
            year_options,
            index=0,
        )
    with c3:
        history_n = st.selectbox(
            "History to Show",
            [12, 24, 36, 48, 60],
            index=2,
            format_func=lambda x: f"{x} months",
        )
    with c4:
        st.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)
        show_ci = st.checkbox("Confidence Intervals", value=True)

# Convert selections to a date object (always 1st of month)
target_month_num = MONTHS.index(sel_month) + 1
target_date      = date(sel_year, target_month_num, 1)

st.markdown('<hr class="header-divider">', unsafe_allow_html=True)

# ── KEY METRICS ───────────────────────────────────────────────────────────────
latest_inflation = df["YoY_Inflation"].iloc[-1]
prev_inflation   = df["YoY_Inflation"].iloc[-2]
delta            = latest_inflation - prev_inflation
peak             = df["YoY_Inflation"].max()
peak_date        = df["YoY_Inflation"].idxmax().strftime("%b %Y")
roll12           = df["YoY_Inflation"].tail(12).mean()

delta_cls  = "up" if delta > 0 else "dn"
delta_sign = "▲" if delta > 0 else "▼"

st.markdown(f"""
<div class="kpi-row">
  <div class="kpi hi">
    <div class="kpi-lbl">Latest Inflation</div>
    <div class="kpi-val">{latest_inflation:.1f}%</div>
    <div class="kpi-note {delta_cls}">{delta_sign} {abs(delta):.2f} pp vs prior month</div>
  </div>
  <div class="kpi">
    <div class="kpi-lbl">Historical Peak</div>
    <div class="kpi-val">{peak:.1f}%</div>
    <div class="kpi-note">{peak_date}</div>
  </div>
  <div class="kpi">
    <div class="kpi-lbl">12-Month Average</div>
    <div class="kpi-val">{roll12:.1f}%</div>
    <div class="kpi-note">trailing 12 months</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── FORECAST ─────────────────────────────────────────────────────────────────
steps_ahead = (
    (target_date.year  - last_date.year)  * 12 +
    (target_date.month - last_date.month)
)

if steps_ahead <= 0:
    st.warning(f"Please select a month after {last_date.strftime('%B %Y')}.")
    st.stop()

with st.spinner("Generating forecast…"):
    result = generate_forecast(models, steps_ahead)

sanity = sanity_check_forecast(result, latest_inflation)
if not sanity["ok"]:
    st.error("⚠️ Forecast sanity check failed. Verify data is correct.")

ens_r   = result["ens"]
xgb_r   = result["xgb"]
sar_r   = result["sar"]
tgt_str = f"{sel_month} {sel_year}"

st.markdown(f'<div class="sec-lbl">Forecast · {tgt_str}</div>', unsafe_allow_html=True)

st.markdown(f"""
<div class="fc-row">
  <div class="fc primary">
    <div class="fc-model">Ensemble</div>
    <div class="fc-val">{ens_r['point']:.2f}%</div>
    <div class="fc-ci">{ens_r['lo']:.2f}% – {ens_r['hi']:.2f}% confidence interval</div>
  </div>
  <div class="fc">
    <div class="fc-model">XGBoost</div>
    <div class="fc-val">{xgb_r['point']:.2f}%</div>
    <div class="fc-ci">{xgb_r['lo']:.2f}% – {xgb_r['hi']:.2f}% CI</div>
  </div>
  <div class="fc">
    <div class="fc-model">SARIMAX</div>
    <div class="fc-val">{sar_r['point']:.2f}%</div>
    <div class="fc-ci">{sar_r['lo']:.2f}% – {sar_r['hi']:.2f}% CI</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── CHART ────────────────────────────────────────────────────────────────────
st.markdown('<div class="sec-lbl">Historical & Forecast</div>', unsafe_allow_html=True)

hist        = df["YoY_Inflation"].tail(history_n)
forecast_dt = pd.Timestamp(target_date)
fig         = go.Figure()

fig.add_trace(go.Scatter(
    x=hist.index, y=hist.values, mode="lines", name="Historical",
    line=dict(color="#3AAFE0", width=2),
    hovertemplate="%{x|%b %Y}: <b>%{y:.2f}%</b><extra></extra>",
))
fig.add_trace(go.Scatter(
    x=[hist.index[-1], forecast_dt],
    y=[hist.values[-1], ens_r["point"]],
    mode="lines", line=dict(color="#5ACFF0", width=1.5, dash="dot"),
    showlegend=False, hoverinfo="skip",
))
if show_ci:
    fig.add_shape(
        type="rect",
        x0=forecast_dt - pd.Timedelta(days=12),
        x1=forecast_dt + pd.Timedelta(days=12),
        y0=ens_r["lo"], y1=ens_r["hi"],
        fillcolor="rgba(58,175,224,0.12)", line=dict(width=0),
    )
fig.add_trace(go.Scatter(
    x=[forecast_dt], y=[ens_r["point"]],
    mode="markers", name=f"Forecast ({tgt_str})",
    marker=dict(size=10, color="#5ACFF0", symbol="circle",
                line=dict(color="#EAF2FA", width=2)),
    hovertemplate=f"{tgt_str}: <b>%{{y:.2f}}%</b><extra>Ensemble</extra>",
))

fig.update_layout(
    height=420, margin=dict(l=0, r=0, t=10, b=0),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(12,22,32,0.5)",
    font=dict(family="Segoe UI, Arial, sans-serif", size=11, color="#3A6A8A"),
    xaxis=dict(gridcolor="#0F1E2C", linecolor="#1A2D40",
               tickformat="%b %Y", tickfont=dict(size=10)),
    yaxis=dict(title="YoY Inflation (%)", gridcolor="#0F1E2C",
               linecolor="#1A2D40", ticksuffix="%", tickfont=dict(size=10)),
    legend=dict(bgcolor="rgba(8,14,20,0.85)", bordercolor="#1A2D40",
                borderwidth=1, font=dict(size=10)),
    hovermode="x unified",
)

st.plotly_chart(fig, use_container_width=True)

# ── UPLOAD DATA (collapsed at bottom) ────────────────────────────────────────
st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
with st.expander("⬆  Update Dataset · Upload Book3.xlsx"):
    uploaded_file = st.file_uploader(
        "Upload the complete CCPI dataset (.xlsx)",
        type=["xlsx"],
        key="book3_upload",
        help="Upload Book3.xlsx with all required CCPI columns.",
    )
    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        with st.spinner("Validating…"):
            val = load_and_validate_upload(file_bytes, df)
        for w in val["warnings"]:
            st.warning(f"⚠️ {w}")
        if not val["ok"]:
            for err in val["errors"]:
                st.error(f"❌ {err}")
        else:
            with st.spinner("Retraining models…"):
                with open(CCPI_FILE, "wb") as f:
                    f.write(file_bytes)
                st.cache_data.clear()
                st.cache_resource.clear()
            st.success(f"✅ Dataset updated — {val['n_new_rows']} new rows added.")
            st.rerun()