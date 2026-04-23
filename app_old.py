"""
app.py — Sri Lanka CCPI Inflation Forecasting Dashboard (Simplified)
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dateutil.relativedelta import relativedelta

from model_pipeline import (
    CCPI_FILE,
    load_and_clean_data,
    load_and_validate_upload,
    train_models,
    generate_forecast,
    sanity_check_forecast,
)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Inflation Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal CSS
st.markdown("""
<style>
body { font-family: sans-serif; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# GOOGLE DRIVE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _gdrive_available() -> bool:
    """Returns True if Google Drive secrets are configured."""
    try:
        _ = st.secrets["GDRIVE_FILE_ID"]
        _ = st.secrets["GDRIVE_SERVICE_ACCOUNT"]
        return True
    except (KeyError, FileNotFoundError):
        return False


def _upload_to_gdrive(local_path: str) -> None:
    """
    Overwrites the existing Google Drive file with the new Excel.
    Requires secrets: GDRIVE_FILE_ID, GDRIVE_SERVICE_ACCOUNT (JSON string).
    """
    from google.oauth2 import service_account
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    creds_dict = json.loads(st.secrets["GDRIVE_SERVICE_ACCOUNT"])
    creds = service_account.Credentials.from_service_account_info(
        creds_dict,
        scopes=["https://www.googleapis.com/auth/drive"],
    )
    service  = build("drive", "v3", credentials=creds)
    media    = MediaFileUpload(
        local_path,
        mimetype=(
            "application/vnd.openxmlformats-officedocument"
            ".spreadsheetml.sheet"
        ),
    )
    service.files().update(
        fileId=st.secrets["GDRIVE_FILE_ID"],
        media_body=media,
    ).execute()


def _download_from_gdrive() -> None:
    """
    Downloads the latest Book3.xlsx from Google Drive to CCPI_FILE path.
    Called once on startup if the Drive is configured.
    """
    try:
        import gdown
        url = f"https://drive.google.com/uc?id={st.secrets['GDRIVE_FILE_ID']}"
        gdown.download(url, CCPI_FILE, quiet=True)
    except Exception as e:
        st.warning(
            f"⚠️ Could not sync from Google Drive: {e}. "
            "Using the file already on disk."
        )


# ══════════════════════════════════════════════════════════════════════════════
# STARTUP: pull latest file from Google Drive (if configured)
# ══════════════════════════════════════════════════════════════════════════════
if _gdrive_available():
    _download_from_gdrive()


# ══════════════════════════════════════════════════════════════════════════════
# CACHED DATA & MODELS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Loading and cleaning CCPI dataset…", ttl=3600)
def get_data():
    return load_and_clean_data()


@st.cache_resource(show_spinner="Training ensemble models — please wait ~60 s…", ttl=3600)
def get_models(_df):
    return train_models(_df)


try:
    df     = get_data()
    models = get_models(df)
except FileNotFoundError as e:
    st.error(f"**Data file not found.** {e}")
    st.stop()
except Exception as e:
    st.error(f"**Unexpected error during setup:** {e}")
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="header-banner">
  <div class="flag-badge">🇱🇰</div>
  <div class="header-text">
    <h1>Sri Lanka CCPI Inflation Forecasting System</h1>
    <p>Department of Census and Statistics · Ensemble ML Forecast Model · Confidential Working Document</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Data fingerprint bar ──────────────────────────────────────────────────────
last_date      = models["last_date"]
fingerprint    = models["data_fingerprint"]
n_training     = models["n_training_rows"]
file_mod_time  = (
    pd.Timestamp(os.path.getmtime(CCPI_FILE), unit="s").strftime("%d %b %Y %H:%M")
    if os.path.exists(CCPI_FILE) else "unknown"
)
st.markdown(
    f'<div class="fingerprint-bar">'
    f'📂 Data file last modified: <b>{file_mod_time}</b> &nbsp;·&nbsp; '
    f'Training rows: <b>{n_training}</b> &nbsp;·&nbsp; '
    f'Data through: <b>{last_date.strftime("%B %Y")}</b> &nbsp;·&nbsp; '
    f'Fingerprint: <b>{fingerprint}</b>'
    f'</div>',
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# UPLOAD MONTHLY DATA — TOP RIGHT
# ══════════════════════════════════════════════════════════════════════════════
col1, col2 = st.columns([4, 1])
with col2:
    with st.container():
        uploaded_file = st.file_uploader(
            "📤 Upload Monthly Data",
            type=["xlsx"],
            key="book3_upload",
            help="Upload the latest Book3.xlsx to refresh all forecasts. Must include the complete historical dataset.",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.read()

            # ── Validate before accepting ─────────────────────────────
            with st.spinner("Validating uploaded file…"):
                val = load_and_validate_upload(file_bytes, df)

            # Show any non-fatal warnings
            for w in val["warnings"]:
                st.warning(f"⚠️ {w}")

            if not val["ok"]:
                for err in val["errors"]:
                    st.error(f"❌ {err}")
                st.error(
                    "Upload rejected. Please fix the issues above and try again."
                )

            else:
                # ── Validation passed — commit the file ───────────────
                with st.spinner(
                    "Saving file and retraining models… This takes about 60 seconds."
                ):
                    # Write to the live path on disk
                    with open(CCPI_FILE, "wb") as f:
                        f.write(file_bytes)

                    # Persist to Google Drive (if configured)
                    if _gdrive_available():
                        try:
                            _upload_to_gdrive(CCPI_FILE)
                            st.success("☁️ Synced to Google Drive.")
                        except Exception as gdrive_err:
                            st.warning(
                                f"File saved locally but Google Drive sync failed: {gdrive_err}"
                            )

                    # Clear all caches so models retrain on new data
                    st.cache_data.clear()
                    st.cache_resource.clear()

                n_new = val["n_new_rows"]
                st.success(
                    f"✅ Data updated! "
                    f"{'+' + str(n_new) + ' new row(s). ' if n_new else ''}"
                    "Models are retraining — the page will reload."
                )
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — CONTROLS
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Forecast Controls")
    st.markdown("---")

    # BUG FIX 5 — always convert Timestamp to date before passing to date_input
    last_date_d    = last_date.date() if hasattr(last_date, "date") else last_date
    default_future = last_date_d + relativedelta(months=1)
    min_date_d     = last_date_d + relativedelta(months=1)

    target_date = st.date_input(
        "Target Forecast Month",
        value=default_future,
        min_value=min_date_d,
        help="Select any future month to forecast YoY CCPI inflation.",
    )

    st.markdown("---")
    st.markdown("### 📊 Chart Options")
    show_ci = st.checkbox("Show Confidence Intervals", value=True)

    # BUG FIX 7 — clamp slider max so it never goes to 0
    max_history = max(12, len(df))
    history_n   = st.slider(
        "Historical Months to Display", 12, max_history, min(36, max_history)
    )

    st.markdown("---")
    st.markdown("### 📋 Model Info")
    diag = models["diagnostics"]
    st.markdown(
        f"""
        <div style="font-size:0.82rem;color:#475569;line-height:1.8;">
        <b>Walk-Forward CV</b> ({diag['n_splits']} folds, {diag['test_size']}-month test)<br>
        XGBoost MAE &nbsp;&nbsp;→ <b>{diag['xgb_mae']:.2f} pp</b><br>
        SARIMAX MAE &nbsp;→ <b>{diag['sar_mae']:.2f} pp</b><br>
        Ensemble MAE → <b>{diag['ens_mae']:.2f} pp</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.caption(f"Data through **{last_date.strftime('%B %Y')}**")
    st.caption("Model: XGBoost + SARIMAX(2,1,1)(1,1,1,12)")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — KPI ROW
# ══════════════════════════════════════════════════════════════════════════════
latest_inflation = df["YoY_Inflation"].iloc[-1]
prev_inflation   = df["YoY_Inflation"].iloc[-2]
delta            = latest_inflation - prev_inflation
peak             = df["YoY_Inflation"].max()
peak_date        = df["YoY_Inflation"].idxmax().strftime("%b %Y")
roll12           = df["YoY_Inflation"].tail(12).mean()

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="label">Latest Recorded Inflation</div>
            <div class="value">{latest_inflation:.1f}%</div>
            <div class="sub">YoY as of {last_date.strftime('%b %Y')}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    arrow = "↑" if delta > 0 else "↓"
    col_  = "#dc2626" if delta > 0 else "#16a34a"
    st.markdown(
        f"""
        <div class="metric-card" style="border-left-color:{col_};">
            <div class="label">MoM Change</div>
            <div class="value" style="color:{col_};">{arrow} {abs(delta):.2f} pp</div>
            <div class="sub">vs previous month</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="label">Historical Peak</div>
            <div class="value">{peak:.1f}%</div>
            <div class="sub">{peak_date}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="label">12-Month Average</div>
            <div class="value">{roll12:.1f}%</div>
            <div class="sub">trailing 12 months</div>
        </div>""",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# FORECAST SECTION
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    '<div class="section-header">Forecast Output</div>',
    unsafe_allow_html=True,
)

steps_ahead = (
    (target_date.year  - last_date.year)  * 12 +
    (target_date.month - last_date.month)
)

# BUG FIX 6 — clear warning if date not yet in the future
if steps_ahead <= 0:
    st.warning(
        "⚠️ Please select a date **after** the last data point "
        f"({last_date.strftime('%B %Y')}) using the sidebar."
    )
else:
    with st.spinner(f"Generating {steps_ahead}-month ahead forecast…"):
        result = generate_forecast(models, steps_ahead)

    # ── Sanity check on the output ────────────────────────────────────────────
    sanity = sanity_check_forecast(result, latest_inflation)
    if not sanity["ok"]:
        st.error(
            "⚠️ **Forecast sanity check failed.** The results below may be "
            "unreliable. Please verify the uploaded data is correct.\n\n"
            + "\n\n".join(f"• {issue}" for issue in sanity["issues"])
        )

    xgb_r   = result["xgb"]
    sar_r   = result["sar"]
    ens_r   = result["ens"]
    tgt_str = target_date.strftime("%B %Y")

    # ── Ensemble highlight ─────────────────────────────────────────────────
    st.markdown(
        f"""
        <div class="highlight-box">
            <div class="ens-label">
                📌 Ensemble Forecast · {tgt_str} · 
                {steps_ahead} month{'s' if steps_ahead > 1 else ''} ahead
            </div>
            <div class="ens-value">{ens_r['point']:.2f}%</div>
            <div class="ens-ci">
                95% confidence interval: {ens_r['lo']:.2f}% – {ens_r['hi']:.2f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Individual model results ───────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="label">XGBoost Model</div>
                <div class="value">{xgb_r['point']:.2f}%</div>
                <div class="sub">95% CI: {xgb_r['lo']:.2f}% – {xgb_r['hi']:.2f}%</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="label">SARIMAX Model</div>
                <div class="value">{sar_r['point']:.2f}%</div>
                <div class="sub">95% CI: {sar_r['lo']:.2f}% – {sar_r['hi']:.2f}%</div>
            </div>""",
            unsafe_allow_html=True,
        )

    horizon_label = (
        '<span class="chip green">Near-term (≤3 mo)</span>'
        if steps_ahead <= 3 else
        '<span class="chip orange">Medium-term (4–12 mo)</span>'
        if steps_ahead <= 12 else
        '<span class="chip red">Long-term (&gt;12 mo) — higher uncertainty</span>'
    )
    st.markdown(
        f"**Forecast horizon:** {horizon_label} &nbsp;·&nbsp; "
        f"**Ensemble MAE (CV):** {diag['ens_mae']:.2f} pp",
        unsafe_allow_html=True,
    )

    # ── Chart: Historical + Forecast ──────────────────────────────────────
    st.markdown(
        '<div class="section-header">Historical Trend & Forecast</div>',
        unsafe_allow_html=True,
    )

    hist        = df["YoY_Inflation"].tail(history_n)
    forecast_dt = pd.Timestamp(target_date)

    fig = go.Figure()

    # Historical line
    fig.add_trace(go.Scatter(
        x=hist.index, y=hist.values, mode="lines",
        name="Historical YoY Inflation",
        line=dict(color="#0d4f8b", width=2.5),
    ))

    # Dashed connector to forecast
    fig.add_trace(go.Scatter(
        x=[hist.index[-1], forecast_dt],
        y=[hist.values[-1], ens_r["point"]],
        mode="lines",
        line=dict(color="#f59e0b", width=1.5, dash="dot"),
        showlegend=False,
    ))

    # Forecast markers
    fig.add_trace(go.Scatter(
        x=[forecast_dt], y=[ens_r["point"]], mode="markers",
        name="Ensemble Forecast",
        marker=dict(
            symbol="diamond", size=14, color="#f59e0b",
            line=dict(color="#b45309", width=2),
        ),
    ))
    fig.add_trace(go.Scatter(
        x=[forecast_dt], y=[xgb_r["point"]], mode="markers",
        name="XGBoost Forecast",
        marker=dict(symbol="circle", size=10, color="#3b82f6"),
    ))
    fig.add_trace(go.Scatter(
        x=[forecast_dt], y=[sar_r["point"]], mode="markers",
        name="SARIMAX Forecast",
        marker=dict(symbol="square", size=10, color="#8b5cf6"),
    ))

    # Confidence interval band
    if show_ci:
        fig.add_shape(
            type="rect",
            x0=forecast_dt - pd.Timedelta(days=10),
            x1=forecast_dt + pd.Timedelta(days=10),
            y0=ens_r["lo"], y1=ens_r["hi"],
            fillcolor="rgba(245,158,11,0.15)",
            line=dict(color="rgba(245,158,11,0.4)", width=1, dash="dot"),
        )

    fig.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=20, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, showline=True, linecolor="#cbd5e1", title=None),
        yaxis=dict(
            showgrid=True, gridcolor="#e2e8f0", showline=True,
            linecolor="#cbd5e1", title="YoY Inflation (%)", ticksuffix="%",
        ),
        hovermode="x unified",
        font=dict(family="IBM Plex Sans", color="#334155"),
    )
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# ANALYTICS TABS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    '<div class="section-header">Model Analytics</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    ["📊 Feature Importance", "📈 Macro Dashboard", "📋 Model Report"]
)

# ── Tab 1: Feature Importance ─────────────────────────────────────────────────
with tab1:
    fi = models["feature_importance"]
    fig_fi = go.Figure(go.Bar(
        x=fi.values[::-1], y=fi.index[::-1], orientation="h",
        marker=dict(
            color=fi.values[::-1],
            colorscale=[[0, "#bfdbfe"], [1, "#1e3a8a"]],
        ),
    ))
    fig_fi.update_layout(
        height=360, margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="#f8fafc", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor="#e2e8f0", title="Importance Score"),
        yaxis=dict(showgrid=False),
        font=dict(family="IBM Plex Sans", color="#334155"),
    )
    st.plotly_chart(fig_fi, use_container_width=True)
    st.caption("XGBoost feature importances (gain) — top 10 predictors of YoY inflation.")

# ── Tab 2: Macro Dashboard ────────────────────────────────────────────────────
with tab2:
    macro_cols = {
        "Exchange_Rate": "LKR/USD Exchange Rate",
        "Brent_Crude":   "Brent Crude (USD/bbl)",
        "Policy_Rate":   "Policy Rate (SDFR %)",
        "Food_Index":    "CCPI Food Index",
    }
    available = {k: v for k, v in macro_cols.items() if k in df.columns}

    if available:
        cols_list = list(available.items())
        rows = [cols_list[i:i+2] for i in range(0, len(cols_list), 2)]
        for row in rows:
            cl, cr = st.columns(2)
            for widget_col, (col_key, col_label) in zip([cl, cr], row):
                with widget_col:
                    series = df[col_key].tail(history_n)
                    fig_m = go.Figure(go.Scatter(
                        x=series.index, y=series.values,
                        fill="tozeroy", fillcolor="rgba(13,79,139,0.08)",
                        line=dict(color="#0d4f8b", width=2), mode="lines",
                    ))
                    fig_m.update_layout(
                        title=dict(
                            text=col_label,
                            font=dict(size=13, color="#1e3a8a"),
                        ),
                        height=240, margin=dict(l=0, r=0, t=35, b=0),
                        plot_bgcolor="#f8fafc", paper_bgcolor="rgba(0,0,0,0)",
                        showlegend=False,
                        xaxis=dict(
                            showgrid=False, showline=True, linecolor="#cbd5e1"
                        ),
                        yaxis=dict(
                            showgrid=True, gridcolor="#e2e8f0",
                            showline=True, linecolor="#cbd5e1",
                        ),
                        font=dict(family="IBM Plex Sans", color="#334155"),
                    )
                    st.plotly_chart(fig_m, use_container_width=True)

# ── Tab 3: Model Report ────────────────────────────────────────────────────────
with tab3:
    st.markdown("""
    #### Methodology Summary

    This system uses an **ensemble of two complementary models** to forecast
    Sri Lanka's year-on-year CCPI inflation:

    | Component | Type | Key Strengths |
    |-----------|------|---------------|
    | **XGBoost** | Gradient-boosted trees | Captures non-linear macro relationships; uses 48+ engineered features |
    | **SARIMAX(2,1,1)(1,1,1)₁₂** | Seasonal ARIMA + exogenous | Models autocorrelation, seasonality; produces statistically grounded 95% CIs |
    | **Ensemble** | Simple average | Reduces individual model variance; consistently lowest CV error |

    #### Feature Engineering
    - **Lag features** (1, 2, 3, 6, 12 months) — inflation persistence
    - **Rolling mean & std** (3, 6, 12 months) — trend and volatility signals
    - **Exchange rate and oil momentum** (MoM %, 3-month cumulative)
    - **Fourier seasonality terms** (sin/cos of calendar month)
    - **Real interest rate proxy** (Policy Rate − lagged inflation)
    - **All raw CCPI sub-indices and commodity prices** from Book3

    #### Validation Protocol
    Walk-forward cross-validation with **5 folds, adaptive test windows** —
    models are always trained on the past and evaluated on the unseen future.
    MAE results are shown in the sidebar.

    #### Data Update Procedure
    1. Open the app and expand **"🔒 Admin: Update Monthly Data"** in the sidebar.
    2. Enter the admin password.
    3. Upload the new **Book3.xlsx** — it must contain the **full historical
       dataset** with the new month appended as the last row.
    4. The app validates the file automatically and retrains all models.
    5. Confirm the **fingerprint** and **data through** date in the header bar
       match the uploaded file.

    #### Limitations & Assumptions
    - Forecasts beyond **3 months** carry substantially higher uncertainty
    - Exogenous variables (exchange rate, oil) are held at their **last observed values**
    - Structural breaks (policy changes, supply shocks) will cause larger errors
    - The XGBoost 95% CI is a heuristic; use the SARIMAX CI for formal reporting
    """)

    st.markdown("---")
    st.download_button(
        "⬇️ Export Training Data as CSV",
        data=df.to_csv().encode(),
        file_name="ccpi_training_data.csv",
        mime="text/csv",
    )


# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown(
    "<p style='text-align:center;font-size:0.75rem;color:#94a3b8;'>"
    "Sri Lanka Department of Census and Statistics · CCPI Inflation Forecasting System · "
    "Confidential — For Internal Use Only"
    "</p>",
    unsafe_allow_html=True,
)
