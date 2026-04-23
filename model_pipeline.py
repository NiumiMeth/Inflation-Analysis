"""
model_pipeline.py — Sri Lanka CCPI Inflation Forecasting Backend

Bug fixes applied (vs original):
  BUG 1 — Electricity Tariff idx (and any all-NaN col) now dropped BEFORE
           ffill/dropna, preventing dropna() from wiping every row.
  BUG 2 — _engineer_features dropna() was unconditional; now uses
           dropna(subset=eng_cols) so sparse unrelated cols don't kill rows.
  BUG 3 — Policy_Rate, M2 Growth, Pvt Credit (stored as 0.07) now scaled ×100
           to percentage (7.0) before modelling.
  BUG 4 — Book3 already contains pre-computed lag/rolling cols that cover only
           part of the date range; they're now dropped before re-engineering to
           avoid NaN conflicts.
  BUG 5 — SARIMAX CV guard added: skips fold if train data < 24 rows.

New additions:
  - load_and_validate_upload(): validates an uploaded file before accepting it.
  - Explicit sheet_name parameter in pd.read_excel() to prevent wrong-sheet reads.
  - Column presence check after rename to catch format drift early.
  - All public functions have clear docstrings and return types.
"""

import hashlib
import os
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

# ── File paths ──────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
CCPI_FILE    = os.path.join(BASE_DIR, "Book3.xlsx")
WEIGHTS_FILE = os.path.join(BASE_DIR, "Book4.xlsx")

# The sheet name inside Book3.xlsx that contains CCPI data.
# Change this if your workbook uses a different sheet name.
CCPI_SHEET_NAME = 0   # 0 = first sheet; replace with "Sheet1" / "Data" etc.

# Minimum number of rows (months) required in an uploaded file.
# Set to the number of historical rows in your current Book3.
MIN_REQUIRED_ROWS = 24

# Columns Book3 stores as decimals (e.g. 0.07) that the model needs as % (7.0)
_DECIMAL_COLS = [
    "YoY_Inflation", "MoM Change %", "12m Moving Avg Inf %",
    "Food YoY Infl %", "YoY Lag 1m", "Policy_Rate",
    "M2 Growth % YoY", "Pvt Credit Growth % YoY",
]

# Columns that MUST exist after renaming — used for upload validation
REQUIRED_COLS_RAW = [
    "Year", "Month", "CCPI Index (All Items)", "YoY Inflation %",
]


# ══════════════════════════════════════════════════════════════════════════════
# 0. UPLOAD VALIDATION  (called by app.py before accepting a new file)
# ══════════════════════════════════════════════════════════════════════════════

def load_and_validate_upload(file_bytes: bytes, current_df: pd.DataFrame) -> dict:
    """
    Validates an uploaded Excel file before it replaces the live dataset.

    Parameters
    ----------
    file_bytes   : raw bytes from st.file_uploader
    current_df   : the DataFrame currently powering the dashboard

    Returns
    -------
    dict with keys:
        ok      (bool)   — True if the file passed all checks
        errors  (list)   — human-readable error strings (empty when ok=True)
        warnings(list)   — non-fatal notices
        df      (pd.DataFrame | None) — parsed DataFrame if ok=True, else None
        n_new_rows (int) — how many rows are NEW vs current data
    """
    errors   = []
    warnings_list = []
    result_df = None

    # ── 1. Parse the file ────────────────────────────────────────────────────
    try:
        import io
        tmp = pd.read_excel(
            io.BytesIO(file_bytes),
            header=3,
            sheet_name=CCPI_SHEET_NAME,
        )
        tmp.columns = [str(c).replace("\n", " ").strip() for c in tmp.columns]
    except Exception as e:
        errors.append(f"Could not read the Excel file: {e}")
        return _val_result(False, errors, warnings_list, None, 0)

    # ── 2. Required columns ──────────────────────────────────────────────────
    missing_cols = [c for c in REQUIRED_COLS_RAW if c not in tmp.columns]
    if missing_cols:
        errors.append(
            f"Missing required columns: {missing_cols}. "
            "Make sure you are uploading the correct Book3.xlsx template."
        )
        return _val_result(False, errors, warnings_list, None, 0)

    # ── 3. Row count — must include full history ─────────────────────────────
    data_rows = tmp.dropna(subset=["Year", "Month"], how="all")
    n_uploaded = len(data_rows)
    n_current  = len(current_df) if current_df is not None else 0

    if n_uploaded < MIN_REQUIRED_ROWS:
        errors.append(
            f"Uploaded file has only {n_uploaded} data rows. "
            f"At least {MIN_REQUIRED_ROWS} rows are required. "
            "Ensure the file contains the FULL historical dataset."
        )

    if current_df is not None and n_uploaded < n_current - 2:
        errors.append(
            f"Uploaded file has {n_uploaded} rows but current data has "
            f"{n_current} rows. Uploading this file would LOSE historical data. "
            "Please upload the complete dataset including all past months."
        )

    if errors:
        return _val_result(False, errors, warnings_list, None, 0)

    # ── 4. Try full pipeline parse ────────────────────────────────────────────
    try:
        import io
        # Write bytes to a temp file for load_and_clean_data to consume
        tmp_path = "/tmp/_ccpi_upload_validate.xlsx"
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)

        parsed_df = _load_and_clean(tmp_path)
    except Exception as e:
        errors.append(
            f"File parsed OK but failed during feature engineering: {e}. "
            "Check that all numeric columns contain valid numbers."
        )
        return _val_result(False, errors, warnings_list, None, 0)

    # ── 5. Sanity: YoY_Inflation range ───────────────────────────────────────
    inf_min = parsed_df["YoY_Inflation"].min()
    inf_max = parsed_df["YoY_Inflation"].max()
    if inf_min < -20 or inf_max > 200:
        warnings_list.append(
            f"YoY_Inflation contains unusual values "
            f"(min={inf_min:.1f}%, max={inf_max:.1f}%). "
            "Verify the data before relying on forecasts."
        )

    # ── 6. New rows count ─────────────────────────────────────────────────────
    n_new = max(0, len(parsed_df) - n_current)

    result_df = parsed_df
    return _val_result(True, errors, warnings_list, result_df, n_new)


def _val_result(ok, errors, warnings_list, df, n_new):
    return {
        "ok":         ok,
        "errors":     errors,
        "warnings":   warnings_list,
        "df":         df,
        "n_new_rows": n_new,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def load_and_clean_data() -> pd.DataFrame:
    """
    Reads Book3.xlsx from disk, cleans it, engineers features, and returns a
    model-ready DataFrame with a monthly DateTimeIndex.
    """
    if not os.path.exists(CCPI_FILE):
        raise FileNotFoundError(
            f"Cannot find '{CCPI_FILE}'.\n"
            "Ensure Book3.xlsx is in the same folder as this script."
        )
    return _load_and_clean(CCPI_FILE)


def _load_and_clean(filepath: str) -> pd.DataFrame:
    """
    Internal loader — accepts an explicit filepath so both the live file
    and temporary upload-validation copies can reuse the same logic.
    """
    # ── Read (header row is index 3) ─────────────────────────────────────────
    df = pd.read_excel(
        filepath,
        header=3,
        sheet_name=CCPI_SHEET_NAME,   # explicit sheet — prevents wrong-tab reads
    )
    df.columns = [str(c).replace("\n", " ").strip() for c in df.columns]

    # ── Date index ───────────────────────────────────────────────────────────
    df["Date"] = pd.to_datetime(
        df["Year"].astype(str) + "-" + df["Month"].astype(str),
        format="%Y-%b",
    )
    df.set_index("Date", inplace=True)
    df.sort_index(inplace=True)

    # ── Rename key columns ───────────────────────────────────────────────────
    df.rename(columns={
        "CCPI Index (All Items)": "CCPI",
        "YoY Inflation %":        "YoY_Inflation",
        "CCPI Food Index":        "Food_Index",
        "CCPI Non- Food Index":   "Non_Food_Index",
        "CCPI Housing Index":     "Housing_Index",
        "CCPI Transport Index":   "Transport_Index",
        "Policy Rate % (SDFR)":   "Policy_Rate",
        "LKR/USD Rate":           "Exchange_Rate",
        "Brent Crude USD/bbl":    "Brent_Crude",
    }, inplace=True)

    # ── Guard: critical columns must exist after rename ───────────────────────
    for col in ("CCPI", "YoY_Inflation"):
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found after renaming. "
                "Check that the uploaded file matches the expected Book3 format."
            )

    # ── Coerce to numeric ─────────────────────────────────────────────────────
    df.replace(["N/A", "-", "—", "n/a", ""], np.nan, inplace=True)
    for col in df.columns:
        if col in {"Year", "Month"}:
            continue
        if df[col].dtype == object:
            df[col] = pd.to_numeric(
                df[col].astype(str)
                        .str.replace("%", "", regex=False)
                        .str.replace(",", "", regex=False)
                        .str.strip(),
                errors="coerce",
            )

    # BUG FIX 1 ── Drop entirely-NaN columns BEFORE ffill / dropna.
    all_nan_cols = [c for c in df.columns if df[c].isna().all()]
    if all_nan_cols:
        df.drop(columns=all_nan_cols, inplace=True)

    df.ffill(inplace=True)
    df.dropna(subset=["YoY_Inflation"], inplace=True)

    # BUG FIX 3 ── Scale decimal-format rate columns to percentage.
    for c in _DECIMAL_COLS:
        if c in df.columns and df[c].abs().max() < 5:
            df[c] = df[c] * 100

    # BUG FIX 4 ── Remove Book3's pre-computed lag / rolling columns.
    book3_computed = [
        c for c in df.columns
        if any(k in c for k in ("Lag", "Rolling Mean"))
    ]
    df.drop(columns=book3_computed, inplace=True)

    # ── Feature engineering ───────────────────────────────────────────────────
    df = _engineer_features(df)

    return df


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds lag features, rolling statistics, and derived economic signals.
    BUG FIX 2: dropna uses explicit subset so sparse columns don't kill rows.
    """
    eng_cols = []

    # Inflation lags
    for lag in [1, 2, 3, 6, 12]:
        col = f"YoY_Inflation_lag{lag}"
        df[col] = df["YoY_Inflation"].shift(lag)
        eng_cols.append(col)

    # Month-over-month change
    df["Inflation_MoM_Change"] = df["YoY_Inflation"].diff()
    eng_cols.append("Inflation_MoM_Change")

    # Rolling statistics (shifted by 1 to avoid data leakage)
    for w in [3, 6, 12]:
        mc = f"Inflation_Roll{w}M_Mean"
        sc = f"Inflation_Roll{w}M_Std"
        df[mc] = df["YoY_Inflation"].shift(1).rolling(w).mean()
        df[sc] = df["YoY_Inflation"].shift(1).rolling(w).std()
        eng_cols += [mc, sc]

    # Exchange rate momentum
    if "Exchange_Rate" in df.columns:
        df["ExRate_MoM_Pct"] = df["Exchange_Rate"].pct_change() * 100
        df["ExRate_3M_Chg"]  = df["Exchange_Rate"].pct_change(3) * 100
        eng_cols += ["ExRate_MoM_Pct", "ExRate_3M_Chg"]

    # Oil price momentum
    if "Brent_Crude" in df.columns:
        df["Oil_MoM_Pct"] = df["Brent_Crude"].pct_change() * 100
        df["Oil_3M_Chg"]  = df["Brent_Crude"].pct_change(3) * 100
        eng_cols += ["Oil_MoM_Pct", "Oil_3M_Chg"]

    # Fourier seasonality terms
    df["Month_Sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["Month_Cos"] = np.cos(2 * np.pi * df.index.month / 12)

    # Real interest rate proxy
    if "Policy_Rate" in df.columns:
        df["Real_Rate"] = df["Policy_Rate"] - df["YoY_Inflation"].shift(1)
        eng_cols.append("Real_Rate")

    # BUG FIX 2: only drop rows where the new engineered cols are NaN
    df.dropna(subset=eng_cols, inplace=True)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_models(df: pd.DataFrame) -> dict:
    """
    Trains XGBoost + SARIMAX, runs walk-forward CV, returns results dict.
    """
    TARGET  = "YoY_Inflation"
    EXCLUDE = {TARGET, "CCPI", "Year", "Month", "TARGET VARIABLES", "MODEL FLAGS"}

    # Only include features with zero remaining NaN
    features = [
        c for c in df.columns
        if c not in EXCLUDE
        and pd.api.types.is_numeric_dtype(df[c])
        and df[c].isna().sum() == 0
    ]

    X = df[features]
    y = df[TARGET]

    # ── XGBoost ──────────────────────────────────────────────────────────────
    xgb_model = xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.04,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X, y)

    # ── SARIMAX ───────────────────────────────────────────────────────────────
    sarimax_exog_cols = [
        c for c in ["Food_Index", "Exchange_Rate", "Brent_Crude", "Policy_Rate"]
        if c in features
    ]

    sarimax_fit = None
    if sarimax_exog_cols:
        try:
            sarimax_fit = SARIMAX(
                y,
                exog=X[sarimax_exog_cols],
                order=(2, 1, 1),
                seasonal_order=(1, 1, 1, 12),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=200)
        except Exception as e:
            print(f"SARIMAX training failed ({e}); ensemble will use XGBoost only.")
            sarimax_fit = None

    # ── Walk-forward evaluation ───────────────────────────────────────────────
    diagnostics = _evaluate_models(df, features, sarimax_exog_cols, TARGET)

    # ── Feature importance ────────────────────────────────────────────────────
    importance = (
        pd.Series(xgb_model.feature_importances_, index=features)
        .sort_values(ascending=False)
        .head(10)
    )

    # ── Data fingerprint (MD5 of the CSV) ────────────────────────────────────
    data_fingerprint = hashlib.md5(df.to_csv().encode()).hexdigest()[:8]

    return {
        "xgboost":            xgb_model,
        "sarimax":            sarimax_fit,
        "features":           features,
        "sarimax_exog_cols":  sarimax_exog_cols,
        "last_date":          df.index[-1],
        "last_row":           df.iloc[-1].copy(),
        "diagnostics":        diagnostics,
        "feature_importance": importance,
        "training_history":   df[TARGET].copy(),
        "data_fingerprint":   data_fingerprint,
        "n_training_rows":    len(df),
    }


def _evaluate_models(df, features, sarimax_exog_cols, target, n_splits=5) -> dict:
    """
    Walk-forward cross-validation with adaptive test-size for small datasets.
    BUG FIX 5: SARIMAX fold skipped if training window < 24 observations.
    """
    n_obs   = len(df)
    test_sz = min(6, max(1, n_obs // (n_splits + 1)))
    tscv    = TimeSeriesSplit(n_splits=n_splits, test_size=test_sz)

    xgb_maes, sar_maes, ens_maes = [], [], []

    for train_idx, test_idx in tscv.split(df):
        train_df = df.iloc[train_idx]
        test_df  = df.iloc[test_idx]
        X_tr, y_tr = train_df[features], train_df[target]
        X_te, y_te = test_df[features],  test_df[target]

        m = xgb.XGBRegressor(
            n_estimators=200, learning_rate=0.04,
            max_depth=4, random_state=42, n_jobs=-1,
        )
        m.fit(X_tr, y_tr)
        xgb_pred = m.predict(X_te)

        # BUG FIX 5: guard against tiny training windows for SARIMAX
        if sarimax_exog_cols and len(train_df) >= 24:
            try:
                sf = SARIMAX(
                    y_tr, exog=X_tr[sarimax_exog_cols],
                    order=(2, 1, 1), seasonal_order=(1, 1, 1, 12),
                    enforce_stationarity=False, enforce_invertibility=False,
                ).fit(disp=False, maxiter=150)
                sar_pred = sf.forecast(
                    steps=len(test_idx), exog=X_te[sarimax_exog_cols]
                ).values
            except Exception:
                sar_pred = xgb_pred
        else:
            sar_pred = xgb_pred

        ens_pred = (xgb_pred + sar_pred) / 2

        xgb_maes.append(mean_absolute_error(y_te, xgb_pred))
        sar_maes.append(mean_absolute_error(y_te, sar_pred))
        ens_maes.append(mean_absolute_error(y_te, ens_pred))

    return {
        "xgb_mae":  round(float(np.mean(xgb_maes)), 3),
        "sar_mae":  round(float(np.mean(sar_maes)), 3),
        "ens_mae":  round(float(np.mean(ens_maes)), 3),
        "n_splits": n_splits,
        "test_size": test_sz,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. FORECASTING
# ══════════════════════════════════════════════════════════════════════════════

def generate_forecast(models: dict, steps_ahead: int) -> dict:
    """
    Point forecasts + 95% confidence bands for `steps_ahead` months ahead.
    Gracefully falls back to XGBoost-only if SARIMAX inference fails.
    """
    base     = models["last_row"][models["features"]].copy()
    input_df = pd.DataFrame([base])

    # XGBoost
    xgb_pred    = float(models["xgboost"].predict(input_df)[0])
    xgb_ci_half = 0.8 * np.sqrt(steps_ahead)
    xgb_lo      = xgb_pred - xgb_ci_half
    xgb_hi      = xgb_pred + xgb_ci_half

    # SARIMAX
    if models["sarimax"] is not None and models["sarimax_exog_cols"]:
        future_exog = pd.DataFrame(
            [base[models["sarimax_exog_cols"]].values] * steps_ahead,
            columns=models["sarimax_exog_cols"],
        )
        try:
            fc       = models["sarimax"].get_forecast(steps=steps_ahead, exog=future_exog)
            sar_pred = float(fc.predicted_mean.iloc[-1])
            ci       = fc.conf_int(alpha=0.05)
            sar_lo   = float(ci.iloc[-1, 0])
            sar_hi   = float(ci.iloc[-1, 1])
        except Exception:
            sar_pred, sar_lo, sar_hi = xgb_pred, xgb_lo, xgb_hi
    else:
        sar_pred, sar_lo, sar_hi = xgb_pred, xgb_lo, xgb_hi

    # Ensemble
    ens_pred = (xgb_pred + sar_pred) / 2
    ens_lo   = (xgb_lo   + sar_lo)   / 2
    ens_hi   = (xgb_hi   + sar_hi)   / 2

    return {
        "xgb":   {"point": xgb_pred, "lo": xgb_lo,  "hi": xgb_hi},
        "sar":   {"point": sar_pred, "lo": sar_lo,   "hi": sar_hi},
        "ens":   {"point": ens_pred, "lo": ens_lo,   "hi": ens_hi},
        "steps": steps_ahead,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. FORECAST SANITY CHECK
# ══════════════════════════════════════════════════════════════════════════════

def sanity_check_forecast(result: dict, latest_inflation: float) -> dict:
    """
    Checks whether a forecast result looks economically plausible.

    Returns
    -------
    dict with keys:
        ok      (bool)  — True if forecast passes all checks
        issues  (list)  — list of human-readable problem descriptions
    """
    issues = []
    ens_point = result["ens"]["point"]

    # More than 50pp away from the latest reading is highly suspicious
    if abs(ens_point - latest_inflation) > 50:
        issues.append(
            f"Ensemble forecast ({ens_point:.1f}%) is more than 50 percentage "
            f"points away from the latest recorded value ({latest_inflation:.1f}%). "
            "This may indicate a data quality issue."
        )

    # Hard bounds for Sri Lanka inflation
    if ens_point < -10:
        issues.append(
            f"Ensemble forecast ({ens_point:.1f}%) is below -10% — "
            "an implausibly deep deflation. Check input data."
        )
    if ens_point > 150:
        issues.append(
            f"Ensemble forecast ({ens_point:.1f}%) exceeds 150% — "
            "check whether macro variables are on the correct scale."
        )

    # CI should not be inverted
    if result["ens"]["lo"] > result["ens"]["hi"]:
        issues.append("Confidence interval is inverted (lower bound > upper bound).")

    return {"ok": len(issues) == 0, "issues": issues}
