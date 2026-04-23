"""
=============================================================================
Sri Lanka CCPI Inflation Forecasting Model  —  v2.0
=============================================================================
Predicts Year-over-Year (YoY) inflation (%) for any future month using:
  - Historical CCPI index data (Base Year 2021=100)
  - Component sub-indices (Food, Housing, Transport, Education, RestHotel)
  - Macro regressors (LKR/USD, Brent, Policy Rate, M2, Petrol, LP Gas)
  - Lag / rolling features + seasonal dummies

Models
------
  1. Auto-ARIMA   — Univariate baseline on CCPI index level
  2. SARIMAX      — Structural model with confirmed macro regressors
  3. XGBoost      — Gradient-boosted trees (replaces SVR; better extrapolation)
  Ensemble        — Inverse-RMSE weighted combination of all three

Key fixes vs v1
---------------
  - XGBoost replaces SVR (no wild extrapolation outside training range)
  - Ensemble weights computed dynamically from holdout RMSE (not hardcoded)
  - XGBoost trained only on post-crisis data (2023+) for better recent-period fit
  - YoY prediction clamped to ±8 pp of recent 6-month trend (sanity guard)
  - load_data() returns a clean copy — no index mutation side-effects
  - predict_yoy_month() exposed as a clean public method on the pipeline

Public API
----------
  predict_yoy(target_month, input_features, filepath, refit) -> dict
  CCPIForecastingPipeline(filepath).run()  ->  comparison DataFrame
=============================================================================
"""

# ── Standard library ────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

# ── Third-party ──────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from pathlib import Path

# sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error

# XGBoost
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARN] xgboost not installed — install with: pip install xgboost")

# statsmodels
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

# pmdarima
try:
    from pmdarima import auto_arima
    PMDARIMA_AVAILABLE = True
except ImportError:
    PMDARIMA_AVAILABLE = False
    print("[WARN] pmdarima not installed — install with: pip install pmdarima")


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

BASKET_WEIGHTS = {
    "food":       0.2623,
    "housing":    0.2190,
    "transport":  0.0710,
    "education":  0.0520,
    "rest_hotel": 0.0380,
    "non_food":   0.7377,
}

SARIMAX_EXOG_COLS = [
    "log_petrol", "log_lpgas", "log_lkr_usd", "policy_rate", "d_crisis"
]

XGBOOST_FEATURE_COLS = [
    "ccpi_lag1", "ccpi_lag2", "ccpi_lag3", "ccpi_lag6", "ccpi_lag12",
    "yoy_lag1",  "yoy_lag2",  "yoy_lag3",
    "yoy_roll3_mean", "yoy_roll6_mean", "yoy_roll3_std",
    "log_petrol", "log_lpgas", "log_lkr_usd",
    "policy_rate", "m2_growth",
    "chicken", "coconut",
    "sin_month", "cos_month", "year_norm",
    "d_april", "d_dec", "d_crisis",
]

# Post-crisis start for XGBoost training (avoids learning crisis-era regime)
POST_CRISIS_START = "2023-01"


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_data(filepath: str = "Book3.xlsx") -> pd.DataFrame:
    """
    Load CCPI dataset, normalise column names, build a PeriodIndex,
    and cast all numeric columns to float64.
    """
    fp = Path(filepath)
    if not fp.exists():
        raise FileNotFoundError(f"Dataset not found: {fp.resolve()}")

    raw = pd.read_excel(fp, sheet_name="CCPI_Dataset", header=2)
    raw.columns = raw.iloc[0].tolist()
    raw = raw.iloc[1:].reset_index(drop=True)

    rename_map = {
        "Year":                       "year",
        "Month":                      "month",
        "CCPI Index\n(All Items)":    "ccpi",
        "YoY\nInflation %":           "yoy_given",
        "MoM\nChange %":              "mom",
        "12m Moving\nAvg Inf %":      "ma12_inf",
        "Food YoY\nInfl %":           "food_yoy_given",
        "CCPI Food\nIndex":           "ccpi_food",
        "CCPI Non-\nFood Index":      "ccpi_non_food",
        "CCPI Housing\nIndex":        "ccpi_housing",
        "CCPI Transport\nIndex":      "ccpi_transport",
        "CCPI Education\nIndex":      "ccpi_education",
        "CCPI RestHotel\nIndex":      "ccpi_rest_hotel",
        "CCPI\nLag 1m":              "lag1",
        "CCPI\nLag 2m":              "lag2",
        "CCPI\nLag 3m":              "lag3",
        "CCPI\nLag 6m":              "lag6",
        "CCPI\nLag 12m":             "lag12",
        "Rolling\nMean 3m":          "roll3",
        "Rolling\nMean 6m":          "roll6",
        "YoY\nLag 1m":              "yoy_lag1",
        "Policy Rate\n% (SDFR)":     "policy_rate",
        "M2 Growth\n% YoY":          "m2_growth",
        "Pvt Credit\nGrowth % YoY":  "pvt_credit",
        "LKR/USD\nRate":             "lkr_usd",
        "Brent Crude\nUSD/bbl":      "brent",
        "FAO Food\nPrice Index":     "fao_food",
        "Rice Import\nPrice USD/t":  "rice_import",
        "Wheat\nPrice USD/t":        "wheat",
        "Petrol CPC\nLKR/Lt":        "petrol",
        "Diesel CPC\nLKR/Lt":        "diesel",
        "LP Gas\nLKR/12.5kg":        "lpgas",
        "Electricity\nTariff idx":   "elec_tariff",
        "Rice Kekulu\nRed LKR/kg":   "rice_retail",
        "Chicken\nLKR/kg":           "chicken",
        "Coconut\nLKR/each":         "coconut",
        "Green Chili\nLKR/kg":       "green_chili",
        "Month\nNum":                "month_num",
        "April\nDummy":              "d_april",
        "Dec\nDummy":                "d_dec",
        "Crisis 2022\nDummy":        "d_crisis",
        "COVID\nDummy":              "d_covid",
    }
    raw = raw.rename(columns={k: v for k, v in rename_map.items() if k in raw.columns})

    month_map = {
        "Jan":1,"Feb":2,"Mar":3,"Apr":4,"May":5,"Jun":6,
        "Jul":7,"Aug":8,"Sep":9,"Oct":10,"Nov":11,"Dec":12
    }
    raw["year"]  = raw["year"].astype(str).str.strip()
    raw["month"] = raw["month"].astype(str).str.strip()
    raw = raw[raw["year"].str.match(r"^\d{4}$")].copy()
    raw["month_int"] = raw["month"].map(month_map)
    raw["date"] = pd.to_datetime(
        raw["year"] + "-" + raw["month_int"].astype(str).str.zfill(2) + "-01"
    )
    raw = raw.sort_values("date").reset_index(drop=True)
    raw.index = pd.PeriodIndex(raw["date"], freq="M")

    skip = {"year", "month", "date", "month_int"}
    for col in raw.columns:
        if col not in skip:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # ── Use YoY Lag 1m as the primary YoY series (already in % format) ────
    # The "YoY\nInflation %" is in decimal; "YoY\nLag 1m" is in percentage
    if "yoy_lag1" in raw.columns and raw["yoy_lag1"].notna().sum() > 0:
        # yoy_lag1 is already in percentage format (2.3 = 2.3%)
        if "yoy_given" in raw.columns:
            # Use yoy_lag1 as the main series where available, fill gaps with yoy_given
            raw["yoy"] = raw["yoy_lag1"].fillna(raw["yoy_given"] * 100)
        else:
            raw["yoy"] = raw["yoy_lag1"]
    elif "yoy_given" in raw.columns:
        # Fallback: use yoy_given and convert from decimal to percentage if needed
        raw["yoy"] = raw["yoy_given"]
        if raw["yoy"].abs().max() < 2.0:
            raw["yoy"] = raw["yoy"] * 100
    else:
        # Last fallback: compute from CCPI index
        if "ccpi" in raw.columns:
            raw["yoy"] = (raw["ccpi"] / raw["ccpi"].shift(12) - 1) * 100

    return raw.copy()



# ─────────────────────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all model features on top of the raw loaded DataFrame.

      a) Recompute YoY from first principles: (CPI_t/CPI_{t-12} - 1)*100
      b) Component YoY for each sub-index
      c) Basket-weighted YoY features
      d) CCPI index lags: 1, 2, 3, 6, 12 months
      e) YoY lags: 1, 2, 3, 6 months
      f) Rolling mean / std on YoY (3m, 6m windows)
      g) Seasonal features: month_num, year_norm, sin/cos
      h) Log-transform price levels (petrol, lpgas, lkr_usd, brent)
    """
    d = df.copy()

    # (a) YoY inflation from index
    d["yoy"] = (d["ccpi"] / d["ccpi"].shift(12) - 1) * 100

    # (b) Component YoY
    for comp in ["ccpi_food", "ccpi_non_food", "ccpi_housing",
                 "ccpi_transport", "ccpi_education", "ccpi_rest_hotel"]:
        if comp in d.columns:
            short = comp.replace("ccpi_", "")
            d[f"yoy_{short}"] = (d[comp] / d[comp].shift(12) - 1) * 100

    # (c) Weighted component YoY
    for col, wt in [
        ("yoy_food",       BASKET_WEIGHTS["food"]),
        ("yoy_housing",    BASKET_WEIGHTS["housing"]),
        ("yoy_transport",  BASKET_WEIGHTS["transport"]),
        ("yoy_education",  BASKET_WEIGHTS["education"]),
        ("yoy_rest_hotel", BASKET_WEIGHTS["rest_hotel"]),
    ]:
        if col in d.columns:
            d[f"w_{col}"] = d[col] * wt

    # (d) CCPI index lags
    for lag in [1, 2, 3, 6, 12]:
        d[f"ccpi_lag{lag}"] = d["ccpi"].shift(lag)

    # (e) YoY lags
    for lag in [1, 2, 3, 6]:
        d[f"yoy_lag{lag}"] = d["yoy"].shift(lag)

    # (f) Rolling stats (shift(1) prevents look-ahead)
    d["yoy_roll3_mean"] = d["yoy"].shift(1).rolling(3).mean()
    d["yoy_roll6_mean"] = d["yoy"].shift(1).rolling(6).mean()
    d["yoy_roll3_std"]  = d["yoy"].shift(1).rolling(3).std()
    d["yoy_roll6_std"]  = d["yoy"].shift(1).rolling(6).std()

    # (g) Seasonal / time features
    d["month_num"] = d.index.month
    d["year_norm"] = (d.index.year - 2021) / 5
    d["sin_month"] = np.sin(2 * np.pi * d["month_num"] / 12)
    d["cos_month"] = np.cos(2 * np.pi * d["month_num"] / 12)

    # (h) Log-transforms
    for col in ["petrol", "lpgas", "lkr_usd", "brent"]:
        if col in d.columns:
            d[f"log_{col}"] = np.log(d[col].clip(lower=1e-9))

    return d


# ─────────────────────────────────────────────────────────────────────────────
# 3. STATIONARITY
# ─────────────────────────────────────────────────────────────────────────────

def adf_test(series: pd.Series, name: str = "", alpha: float = 0.05) -> bool:
    clean = series.dropna()
    if len(clean) < 10:
        return False
    res = adfuller(clean, autolag="AIC")
    p   = res[1]
    print(f"  ADF [{name:25s}]: stat={res[0]:7.3f}  p={p:.4f}  "
          f"→ {'STATIONARY' if p < alpha else 'NON-STATIONARY'}")
    return p < alpha


# ─────────────────────────────────────────────────────────────────────────────
# 4. MODEL A — Auto-ARIMA
# ─────────────────────────────────────────────────────────────────────────────

class AutoARIMAModel:
    """Univariate ARIMA on CCPI index level; derives YoY from predicted index."""

    def __init__(self):
        self.fitted = None

    def fit(self, train: pd.DataFrame):
        if not PMDARIMA_AVAILABLE:
            return self
        series = train["ccpi"].dropna()
        print("\n[AutoARIMA] Searching ARMA(p≤5, q≤5) …")
        self.fitted = auto_arima(
            series, max_p=5, max_q=5, d=1,
            seasonal=False, information_criterion="aic",
            stepwise=True, suppress_warnings=True, error_action="ignore",
        )
        print(f"[AutoARIMA] Best order: {self.fitted.order}")
        return self

    def predict_index(self, n: int) -> np.ndarray:
        if self.fitted is None:
            return np.full(n, np.nan)
        fc, _ = self.fitted.predict(n_periods=n, return_conf_int=True)
        return np.array(fc)

    def predict_yoy(self, df_full: pd.DataFrame, n: int) -> np.ndarray:
        if self.fitted is None:
            return np.full(n, np.nan)
        index_fc  = self.predict_index(n)
        ccpi_hist = df_full["ccpi"].dropna().values
        lag12     = ccpi_hist[-12:] if n >= 12 else ccpi_hist[-(12 - n):]
        yoy = []
        for i, fc in enumerate(index_fc):
            l12 = lag12[i] if i < len(lag12) else np.nan
            yoy.append((fc / l12 - 1) * 100 if pd.notna(l12) and l12 != 0 else np.nan)
        return np.array(yoy)


# ─────────────────────────────────────────────────────────────────────────────
# 5. MODEL B — SARIMAX
# ─────────────────────────────────────────────────────────────────────────────

class SARIMAXModel:
    """ARIMAX(2,1,1) on CCPI index with macro exogenous regressors."""

    def __init__(self, order=(2, 1, 1)):
        self.order     = order
        self.fitted    = None
        self.exog_cols = None

    def _exog(self, df: pd.DataFrame) -> pd.DataFrame | None:
        cols = [c for c in SARIMAX_EXOG_COLS if c in df.columns]
        if not cols:
            return None
        self.exog_cols = cols
        return df[cols].ffill().bfill()

    def fit(self, train: pd.DataFrame):
        series = train["ccpi"].dropna()
        exog   = self._exog(train.loc[series.index])
        print(f"\n[SARIMAX] Fitting ARIMAX{self.order} with {self.exog_cols} …")
        try:
            mdl = SARIMAX(series, exog=exog, order=self.order,
                          seasonal_order=(0, 0, 0, 12),
                          enforce_stationarity=False, enforce_invertibility=False)
            self.fitted = mdl.fit(disp=False)
            print(f"[SARIMAX] AIC={self.fitted.aic:.2f}")
        except Exception as e:
            print(f"[SARIMAX] Fit failed: {e}")
            self.fitted = None
        return self

    def predict_yoy(self, df_full: pd.DataFrame, n: int) -> np.ndarray:
        if self.fitted is None:
            return np.full(n, np.nan)
        if self.exog_cols:
            last = df_full[self.exog_cols].dropna(how="all").iloc[-1]
            fexog = pd.DataFrame([last.values] * n, columns=self.exog_cols)
        else:
            fexog = None
        try:
            fc = self.fitted.forecast(steps=n, exog=fexog).values
        except Exception as e:
            print(f"[SARIMAX] Forecast failed: {e}")
            return np.full(n, np.nan)
        lag12 = df_full["ccpi"].dropna().values[-12:]
        yoy = []
        for i, fc_val in enumerate(fc):
            l12 = lag12[i] if i < len(lag12) else np.nan
            yoy.append((fc_val / l12 - 1) * 100 if pd.notna(l12) and l12 != 0 else np.nan)
        return np.array(yoy)


# ─────────────────────────────────────────────────────────────────────────────
# 6. MODEL C — XGBoost (replaces SVR)
# ─────────────────────────────────────────────────────────────────────────────

class XGBoostModel:
    """
    XGBoost regressor on engineered features.
    Trained only on post-crisis data (2023+) to avoid crisis-era regime leakage.
    Uses a StandardScaler pipeline for consistency.
    """

    def __init__(self):
        self.pipeline     = None
        self.feature_cols = None

    def _features(self, df: pd.DataFrame) -> list[str]:
        return [c for c in XGBOOST_FEATURE_COLS if c in df.columns]

    def fit(self, train: pd.DataFrame):
        if not XGBOOST_AVAILABLE:
            print("[XGBoost] Not available.")
            return self

        # ── Use only post-crisis data ──────────────────────────────────────
        post = train[train.index >= pd.Period(POST_CRISIS_START, freq="M")]
        if len(post) < 12:
            post = train   # fallback if not enough post-crisis data

        feat_cols = self._features(post)
        self.feature_cols = feat_cols

        sub = post[feat_cols + ["yoy"]].dropna()
        X, y = sub[feat_cols].values, sub["yoy"].values
        print(f"\n[XGBoost] Training on {len(X)} post-crisis samples, "
              f"{len(feat_cols)} features …")

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("xgb",    XGBRegressor(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbosity=0,
            )),
        ])
        pipe.fit(X, y)
        self.pipeline = pipe
        return self

    def predict_yoy(self, X_df: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            return np.full(len(X_df), np.nan)
        cols = [c for c in self.feature_cols if c in X_df.columns]
        X = X_df[cols].copy().fillna(X_df[cols].median())
        return self.pipeline.predict(X.values)


# ─────────────────────────────────────────────────────────────────────────────
# 7. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(actual: np.ndarray, predicted: np.ndarray,
                   name: str = "Model") -> dict:
    mask = ~(np.isnan(actual) | np.isnan(predicted))
    a, p = actual[mask], predicted[mask]
    if len(a) == 0:
        print(f"  [{name}] No valid pairs.")
        return {"rmse": np.nan, "mape": np.nan}
    rmse = root_mean_squared_error(a, p)
    mape = mean_absolute_percentage_error(a, p) * 100
    print(f"  [{name:20s}]  RMSE={rmse:.4f}  MAPE={mape:.2f}%")
    return {"rmse": rmse, "mape": mape}


def compute_ensemble_weights(metrics: dict) -> dict:
    """
    Compute inverse-RMSE weights from holdout evaluation results.
    Falls back to equal weights for NaN / zero RMSE entries.
    """
    inv = {}
    for name, m in metrics.items():
        rmse = m.get("rmse", np.nan)
        inv[name] = (1.0 / rmse) if (pd.notna(rmse) and rmse > 0) else 0.0

    total = sum(inv.values())
    if total == 0:
        n = len(metrics)
        return {k: 1 / n for k in metrics}

    weights = {k: v / total for k, v in inv.items()}
    print(f"\n[Ensemble] Inverse-RMSE weights: "
          + "  ".join(f"{k}={v:.3f}" for k, v in weights.items()))
    return weights


# ─────────────────────────────────────────────────────────────────────────────
# 8. FULL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class CCPIForecastingPipeline:
    """
    End-to-end pipeline: load → engineer → split → train → evaluate → predict.

    Usage
    -----
    >>> p = CCPIForecastingPipeline("CCPI_SriLanka_Dataset.xlsx")
    >>> p.run()
    >>> result = p.predict_yoy_month("2026-06")
    """

    def __init__(self, filepath: str = "Book3.xlsx",
                 holdout_months: int = 12):
        self.filepath      = filepath
        self.holdout_months = holdout_months
        self.df_raw        = None
        self.df            = None
        self.train         = None
        self.test          = None
        self.arima         = AutoARIMAModel()
        self.sarimax       = SARIMAXModel()
        self.xgb           = XGBoostModel()
        self.weights       = {"arima": 0.33, "sarimax": 0.33, "xgb": 0.34}
        self._trained      = False

    # ── Load & feature engineer ───────────────────────────────────────────
    def load_and_prepare(self):
        print("=" * 60)
        print("  Loading data …")
        self.df_raw = load_data(self.filepath)
        print(f"  Loaded {len(self.df_raw)} monthly observations "
              f"({self.df_raw.index[0]} – {self.df_raw.index[-1]})")
        self.df = engineer_features(self.df_raw)
        self.df = self.df.iloc[14:].copy()   # drop warm-up rows
        print(f"  Working dataset: {len(self.df)} rows")

    # ── Stationarity ─────────────────────────────────────────────────────
    def check_stationarity(self):
        print("\n── ADF Tests ────────────────────────────────────────────────")
        for col in ["ccpi", "yoy", "log_petrol", "log_lkr_usd", "policy_rate"]:
            if col in self.df.columns:
                adf_test(self.df[col], col)

    # ── Split ─────────────────────────────────────────────────────────────
    def split(self):
        n = self.holdout_months
        self.train = self.df.iloc[:-n]
        self.test  = self.df.iloc[-n:]
        print(f"\n── Train: {self.train.index[0]} – {self.train.index[-1]} "
              f"({len(self.train)} obs)")
        print(f"   Test : {self.test.index[0]}  – {self.test.index[-1]}  "
              f"({len(self.test)} obs)")

    # ── Train ─────────────────────────────────────────────────────────────
    def train_models(self):
        print("\n── Training Models ──────────────────────────────────────────")
        self.arima.fit(self.train)
        self.sarimax.fit(self.train)
        self.xgb.fit(self.train)
        self._trained = True

    # ── Evaluate ─────────────────────────────────────────────────────────
    def evaluate(self) -> pd.DataFrame:
        print("\n── Holdout Evaluation ───────────────────────────────────────")
        n      = len(self.test)
        actual = self.test["yoy"].values

        a_arr = self.arima.predict_yoy(self.df, n)
        s_arr = self.sarimax.predict_yoy(self.df, n)
        x_arr = self.xgb.predict_yoy(self.test)

        metrics = {
            "arima":   evaluate_model(actual, a_arr,  "Auto-ARIMA"),
            "sarimax": evaluate_model(actual, s_arr,  "SARIMAX"),
            "xgb":     evaluate_model(actual, x_arr,  "XGBoost"),
        }

        # Dynamic ensemble weights from holdout RMSE
        self.weights = compute_ensemble_weights(metrics)
        w = self.weights

        ens_arr = (
            w["arima"]   * np.where(np.isnan(a_arr), 0, a_arr)
          + w["sarimax"] * np.where(np.isnan(s_arr), 0, s_arr)
          + w["xgb"]     * np.where(np.isnan(x_arr), 0, x_arr)
        )
        evaluate_model(actual, ens_arr, "Ensemble")

        comparison = pd.DataFrame({
            "Period":   [str(p) for p in self.test.index],
            "Actual":   np.round(actual,  3),
            "ARIMA":    np.round(a_arr,   3),
            "SARIMAX":  np.round(s_arr,   3),
            "XGBoost":  np.round(x_arr,   3),
            "Ensemble": np.round(ens_arr, 3),
        })
        print("\n  Holdout predictions (YoY %):")
        print(comparison.to_string(index=False))
        return comparison

    # ── Run ───────────────────────────────────────────────────────────────
    def run(self) -> pd.DataFrame:
        self.load_and_prepare()
        self.check_stationarity()
        self.split()
        self.train_models()
        return self.evaluate()

    # ── Predict a future month ────────────────────────────────────────────
    def predict_yoy_month(
        self,
        target_month: str,
        input_features: dict | None = None,
    ) -> dict:
        """
        Predict YoY inflation (%) for a specific future month.

        Parameters
        ----------
        target_month   : "YYYY-MM"
        input_features : optional dict of feature overrides, e.g.
                         {"petrol": 310, "lkr_usd": 313, "policy_rate": 0.08}

        Returns
        -------
        dict:
          target_month, arima_yoy, sarimax_yoy, xgb_yoy,
          ensemble_yoy, input_used, recent_trend_yoy
        """
        if not self._trained:
            raise RuntimeError("Call .run() first.")

        target   = pd.Period(target_month, freq="M")
        last     = self.df.index[-1]
        n_steps  = (target.year - last.year) * 12 + (target.month - last.month)

        # ── If within training range, return actuals ───────────────────
        if target <= last and target in self.df.index:
            actual = self.df.loc[target, "yoy"]
            return {
                "target_month":    target_month,
                "note":            "within training data",
                "actual_yoy":      round(float(actual), 4),
                "arima_yoy":       None,
                "sarimax_yoy":     None,
                "xgb_yoy":         None,
                "ensemble_yoy":    round(float(actual), 4),
                "input_used":      {},
                "recent_trend_yoy": round(float(actual), 4),
            }

        if n_steps <= 0:
            n_steps = 1

        print(f"\n[Predict] {target_month}  ({n_steps} step(s) ahead of {last})")

        # ── Recent trend (6m trailing mean) for sanity clamping ───────
        recent_yoy = float(self.df["yoy"].dropna().iloc[-6:].mean())

        # ── ARIMA & SARIMAX multi-step ─────────────────────────────────
        a_arr = self.arima.predict_yoy(self.df, n_steps)
        s_arr = self.sarimax.predict_yoy(self.df, n_steps)
        a_val = float(a_arr[-1]) if len(a_arr) >= n_steps and pd.notna(a_arr[-1]) else None
        s_val = float(s_arr[-1]) if len(s_arr) >= n_steps and pd.notna(s_arr[-1]) else None

        # ── XGBoost: build feature row for target month ────────────────
        feat_row = self.df.iloc[-1].copy()

        if input_features:
            for k, v in input_features.items():
                feat_row[k] = v
            for raw_col, log_col in [("petrol","log_petrol"),
                                      ("lpgas","log_lpgas"),
                                      ("lkr_usd","log_lkr_usd"),
                                      ("brent","log_brent")]:
                if raw_col in input_features:
                    val = feat_row.get(raw_col, None)
                    if pd.notna(val):
                        feat_row[log_col] = np.log(max(float(val), 1e-9))

        feat_row["month_num"] = target.month
        feat_row["year_norm"] = (target.year - 2021) / 5
        feat_row["sin_month"] = np.sin(2 * np.pi * target.month / 12)
        feat_row["cos_month"] = np.cos(2 * np.pi * target.month / 12)
        feat_row["d_april"]   = int(target.month == 4)
        feat_row["d_dec"]     = int(target.month == 12)
        feat_row["d_crisis"]  = 0

        x_val_raw = float(self.xgb.predict_yoy(pd.DataFrame([feat_row]))[0])

        # ── Sanity clamp: XGBoost within ±8 pp of recent trend ────────
        clamp = 8.0
        
        # Handle NaN from XGBoost by falling back to recent trend
        if pd.isna(x_val_raw):
            print(f"[XGBoost] Model returned NaN, using recent trend instead")
            x_val = recent_yoy
        else:
            x_val = float(np.clip(x_val_raw, recent_yoy - clamp, recent_yoy + clamp))
            if abs(x_val_raw - x_val) > 0.01:
                print(f"[XGBoost] Clamped {x_val_raw:.2f}% → {x_val:.2f}% "
                      f"(trend={recent_yoy:.2f}%, ±{clamp}pp)")

        # ── Weighted ensemble ─────────────────────────────────────────
        w = self.weights
        parts, wsum = [], 0.0
        if a_val is not None:
            parts.append(w["arima"] * a_val);   wsum += w["arima"]
        if s_val is not None:
            parts.append(w["sarimax"] * s_val); wsum += w["sarimax"]
        if not pd.isna(x_val):  # Only include XGBoost if it's valid
            parts.append(w["xgb"] * x_val);     wsum += w["xgb"]
        else:
            # Reweight remaining models if XGBoost is NaN
            if a_val is not None and s_val is not None:
                wsum = w["arima"] + w["sarimax"]
        
        ens_val = sum(parts) / wsum if wsum > 0 else recent_yoy

        result = {
            "target_month":     target_month,
            "arima_yoy":        round(a_val, 4)   if a_val is not None else None,
            "sarimax_yoy":      round(s_val, 4)   if s_val is not None else None,
            "xgb_yoy":          round(x_val, 4)   if not pd.isna(x_val) else None,
            "xgb_raw_yoy":      round(x_val_raw, 4) if not pd.isna(x_val_raw) else None,
            "ensemble_yoy":     round(ens_val, 4) if not pd.isna(ens_val) else round(recent_yoy, 4),
            "input_used":       input_features or {},
            "recent_trend_yoy": round(recent_yoy, 4),
            "ensemble_weights": w,
        }

        print("\n" + "=" * 50)
        print(f"  Predicted YoY Inflation — {target_month}")
        print("=" * 50)
        if a_val: print(f"  Auto-ARIMA  : {a_val:>8.3f} %")
        if s_val: print(f"  SARIMAX     : {s_val:>8.3f} %")
        if not pd.isna(x_val):
            print(f"  XGBoost     : {x_val:>8.3f} %  (raw: {x_val_raw:.3f}%)")
        else:
            print(f"  XGBoost     : NaN (fallback to trend)")
        ens_display = ens_val if not pd.isna(ens_val) else recent_yoy
        print(f"  ── Ensemble : {ens_display:>8.3f} %  ← recommended")
        print(f"  Recent 6m trend: {recent_yoy:.3f}%")
        print("=" * 50)

        return result

    def get_historical_yoy(self) -> pd.DataFrame:
        """Return clean historical YoY series for charting."""
        df = self.df[["ccpi", "yoy"]].copy()
        df.index = df.index.to_timestamp()
        df = df.reset_index().rename(columns={"index": "date"})
        df["date"] = df["date"].dt.strftime("%Y-%m")
        return df.dropna(subset=["yoy"])


# ─────────────────────────────────────────────────────────────────────────────
# 9. PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

_PIPELINE: CCPIForecastingPipeline | None = None


def _get_pipeline(filepath: str = "CCPI_SriLanka_Dataset.xlsx",
                  refit: bool = False) -> CCPIForecastingPipeline:
    global _PIPELINE
    if _PIPELINE is None or not _PIPELINE._trained or refit:
        _PIPELINE = CCPIForecastingPipeline(filepath)
        _PIPELINE.run()
    return _PIPELINE


def predict_yoy(
    target_month: str,
    input_features: dict | None = None,
    filepath: str = "CCPI_SriLanka_Dataset.xlsx",
    refit: bool = False,
) -> dict:
    """
    Predict YoY CCPI inflation for a future month.

    Parameters
    ----------
    target_month   : "YYYY-MM"
    input_features : optional macro overrides
                     Keys: petrol, lpgas, lkr_usd, policy_rate, brent,
                           m2_growth, chicken, coconut
    filepath       : path to CCPI Excel dataset
    refit          : force re-training from scratch

    Returns
    -------
    dict — keys: target_month, arima_yoy, sarimax_yoy, xgb_yoy,
                 ensemble_yoy, input_used, recent_trend_yoy
    """
    return _get_pipeline(filepath, refit).predict_yoy_month(
        target_month, input_features
    )


def get_history(filepath: str = "CCPI_SriLanka_Dataset.xlsx") -> pd.DataFrame:
    """Return historical YoY series for charting (triggers model fit if needed)."""
    return _get_pipeline(filepath).get_historical_yoy()


# ─────────────────────────────────────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = CCPIForecastingPipeline("CCPI_SriLanka_Dataset.xlsx")
    p.run()

    # Default prediction
    r1 = p.predict_yoy_month("2026-06")

    # With projected macro inputs
    r2 = p.predict_yoy_month("2026-06", {
        "petrol": 310, "lpgas": 4100, "lkr_usd": 313,
        "policy_rate": 0.08, "brent": 72, "m2_growth": 0.009,
        "chicken": 1280, "coconut": 180,
    })

    # Standalone function
    r3 = predict_yoy("2026-09")
    print(f"\nSep 2026 ensemble: {r3['ensemble_yoy']:.3f}%")