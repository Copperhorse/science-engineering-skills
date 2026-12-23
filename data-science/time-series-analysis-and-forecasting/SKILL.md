---
name: time-series-analysis-and-forecasting
description: Analyze temporal data and build leakage-free forecasting pipelines using statsmodels 0.14+, scikit-learn 1.5+, SciPy, and pandas. Activate for demand, revenue, traffic, capacity, or sensor forecasting; stationarity testing (joint ADF + KPSS); STL/MSTL decomposition; ACF/PACF and Ljung-Box residual diagnostics; ETS/Holt-Winters, SARIMA/SARIMAX, or lag-feature GBDT models; rolling-origin cross-validation; scale-free metrics (MASE, WAPE, Pinball, PICP); and calibrated prediction intervals. Hands off initial schema profiling to data-profiling-and-eda, pipeline data contracts to data-quality-and-validation, broad leakage audits to model-validation-and-data-leakage-audit, and final methodology sign-off to scientific-methodology-reviewer.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-science
---

# Time-Series Analysis and Forecasting

## Purpose & Scope

Deliver statistically sound temporal analysis and operational forecasts that beat naive benchmarks under realistic future-information constraints and quantify uncertainty honestly. Covers temporal integrity audits, stationarity diagnostics, seasonal decomposition, baseline construction, classical state-space/ARIMA modeling, lag-feature tabular ML forecasting, rolling-origin validation, residual diagnostics, and prediction interval calibration.

**Scope boundaries and handoffs:**
- **Initial profiling (`data-profiling-and-eda`):** Run first when dataset schema, entity keys, missingness patterns, or outlier structure are unknown.
- **Pipeline contracts (`data-quality-and-validation`):** Hand off to enforce timestamp monotonicity, uniqueness, timezone normalization, and missing-interval rules in production ingestion.
- **Problem framing (`ml-problem-framing-and-baselines`):** Coordinate when business cost asymmetry, forecast granularity, or non-ML decision rules are still undefined.
- **Leakage & error audits (`model-validation-and-data-leakage-audit`, `model-error-analysis-and-interpretability`):** Hand off for cross-pipeline leakage audits or deep regime/subgroup residual attribution.
- **Non-temporal inference (`statistical-analysis`):** Use for i.i.d. hypothesis tests, CIs, or cross-sectional regression without serial dependence.
- **Production deployment (`model-serving-and-monitoring`):** Hand off for batch/API serving, containerization, and post-deployment drift/retraining alerts.
- **Methodology gate (`scientific-methodology-reviewer`):** Activate before finalizing high-stakes forecast comparisons or promotion decisions.

## When to Activate

- Forecasting univariate or multi-series targets over horizons $h = 1 \dots H$ (demand, sales, traffic, load, capacity, KPIs).
- Diagnosing trend, single/multiple seasonalities, autocorrelation, structural breaks, or non-stationarity.
- Building or benchmarking Seasonal Naive, Holt-Winters / ETS, SARIMA / SARIMAX, or tabular GBDT lag-feature models.
- Designing expanding- or sliding-window rolling-origin cross-validation and preventing temporal or exogenous leakage.
- Computing forecast accuracy (MASE, WAPE, MAE, RMSE) and calibrated prediction intervals (Pinball loss, PICP, conformal/bootstrap intervals).

## Prerequisites & Initial Inspection

Before fitting any model, inspect the temporal structure, domain constraints, and runtime environment:

1. **Frequency & spacing:** Check whether timestamps are regular (`pd.infer_freq`) or irregular, verify monotonic order per series, and detect duplicate timestamps or silent missing intervals (reindex to a complete date/time range before differencing or lagging).
2. **Timezones & DST shifts:** Store canonical timestamps in UTC; extract local calendar features (hour-of-day, day-of-week, holidays) in the business timezone and handle 23-hour/25-hour DST days explicitly.
3. **Calendar, holidays & structural breaks:** Identify moving holidays (Easter, Lunar New Year, Ramadan), paydays, policy changes, COVID/outage regimes, and level shifts that invalidate old history.
4. **Censored demand & zeros:** Distinguish true zero demand from stockouts/downtime (sales = 0 while inventory = 0 is right-censored demand, not zero demand); measure zero-fraction and intermittency (ADI, CV²).
5. **Exogenous availability:** Classify every candidate regressor as known future (calendar, planned promos/prices), forecasted future (weather, macro), or unknown at origin (foot traffic, web clicks).
6. **Runtime & data scale:** Check installed versions (`python -c "import numpy, pandas, scipy, statsmodels, sklearn; print(numpy.__version__, pandas.__version__, scipy.__version__, statsmodels.__version__, sklearn.__version__)"`), series count $N$, history length $T$, horizon $H$, and CPU/RAM budget.

## Decision-Making Framework

Select the simplest model class justified by series count, seasonality, exogenous inputs, and zero structure. For full formulas, ADF+KPSS interpretation, and multi-step tradeoffs, see [references/stationarity-models-and-metrics.md](references/stationarity-models-and-metrics.md). For CV and feature leakage rules, see [references/rolling-origin-validation-and-features.md](references/rolling-origin-validation-and-features.md).

| Regime / Problem Profile | Default Starting Model | Upgrade Path | Unsuitable When / Watch-Outs |
|---|---|---|---|
| Any forecasting task (mandatory step 0) | **Seasonal Naive** ($\hat{y}_{t+h} = y_{t+h-s}$), Naive, Drift | Benchmark every model against Seasonal Naive via **MASE** | Skipping baselines hides models that lose to trivial heuristics |
| Short/moderate univariate series ($T < 300$), single seasonality $s \le 24$, no exog | **Damped Holt-Winters** (`ExponentialSmoothing`) or **`ETSModel`** | Compare additive vs. multiplicative seasonality; log/Box-Cox if variance grows with level | Multiplicative ETS fails on zeros/negatives; no native exogenous support |
| Single seasonality ($s \le 24$), known future exog (promos, holidays), autocorrelation | **`SARIMAX`** (`statsmodels.tsa.statespace.sarimax`) | Add Fourier terms as `exog` for long periods ($s=365$); check AICc + rolling CV | Very slow MLE for large $s \ge 52$ or $N > 500$ series; fragile to structural breaks |
| Multiple seasonalities (e.g., hourly: 24 + 168; daily: 7 + 365) | **`MSTL`** decomposition + ETS/ARIMA on seasonally adjusted series, or **GBDT + Fourier terms** | Global `HistGradientBoostingRegressor` with Fourier + calendar + lags | Standard `SARIMAX` cannot represent two seasonal periods natively |
| Panel of many related series ($N \ge 50$), rich exog, nonlinear interactions | **Global GBDT** (`HistGradientBoostingRegressor` / LightGBM) with strict lags + series IDs | Direct per-horizon or horizon-indexed model; quantile loss for intervals | Fails to extrapolate strong monotonic trends unless target is differenced or detrended |
| Intermittent / sparse count demand (many zeros, low volume) | **Croston-SBA** / TSB or **Global Poisson/Tweedie GBDT** (`loss="poisson"`) | Evaluate with **WAPE**, **MASE**, and **Pinball loss** (never raw MAPE) | Gaussian RMSE models and log-transforms without shift/offset break on zeros |

## Step-by-Step Workflow

1. **Audit temporal integrity:** Sort by `(series_id, timestamp)`, deduplicate, reindex onto a complete frequency grid, mark explicit missing gaps and stockout/censored flags, and lock forecast origin granularity and horizon $H$.
2. **Stabilize variance & decompose:** Inspect level-variance spread; apply `log1p` or Box-Cox (`scipy.stats.boxcox` on strictly positive data) if heteroscedastic. Run `STL` (single seasonality) or `MSTL` (multiple seasonalities) with `robust=True` to quantify trend/seasonal strength and isolate anomalies.
3. **Test stationarity & serial structure:** Run **both** ADF and KPSS on training data only (never full series). Interpret the 2×2 outcome to select regular differencing $d$ and seasonal differencing $D$, then inspect ACF/PACF on the differenced series for AR($p$)/MA($q$) orders.
4. **Build mandatory baselines:** Implement Naive, Seasonal Naive (period $s$), Drift, and Moving Average on the exact same rolling-origin splits to establish the MASE denominator and floor performance.
5. **Design leakage-free rolling-origin CV:** Choose expanding window (stable process) or sliding window (structural breaks/drift) across $\ge 4$–$8$ cutoffs covering full seasonal cycles, evaluating all steps $h = 1 \dots H$.
6. **Train candidate models:** Fit statistical models (`ExponentialSmoothing`, `ETSModel`, `SARIMAX`) and/or lag-feature ML models (direct vs. recursive strategy), fitting all transforms, scalers, and Box-Cox $\lambda$ strictly inside each training fold.
7. **Diagnose residuals & calibrate uncertainty:** Run Ljung-Box (`acorr_ljungbox`) on in-sample/OOS residuals to confirm no leftover autocorrelation. Generate 80% and 95% prediction intervals (parametric state-space, horizon-specific conformal residual quantiles, or block bootstrap) and verify empirical coverage (PICP).
8. **Back-transform & report:** Apply bias-adjusted back-transformation for log/Box-Cox mean forecasts (needed whenever summing forecasts across SKUs/days), compare models across cutoffs and horizons, and document regime risks.

## Technical Implementation

### 1. Joint Stationarity Check (ADF + KPSS) & STL Decomposition

```python
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

def check_stationarity(y: pd.Series, regression: str = "c", alpha: float = 0.05) -> dict:
    """Run ADF (H0: unit root) and KPSS (H0: stationary) jointly."""
    y_clean = y.dropna().astype(float)
    adf_stat, adf_p, adf_lags, *_ = adfuller(y_clean, regression=regression, autolag="AIC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        kpss_stat, kpss_p, kpss_lags, _ = kpss(y_clean, regression=regression, nlags="auto")

    adf_stationary = adf_p < alpha
    kpss_stationary = kpss_p >= alpha
    if adf_stationary and kpss_stationary:
        verdict = "stationary"
    elif not adf_stationary and not kpss_stationary:
        verdict = "non_stationary_unit_root"
    elif adf_stationary and not kpss_stationary:
        verdict = "difference_or_trend_stationary_check_trend"
    else:
        verdict = "inconclusive_low_power_or_structural_break"
    return {
        "adf_stat": float(adf_stat), "adf_p": float(adf_p), "adf_lags": int(adf_lags),
        "kpss_stat": float(kpss_stat), "kpss_p": float(kpss_p), "kpss_lags": int(kpss_lags),
        "verdict": verdict,
    }

# Robust STL decomposition on training partition only
# stl_res = STL(y_train, period=7, robust=True).fit()
```

### 2. Baselines, Holt-Winters, SARIMAX & Bias-Adjusted Back-Transform

```python
from scipy.special import inv_boxcox
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

def seasonal_naive_forecast(y_train: np.ndarray, horizon: int, season_len: int) -> np.ndarray:
    last_season = y_train[-season_len:]
    return np.resize(last_season, horizon).astype(float)

def fit_predict_ets(y_train: pd.Series, horizon: int, season_len: int = 7) -> np.ndarray:
    model = ExponentialSmoothing(
        y_train, trend="add", damped_trend=True,
        seasonal="add", seasonal_periods=season_len,
        initialization_method="estimated",
    ).fit(optimized=True)
    return model.forecast(horizon).to_numpy()

def fit_predict_sarimax(
    y_train: pd.Series, horizon: int,
    exog_train: pd.DataFrame | None = None,
    exog_future: pd.DataFrame | None = None,
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 1, 7),
) -> tuple[np.ndarray, pd.DataFrame]:
    res = SARIMAX(
        y_train, exog=exog_train, order=order, seasonal_order=seasonal_order,
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    fc = res.get_forecast(steps=horizon, exog=exog_future)
    return fc.predicted_mean.to_numpy(), fc.conf_int(alpha=0.20)

def inv_boxcox_bias_adjusted(w: np.ndarray, lam: float, forecast_var: np.ndarray) -> np.ndarray:
    """Mean-unbiased Box-Cox inverse (Hyndman & Athanasopoulos FPP3 Sec. 5.6)."""
    if abs(lam) < 1e-8:
        return np.exp(w) * (1.0 + 0.5 * forecast_var)
    base = np.maximum(lam * w + 1.0, 1e-9)
    return inv_boxcox(w, lam) * (1.0 + forecast_var * (1.0 - lam) / (2.0 * base**2))
```

### 3. Leakage-Free Lag/Rolling/Fourier Features, Metrics & Residual Diagnostics

```python
from statsmodels.stats.diagnostic import acorr_ljungbox

def make_direct_features(df: pd.DataFrame, target_col: str, horizon: int, period: float = 365.25) -> pd.DataFrame:
    """Build strictly origin-available features for direct h-step forecasting."""
    out = pd.DataFrame(index=df.index)
    t = np.arange(len(df), dtype=float)
    for k in (1, 2, 3):
        out[f"sin_{k}"] = np.sin(2.0 * np.pi * k * t / period)
        out[f"cos_{k}"] = np.cos(2.0 * np.pi * k * t / period)
    out["dow"] = df.index.dayofweek
    # Shift by >= horizon so every feature is known at origin t0 = t - horizon
    shifted = df[target_col].shift(horizon)
    for lag in (0, 1, 7, 14):
        out[f"lag_{horizon + lag}"] = df[target_col].shift(horizon + lag)
    out[f"roll7_mean_h{horizon}"] = shifted.rolling(7, min_periods=3).mean()
    out[f"roll28_std_h{horizon}"] = shifted.rolling(28, min_periods=7).std()
    return out

def forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, season_len: int = 7) -> dict:
    err = y_true - y_pred
    scale = np.mean(np.abs(y_train[season_len:] - y_train[:-season_len]))
    mae = float(np.mean(np.abs(err)))
    return {
        "MAE": mae,
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE": float(np.sum(np.abs(err)) / max(np.sum(np.abs(y_true)), 1e-12)),
        "MASE": float(mae / max(scale, 1e-12)),
    }

def check_residuals_white_noise(resid: np.ndarray, lags: list[int], model_df: int = 0) -> pd.DataFrame:
    return acorr_ljungbox(resid, lags=lags, model_df=model_df, return_df=True)
```

For a complete runnable end-to-end backtest combining Seasonal Naive, Holt-Winters, SARIMAX, and `HistGradientBoostingRegressor` with conformal intervals, see [examples/forecasting-backtest-pipeline.md](examples/forecasting-backtest-pipeline.md).

## Validation & Quality Assurance

A forecasting pipeline is only verified when every temporal and statistical check passes:

- **Rolling-origin CV across multiple cutoffs:** Never use random `KFold` or a single train/test split; evaluate across $\ge 4$ cutoffs spanning distinct seasonal phases and report both aggregate and per-horizon ($h=1 \dots H$) errors.
- **Baseline dominance gate:** Require `MASE < 1.0` (beats Seasonal Naive on the training-scaled metric) and check whether gains hold consistently across cutoffs rather than one lucky window.
- **Residual white-noise check:** Verify Ljung-Box `lb_pvalue >= 0.05` at lags $s, 2s$ (adjusted with `model_df = p + q + P + Q`); remaining autocorrelation means extractable signal was missed and parametric intervals will be too narrow.
- **Interval calibration (PICP) & Pinball loss:** Check empirical coverage of nominal 80% and 95% intervals across OOS cutoffs (e.g., 80% interval should cover ~76–84% on sufficient cutoffs) alongside interval sharpness.
- **Temporal leakage assertions:** Verify programmatically that max feature timestamp $\le t_0$ for every target at $t_0 + h$, and that Box-Cox $\lambda$, scalers, and encoders are fit strictly inside each fold.

## Failure Modes & Troubleshooting

| Symptom | Root Cause | Diagnostic & Fix |
|---|---|---|
| Backtest beats baseline by 40%, collapses in production | Random K-fold, unshifted `.rolling()`, or realized future `exog` used in test | Audit feature max timestamp vs. origin $t_0$; replace realized weather/macro with historical forecast vintages |
| `MAPE = inf` or dominated by tiny-volume SKUs | Zeros or near-zero actuals in denominator | Switch to **WAPE** (volume-weighted) and **MASE** (scale-free); never rank sparse series with MAPE |
| Sum of daily/SKU forecasts systematically under-predicts totals | Naive `np.exp(pred)` or `inv_boxcox(pred)` returns median, not mean | Apply bias-adjusted Box-Cox/log inverse using horizon forecast variance $\sigma_h^2$ |
| `SARIMAX` hangs, hits `ConvergenceWarning`, or explodes | Large seasonal period ($s=52, 365$) or over-differencing ($d+D \ge 3$) | Cap $d \le 1, D \le 1$; replace large $s$ with Fourier terms in `exog` or switch to MSTL / GBDT |
| Hourly model spikes/drops twice a year | Local-time DST 23h/25h transitions created duplicate or NaN timestamps | Store series in UTC; align DST calendar features explicitly |
| Demand forecasts systematically too low after popular promos | Historical stockouts recorded as `sales = 0` (right-censored demand) | Flag zero-inventory periods, exclude from loss or impute unconstrained demand, and disclose censoring bias |
| Expanding-window CV beats production after a regime shift | Old pre-break history dominates parameter estimates | Inspect structural breaks; switch to sliding-window CV or exponential decay sample weights |

## Performance & Resource Optimization

- **Local vs. global scaling:** Fitting `SARIMAX` per SKU via MLE scales poorly beyond a few hundred series ($N > 500$ takes minutes to hours on CPU). For $N \ge 100$–$100{,}000$ series, use one **global GBDT** (`HistGradientBoostingRegressor` / LightGBM) with panel lags + series/hierarchy features, or lightweight vectorized ETS/Theta baselines.
- **High-frequency / long-period seasonality:** Never pass `seasonal_order=(..., 365)` to `SARIMAX` (state-space matrix grows as $O(s^2)$–$O(s^3)$). Represent annual/weekly cycles with $K=3$–$10$ Fourier sin/cos pairs in `exog` ($O(1)$ state dimension).
- **Memory & feature generation:** Build panel lags with Polars lazy expressions or `float32` NumPy arrays on Parquet partitions rather than Python loops over pandas DataFrames.
- **Multi-step strategy budget:** Direct forecasting trains $H$ models (expensive if $H=90$); reduce cost using a single **horizon-indexed global model** (stack $(t_0, h)$ pairs with `h` as a feature) or recursive forecasting when 1-step errors are small and unbiased.

## Security, Privacy & Responsible Engineering

- **Entity & location privacy:** Fine-grained user, patient, or household time series can re-identify individuals through behavioral signatures; aggregate to k-anonymous cohorts before sharing outputs or plots, and strip PII from series IDs and logs.
- **Safe model serialization:** Avoid loading untrusted `pickle`/`joblib` forecast artifacts from external sources; prefer versioned parameter JSON/Parquet tables for statistical models or signed/verified artifact stores in controlled pipelines.
- **Asymmetric decision risk & harm:** Under-forecasting medical capacity, grid load, or safety stock carries far higher real-world cost than over-forecasting (and vice versa for perishables). Match the loss function (asymmetric Pinball quantile $\tau \neq 0.5$) to operational cost rather than defaulting blindly to RMSE.
- **Honest uncertainty & censoring disclosure:** Never present point forecasts without prediction intervals or hide stockout censoring, structural breaks, or out-of-range extrapolation risks.

## Output Expectations

Every forecasting deliverable must include:

1. **Temporal audit summary:** Series count, frequency, date range, missing-gap handling, DST/timezone rules, censoring/stockout flags, and detected structural breaks.
2. **Diagnostic summary:** Joint ADF+KPSS verdicts, chosen $(d, D)$ and variance transform, seasonal strength (STL/MSTL), and Ljung-Box residual $p$-values for selected models.
3. **Rolling-origin backtest table:** Cutoffs used (expanding vs. sliding), horizon $H$, and metrics (**MASE**, **WAPE**, **MAE**, **RMSE**, **Pinball**, **PICP@80%**, **PICP@95%**) comparing every candidate against Seasonal Naive, plus horizon-decay breakdown ($h=1$, mid, $H$).
4. **Forecast artifact:** Timestamped point forecasts (specifying mean vs. median), lower/upper 80% and 95% intervals, and exact exogenous assumptions used for the future horizon.
5. **Limitations & regime risks:** Explicit statement of exogenous uncertainty, unmodeled shocks, sample-size limits, and retraining triggers.

## References

**Bundled references (open on demand):**
- Open [references/stationarity-models-and-metrics.md](references/stationarity-models-and-metrics.md) when interpreting ADF+KPSS conflicts, reading ACF/PACF, selecting among ETS/SARIMAX/MSTL/GBDT/intermittent models, choosing direct vs. recursive multi-step strategies, or checking exact MASE/WAPE/Pinball/PICP/Box-Cox formulas.
- Open [references/rolling-origin-validation-and-features.md](references/rolling-origin-validation-and-features.md) when designing expanding vs. sliding CV cutoffs, auditing lag/rolling/Fourier feature pipelines for leakage, or handling forecasted vs. unknown exogenous variables and stockout censoring.
- Open [examples/forecasting-backtest-pipeline.md](examples/forecasting-backtest-pipeline.md) for a complete, executable Python rolling-origin backtest comparing Seasonal Naive, Holt-Winters, SARIMAX, and `HistGradientBoostingRegressor` with conformal prediction intervals.

**Authoritative external documentation:**
- Hyndman, R. J. & Athanasopoulos, G., *Forecasting: Principles and Practice (3rd ed.)*: https://otexts.com/fpp3/
- `statsmodels` Time Series Analysis (`tsa`, `SARIMAX`, `ExponentialSmoothing`, `ETSModel`, `STL`, `MSTL`): https://www.statsmodels.org/stable/tsa.html
- `scikit-learn` (`HistGradientBoostingRegressor`, `TimeSeriesSplit`, quantile/Poisson losses): https://scikit-learn.org/stable/
- `SciPy` (`scipy.stats.boxcox`, `scipy.special.inv_boxcox`): https://docs.scipy.org/doc/scipy/
- `pandas` Time Series / Date Functionality: https://pandas.pydata.org/docs/user_guide/timeseries.html
