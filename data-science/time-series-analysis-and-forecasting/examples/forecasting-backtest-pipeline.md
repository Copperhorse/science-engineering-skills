# Worked Example: Rolling-Origin Forecasting Backtest Pipeline

This executable example demonstrates a complete, leakage-free daily retail demand forecasting backtest comparing:
1. **Seasonal Naive** ($s = 7$, mandatory baseline)
2. **Damped Holt-Winters** (`statsmodels.tsa.holtwinters.ExponentialSmoothing`)
3. **SARIMAX** (`statsmodels.tsa.statespace.sarimax.SARIMAX`) with known future promotions + annual Fourier terms
4. **Horizon-Indexed Global GBDT** (`sklearn.ensemble.HistGradientBoostingRegressor`) with strictly origin-available lags, shifted rolling stats, calendar, Fourier terms, and known future promotions

It also performs initial temporal auditing, joint ADF + KPSS stationarity testing, STL decomposition, Ljung-Box residual checks, scale-free metrics (**MASE**, **WAPE**, **MAE**, **RMSE**), and **conformalized 80% / 95% prediction intervals** evaluated by **PICP** and **Pinball loss**.

## Prerequisites

- Python 3.11+
- `numpy>=1.26`, `pandas>=2.2`, `scipy>=1.14`, `statsmodels>=0.14.2`, `scikit-learn>=1.5`

## Executable Pipeline (`backtest_pipeline.py`)

```python
"""End-to-end rolling-origin time-series forecasting backtest.

Demonstrates leakage-free evaluation across 5 expanding-window cutoffs (H=14),
joint ADF+KPSS diagnostics, STL decomposition, MASE/WAPE/Pinball/PICP metrics,
Ljung-Box residual checks, and empirical conformal prediction intervals.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss


def generate_synthetic_retail_demand(n_days: int = 820, seed: int = 42) -> pd.DataFrame:
    """Create realistic daily demand with trend, weekly + annual seasonality, and known promos."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)

    trend = 120.0 + 0.06 * t
    weekly = np.array([0.0, -6.0, -4.0, 2.0, 12.0, 26.0, 18.0])[dates.dayofweek]
    annual = 18.0 * np.sin(2.0 * np.pi * t / 365.25) - 9.0 * np.cos(2.0 * np.pi * t / 365.25)

    # Tier 1 exogenous: known planned promotion calendar (~10% of days)
    promo = (rng.random(n_days) < 0.10).astype(float)
    promo_lift = 32.0 * promo

    # AR(1) autocorrelated innovations
    eps = np.zeros(n_days, dtype=float)
    noise = rng.normal(0.0, 8.5, size=n_days)
    for i in range(1, n_days):
        eps[i] = 0.45 * eps[i - 1] + noise[i]

    demand = np.maximum(0.0, np.round(trend + weekly + annual + promo_lift + eps))
    return pd.DataFrame({"demand": demand, "promo": promo}, index=dates)


def audit_temporal_integrity(df: pd.DataFrame, expected_freq: str = "D") -> dict:
    """Verify monotonic index, duplicates, and silent missing timestamps."""
    is_monotonic = bool(df.index.is_monotonic_increasing)
    n_duplicates = int(df.index.duplicated().sum())
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq=expected_freq)
    missing_timestamps = len(full_idx.difference(df.index))
    return {
        "n_rows": len(df),
        "start": str(df.index.min().date()),
        "end": str(df.index.max().date()),
        "is_monotonic": is_monotonic,
        "n_duplicates": n_duplicates,
        "missing_timestamps": missing_timestamps,
        "zero_fraction": float((df["demand"] == 0).mean()),
    }


def adf_kpss_joint_test(y: pd.Series, regression: str = "c", alpha: float = 0.05) -> dict:
    """Run ADF and KPSS jointly to diagnose unit root vs. trend stationarity."""
    y_clean = y.dropna().astype(float)
    adf_stat, adf_p, *_ = adfuller(y_clean, regression=regression, autolag="AIC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        kpss_stat, kpss_p, *_ = kpss(y_clean, regression=regression, nlags="auto")

    if adf_p < alpha and kpss_p >= alpha:
        verdict = "stationary"
    elif adf_p >= alpha and kpss_p < alpha:
        verdict = "non_stationary_unit_root"
    elif adf_p < alpha and kpss_p < alpha:
        verdict = "trend_stationary_or_break"
    else:
        verdict = "inconclusive_low_power"
    return {
        "regression": regression,
        "adf_stat": round(float(adf_stat), 3),
        "adf_p": round(float(adf_p), 4),
        "kpss_stat": round(float(kpss_stat), 3),
        "kpss_p": round(float(kpss_p), 4),
        "verdict": verdict,
    }


def fourier_exog(index: pd.DatetimeIndex, origin_epoch: pd.Timestamp, period: float = 365.25, order: int = 2) -> pd.DataFrame:
    """Deterministic annual Fourier features anchored to a fixed epoch."""
    t = (index - origin_epoch).days.to_numpy(dtype=float)
    cols = {}
    for k in range(1, order + 1):
        cols[f"sin_{k}"] = np.sin(2.0 * np.pi * k * t / period)
        cols[f"cos_{k}"] = np.cos(2.0 * np.pi * k * t / period)
    return pd.DataFrame(cols, index=index)


def seasonal_naive_predict(y_train: np.ndarray, horizon: int, season_len: int = 7) -> np.ndarray:
    return np.resize(y_train[-season_len:], horizon).astype(float)


def holt_winters_predict(y_train: pd.Series, horizon: int, season_len: int = 7) -> np.ndarray:
    fit = ExponentialSmoothing(
        y_train,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=season_len,
        initialization_method="estimated",
    ).fit(optimized=True)
    return fit.forecast(horizon).to_numpy(dtype=float)


def sarimax_predict(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    epoch: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit SARIMAX with Tier-1 promo + deterministic annual Fourier terms."""
    exog_tr = pd.concat([train_df[["promo"]], fourier_exog(train_df.index, epoch)], axis=1)
    exog_te = pd.concat([future_df[["promo"]], fourier_exog(future_df.index, epoch)], axis=1)
    fit = SARIMAX(
        train_df["demand"],
        exog=exog_tr,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    pred = fit.get_forecast(steps=len(future_df), exog=exog_te).predicted_mean.to_numpy(dtype=float)
    return np.maximum(0.0, pred), fit.resid.to_numpy(dtype=float)


def build_horizon_indexed_dataset(
    df: pd.DataFrame,
    epoch: pd.Timestamp,
    horizon: int,
    max_origin_idx: int,
    eval_origin_idx: int | None = None,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Build strictly origin-available rows for (origin t0, step h) pairs.

    Invariant: every lag/rolling feature for target at (t0 + h) is computed
    strictly from indices <= t0.
    """
    y = df["demand"].to_numpy(dtype=float)
    promo = df["promo"].to_numpy(dtype=float)
    f_all = fourier_exog(df.index, epoch, order=2).to_numpy(dtype=float)
    dow_all = df.index.dayofweek.to_numpy(dtype=float)

    rows: list[list[float]] = []
    targets: list[float] = []

    if eval_origin_idx is None:
        # Training origins: require 28 days of lag history and target within train partition
        origins = range(28, max_origin_idx - horizon)
    else:
        origins = [eval_origin_idx]

    for t0 in origins:
        # Origin-available summaries strictly up to index t0 (inclusive)
        lag_0 = y[t0]
        lag_1 = y[t0 - 1]
        lag_6 = y[t0 - 6]
        lag_7 = y[t0 - 7]
        lag_14 = y[t0 - 14]
        roll7_mean = float(np.mean(y[t0 - 6 : t0 + 1]))
        roll28_mean = float(np.mean(y[t0 - 27 : t0 + 1]))
        roll28_std = float(np.std(y[t0 - 27 : t0 + 1]))
        # Trend proxy available at t0 (local drift over last 28 vs prior 28 days)
        recent_slope = roll7_mean - roll28_mean

        for h in range(1, horizon + 1):
            tgt_idx = t0 + h
            # Target-date deterministic calendar & known future promo (Tier 1)
            row = [
                float(h),
                float(t0 + h),  # time index (note: trees extrapolate flat; pair with linear trend if needed)
                dow_all[tgt_idx],
                promo[tgt_idx],
                f_all[tgt_idx, 0], f_all[tgt_idx, 1], f_all[tgt_idx, 2], f_all[tgt_idx, 3],
                lag_0, lag_1, lag_6, lag_7, lag_14,
                roll7_mean, roll28_mean, roll28_std, recent_slope,
            ]
            rows.append(row)
            if eval_origin_idx is None:
                targets.append(y[tgt_idx])

    cols = [
        "h", "time_idx", "dow", "promo",
        "sin_1", "cos_1", "sin_2", "cos_2",
        "y_t0", "y_t0_m1", "y_t0_m6", "y_t0_m7", "y_t0_m14",
        "roll7_mean", "roll28_mean", "roll28_std", "recent_slope",
    ]
    X = pd.DataFrame(rows, columns=cols)
    return X, (np.array(targets, dtype=float) if eval_origin_idx is None else None)


def gbdt_predict(df_full: pd.DataFrame, origin_idx: int, horizon: int, epoch: pd.Timestamp) -> np.ndarray:
    """Train horizon-indexed HistGradientBoostingRegressor on y_t - roll28_mean (detrended target)."""
    X_tr, y_tr_raw = build_horizon_indexed_dataset(df_full, epoch, horizon, max_origin_idx=origin_idx)
    assert y_tr_raw is not None
    # Predict residual over local 28-day level so GBDT extrapolates smoothly under trend
    y_tr_adj = y_tr_raw - X_tr["roll28_mean"].to_numpy()

    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_depth=5,
        learning_rate=0.05,
        max_iter=200,
        min_samples_leaf=20,
        random_state=42,
    )
    model.fit(X_tr, y_tr_adj)

    # Prediction at origin_idx - 1 (last observed training row) for next `horizon` days
    X_te, _ = build_horizon_indexed_dataset(
        df_full, epoch, horizon, max_origin_idx=origin_idx, eval_origin_idx=origin_idx - 1
    )
    pred = model.predict(X_te) + X_te["roll28_mean"].to_numpy()
    return np.maximum(0.0, pred)


def pinball_loss(y_true: np.ndarray, y_q: np.ndarray, tau: float) -> float:
    diff = y_true - y_q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, season_len: int = 7) -> dict:
    err = y_true - y_pred
    scale = float(np.mean(np.abs(y_train[season_len:] - y_train[:-season_len])))
    mae = float(np.mean(np.abs(err)))
    return {
        "MAE": mae,
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE": float(np.sum(np.abs(err)) / max(np.sum(np.abs(y_true)), 1e-12)),
        "MASE": mae / max(scale, 1e-12),
    }


def main() -> None:
    df = generate_synthetic_retail_demand(n_days=820, seed=42)
    epoch = df.index[0]

    print("=== 1. Temporal Audit ===")
    print(audit_temporal_integrity(df, expected_freq="D"))

    # Inspect stationarity & STL strictly on initial training slice (first 680 days)
    init_train = df["demand"].iloc[:680]
    print("\n=== 2. Joint Stationarity Diagnostics (Initial Training Window) ===")
    print("Level (c): ", adf_kpss_joint_test(init_train, regression="c"))
    print("Trend (ct):", adf_kpss_joint_test(init_train, regression="ct"))
    print("Diff (d=1):", adf_kpss_joint_test(init_train.diff().dropna(), regression="c"))

    stl = STL(init_train, period=7, robust=True).fit()
    f_trend = max(0.0, 1.0 - np.var(stl.resid) / np.var(stl.trend + stl.resid))
    f_seas = max(0.0, 1.0 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid))
    print(f"STL strength -> Trend F_T={f_trend:.3f}, Weekly Seasonal F_S={f_seas:.3f}")

    # Rolling-origin CV: 8 expanding cutoffs (first 4 calibrate conformal intervals, last 4 evaluate coverage)
    horizon = 14
    n_cutoffs = 8
    stride = 14
    last_origin = len(df) - horizon
    origins = [last_origin - k * stride for k in range(n_cutoffs - 1, -1, -1)]

    records: list[dict] = []
    residuals_by_model: dict[str, list[np.ndarray]] = {
        "SeasonalNaive": [], "HoltWinters": [], "SARIMAX": [], "GBDT_Direct": [],
    }
    last_sarimax_resid: np.ndarray | None = None

    for fold_idx, origin in enumerate(origins, start=1):
        tr = df.iloc[:origin]
        te = df.iloc[origin : origin + horizon]
        y_tr = tr["demand"].to_numpy()
        y_te = te["demand"].to_numpy()

        preds = {
            "SeasonalNaive": seasonal_naive_predict(y_tr, horizon, season_len=7),
            "HoltWinters": holt_winters_predict(tr["demand"], horizon, season_len=7),
        }
        sar_pred, sar_resid = sarimax_predict(tr, te, epoch)
        preds["SARIMAX"] = sar_pred
        last_sarimax_resid = sar_resid
        preds["GBDT_Direct"] = gbdt_predict(df, origin, horizon, epoch)

        for name, y_hat in preds.items():
            m = compute_metrics(y_te, y_hat, y_tr, season_len=7)
            records.append({"fold": fold_idx, "origin": str(tr.index[-1].date()), "model": name, **m})
            residuals_by_model[name].append(y_te - y_hat)

    res_df = pd.DataFrame(records)
    print("\n=== 3. Rolling-Origin Backtest Summary (8 Cutoffs x 14-Day Horizon) ===")
    summary = res_df.groupby("model")[["MASE", "WAPE", "MAE", "RMSE"]].mean().sort_values("MASE")
    print(summary.round(4).to_string())

    # Ljung-Box check on final SARIMAX in-sample residuals (skip initial differencing burn-in)
    assert last_sarimax_resid is not None
    lb = acorr_ljungbox(last_sarimax_resid[14:], lags=[7, 14, 28], model_df=4, return_df=True)
    print("\n=== 4. SARIMAX Residual White-Noise Check (Ljung-Box, model_df=4) ===")
    print(lb.round(4).to_string())

    # Conformal / Empirical Residual Quantile Intervals (calibrate on folds 1-4, evaluate on folds 5-8)
    print("\n=== 5. Out-of-Sample Interval Coverage (Calibrated Folds 1-4 -> Tested Folds 5-8) ===")
    for name, fold_resids in residuals_by_model.items():
        cal_err = np.concatenate(fold_resids[:4])   # signed OOS residuals y - y_hat
        eval_err = np.concatenate(fold_resids[4:])  # held-out later folds
        for nominal, alpha in [(0.80, 0.20), (0.95, 0.05)]:
            q_lo, q_hi = np.quantile(cal_err, [alpha / 2.0, 1.0 - alpha / 2.0])
            # Coverage: y in [y_hat + q_lo, y_hat + q_hi]  <=>  (y - y_hat) in [q_lo, q_hi]
            picp = float(np.mean((eval_err >= q_lo) & (eval_err <= q_hi)))
            width = float(q_hi - q_lo)
            pb_lo = pinball_loss(eval_err, np.full_like(eval_err, q_lo), alpha / 2.0)
            pb_hi = pinball_loss(eval_err, np.full_like(eval_err, q_hi), 1.0 - alpha / 2.0)
            print(
                f"{name:14s} | nominal={int(nominal*100)}% | PICP={picp:.3f} | "
                f"width={width:5.1f} | avg_pinball={(pb_lo + pb_hi)/2:.3f}"
            )


if __name__ == "__main__":
    main()
```

## Interpreting the Output

When executed, verify four gates before promoting a model:
1. **Temporal audit:** Confirm `is_monotonic=True`, `n_duplicates=0`, and `missing_timestamps=0`.
2. **Baseline dominance:** Confirm the winning model (`SARIMAX` or `GBDT_Direct` with `promo` and annual Fourier terms) achieves `MASE < 1.0` and clearly beats `SeasonalNaive` and `HoltWinters` (which cannot see future planned promotions).
3. **Residual diagnostics:** Check that SARIMAX Ljung-Box `lb_pvalue >= 0.05` across lags `7, 14, 28`; if significant autocorrelation remains, refine `(p, d, q)(P, D, Q, 7)` or add missing calendar/holiday features.
4. **Interval calibration:** Check that empirical `PICP` on held-out folds 5–8 tracks nominal 80% / 95% without excessive width; for larger cutoff counts ($K \ge 20$), stratify residual quantiles by horizon step $h$ so intervals widen naturally as $h$ increases.
