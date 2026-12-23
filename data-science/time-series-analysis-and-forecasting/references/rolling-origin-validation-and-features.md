# Rolling-Origin Validation, Leakage-Free Features & Exogenous Rules

This reference details how to design uncontaminated temporal validation schemes, engineer safe tabular time-series features, handle exogenous variables honestly, and treat temporal anomalies (missing gaps, DST, censored stockouts).

---

## 1. Why Standard K-Fold Cross-Validation Is Invalid for Time Series

Standard random or stratified $K$-fold CV breaks the arrow of time:
1. **Serial correlation leakage:** Because $y_t$ is strongly correlated with $y_{t-1}$ and $y_{t+1}$, predicting a masked day $y_t$ while training on $y_{t-1}$ and $y_{t+1}$ becomes interpolation rather than forecasting.
2. **Lag & rolling leakage:** Any lagged or rolling feature at $t+1$ directly encodes $y_t$ from the validation fold.
3. **Regime leakage:** Training on post-shock data to evaluate pre-shock folds hides non-stationarity and structural breaks.

Even `sklearn.model_selection.TimeSeriesSplit` requires care: its default splits evaluate variable-length test blocks as a single step rather than mimicking a fixed operational multi-step horizon $H$ across rolling forecast origins.

---

## 2. Expanding-Window vs. Sliding-Window Rolling-Origin CV

In **rolling-origin cross-validation** (also called time-series backtesting), you select a sequence of forecast origins $t_1 < t_2 < \dots < t_K$. For each origin $t_k$:
- **Training set:** observations strictly up to $t_k$ (for expanding: $[1, t_k]$; for sliding of length $W$: $[t_k - W + 1, t_k]$).
- **Test set:** observations $[t_k + 1, t_k + H]$ predicted using **only** information available at $t_k$.

```text
Expanding Window (H = 7, stride = 7):
Cutoff 1: [================ TRAIN ================][ TEST h=1..7 ]
Cutoff 2: [=================== TRAIN ===================][ TEST h=1..7 ]
Cutoff 3: [====================== TRAIN ======================][ TEST h=1..7 ]

Sliding Window (W = fixed, H = 7, stride = 7):
Cutoff 1: [================ TRAIN ================][ TEST h=1..7 ]
Cutoff 2:       [================ TRAIN ================][ TEST h=1..7 ]
Cutoff 3:             [================ TRAIN ================][ TEST h=1..7 ]
```

### Design Rules

| Parameter | Guidance | Failure Mode If Ignored |
|---|---|---|
| **Window type** | Use **expanding** when the data-generating process is stable and more history lowers variance; use **sliding** when structural breaks, product lifecycle shifts, or concept drift make old history stale. Compare both when drift is suspected. | Expanding window averages stale pre-break regimes; too-short sliding window loses annual seasonality estimation. |
| **Minimum initial window** | At least $2s$ (preferably $\ge 3s$) for seasonal period $s$ (e.g., $\ge 2$ full years for annual seasonality, $\ge 4$–$8$ weeks for weekly seasonality). | Seasonal components and Box-Cox/STL fits are unidentifiable or wildly noisy in early cutoffs. |
| **Number of cutoffs $K$** | At least $4$–$8$ cutoffs (ideally spanning a full seasonal cycle, e.g., 12 monthly cutoffs for annual retail). | A single cutoff can coincide with a holiday or quiet period and pick the wrong model. |
| **Stride between cutoffs** | Non-overlapping (`stride = H`) gives independent test targets for cleaner error CIs; overlapping (`stride < H`, e.g., weekly origins for $H=28$) yields more calibration residuals for conformal intervals (account for overlapping residual correlation when estimating SEs). | Evaluating only one calendar weekday of origins (e.g., always Mondays) masks weekend-origin behavior. |
| **Purging / Embargo gap** | If the target is a multi-day aggregate (e.g., next-7-day sum $Y_t = \sum_{j=1}^7 y_{t+j}$), drop training rows whose target window overlaps the test origin $t_k$ (gap $\ge H - 1$). | Training targets leak realized values occurring inside the test window. |
| **Fold-scoped preprocessing** | Re-fit Box-Cox $\lambda$, scalers, imputers, STL/MSTL decomposition, target encoders, and feature selectors **inside** each cutoff's training window. | Global scaling or global STL leaks test-window trend and variance into training. |

### Minimal Rolling-Origin Splitter Pattern

```python
from collections.abc import Iterator

def rolling_origin_splits(
    n_obs: int,
    horizon: int,
    n_cutoffs: int,
    stride: int | None = None,
    window_size: int | None = None,
) -> Iterator[tuple[int, slice, slice]]:
    """Yield (origin_idx, train_slice, test_slice) ending at the end of the series."""
    step = horizon if stride is None else stride
    last_origin = n_obs - horizon
    first_origin = last_origin - (n_cutoffs - 1) * step
    if first_origin <= 0:
        raise ValueError("Series too short for requested n_cutoffs, horizon, and stride.")
    for origin in range(first_origin, last_origin + 1, step):
        start = 0 if window_size is None else max(0, origin - window_size)
        yield origin, slice(start, origin), slice(origin, origin + horizon)
```

---

## 3. Leakage-Free Feature Engineering Rules

### The Origin Availability Invariant

> Every feature column $x_{i}$ used to predict target $y_{t_0 + h}$ MUST be deterministic or completely observed at timestamp $\le t_0$.

Check every feature family against this invariant:

1. **Lag features:**
   - **Direct $h$-step model:** Smallest allowed target lag is $h$: `y.shift(h)`, `y.shift(h + 1)`, `y.shift(h + 7)`, `y.shift(h + 14)`. Using `y.shift(1)` in a direct $h=7$ model leaks 6 future days!
   - **Recursive 1-step model:** `y.shift(1)` is valid during training, **only** if at forecast time $h \ge 2$ you populate lags strictly from previous **predictions** $\hat{y}_{t_0+1}, \dots, \hat{y}_{t_0+h-1}$—never ground-truth test values.
   - **Panel data:** ALWAYS group by series ID before shifting (`df.groupby("series_id")[target].shift(h)`) so the tail of SKU A never bleeds into the head of SKU B.

2. **Rolling & EWMA statistics:**
   - **NEVER** compute `df["y"].rolling(7).mean()` as a feature for `y`—pandas includes the current row `y_t` by default!
   - **NEVER** use `center=True` (uses future observations).
   - **ALWAYS** shift by the forecast horizon first:
     ```python
     # Safe for direct h-step prediction
     base = df.groupby("series_id")["y"].shift(h)
     roll_mean_7 = base.groupby(df["series_id"]).transform(lambda s: s.rolling(7, min_periods=3).mean())
     ewm_mean = base.groupby(df["series_id"]).transform(lambda s: s.ewm(alpha=0.2, adjust=False).mean())
     ```

3. **Calendar & holiday features (deterministic — safe for all $h$):**
   - Extract from local business timezone: `dayofweek`, `day`, `month`, `is_weekend`, `is_month_start`, `is_month_end`, days-to/from major moving holidays (Black Friday, Easter, Lunar New Year).
   - Prefer cyclical encodings (`sin`/`cos`) or tree-friendly integer/categorical encodings rather than assuming December (12) is far from January (1) in linear models.

4. **Fourier seasonal terms (deterministic — safe for all $h$):**
   - For period $P$ (e.g., $P = 365.25$ for daily annual cycle, $P = 168$ for hourly weekly cycle) and harmonic order $K$:
     $$\sin\!\left(\frac{2\pi k t}{P}\right), \quad \cos\!\left(\frac{2\pi k t}{P}\right), \qquad k = 1, \dots, K$$
   - Tune $K$ (typically $K \in [2, 10]$) via AICc or rolling-origin CV. Fourier terms handle non-integer periods ($365.25$, $52.1775$) and multiple seasonalities cleanly inside both `SARIMAX(exog=...)` and GBDTs.

5. **Cross-series / target-encoded aggregates:**
   - Never compute global series mean/std across the entire dataset before splitting. Compute series-level scaling statistics (`mean_train`, `std_train`) strictly on `train_slice` ($t \le t_0$) inside each cutoff.

---

## 4. The Exogenous Variable Availability Rule

Exogenous regressors ($X_t$) are the #1 source of subtle, catastrophic production degradation in forecasting projects. Classify every exogenous variable into one of three tiers before adding it to a model:

| Tier | Definition | Examples | Rules for Training & Backtesting |
|---|---|---|---|
| **Tier 1: Known Future (Deterministic / Scheduled)** | Value at $t_0 + h$ is known with certainty at origin $t_0$. | Calendar/holidays, locked promotion schedule, contractual price changes, scheduled store closures, planned maintenance. | Safe to pass directly at $t_0 + h$ in training and backtest. Verify whether late promo changes happen in reality (if promos change 3 days out, horizon $h > 3$ is actually Tier 2!). |
| **Tier 2: Forecasted Exogenous (Uncertain Future)** | Future value at $t_0 + h$ must itself be forecasted at $t_0$. | Temperature/precipitation, macro GDP/inflation, exchange rates, upstream supply deliveries. | **Never backtest using realized historical actuals** (creates severe optimistic leakage!). Backtest using **historical vintage forecasts** made at origin $t_0$ for $t_0 + h$, or simulate realistic forecast error by horizon $h$. |
| **Tier 3: Contemporaneous Unknown** | Observed only at or after $t_0 + h$ and not forecasted ahead. | Store foot traffic, website sessions, same-day competitor price changes, real-time server errors. | **Forbidden** at time $t_0 + h$. Either lag by $\ge h$ (turning it into an origin-available predictor $X_{t_0}$) or drop it. |

---

## 5. Handling Irregular Spacing, Missing Intervals, DST & Censored Demand

### Irregular Spacing & Missing Timestamps
- **Check first:** Compare `len(df)` against `len(pd.date_range(df.index.min(), df.index.max(), freq=expected_freq))`.
- **Reindex explicitly:** `df = df.asfreq(expected_freq)` before computing `.shift()`, `.diff()`, `STL`, or `SARIMAX`. Otherwise `.shift(7)` jumps over missing days and aligns the wrong weekday!
- **Missing-value handling by model:**
  - `SARIMAX` (Kalman filter) handles `np.nan` in `endog` natively without ad-hoc imputation (though `exog` cannot contain `NaN`).
  - `STL` and `ExponentialSmoothing` require complete series: interpolate short isolated gaps (e.g., seasonal interpolation or linear interpolation for 1–2 missing points) and flag longer outages with an explicit indicator.
  - Distinguish **no transaction recorded** (true zero sales on an open day -> fill with `0`) from **store closed / sensor offline** (missing/non-operating -> keep `NaN` or explicit `is_closed` regressor).

### Timezones & Daylight Saving Time (DST)
- Store and join all raw time series in **UTC** (`tz="UTC"`) so monotonic ordering, lag intervals, and rolling durations never suffer duplicate or missing wall-clock hours.
- Convert to local business timezone **only** when deriving human-behavior calendar features (`hour`, `dayofweek`, `is_holiday`).
- For hourly series in local time, decide explicitly whether the 25-hour fall-back day aggregates/splits the repeated hour and whether the 23-hour spring-forward missing hour is flagged as non-existent rather than imputed as a demand drop.

### Censored Demand (Stockouts & Capacity Caps)
- When `inventory == 0` (or service capacity is saturated), observed sales represent $\min(\text{true demand}, \text{available stock})$—**right-censored demand**.
- Treating stockout zeros as true zero demand teaches the model to forecast low demand right when the item is most popular, creating a **death spiral** of chronic under-stocking.
- **Mitigations (ordered by complexity):**
  1. **Flag & audit:** Always track `is_stockout` alongside sales; quantify % of zero days that are stockouts.
  2. **Exclude from loss / treat as missing:** In `SARIMAX`, set stockout `endog` to `np.nan` (Kalman filter interpolates state) or in GBDTs set `sample_weight = 0` on stockout rows (never include stockout zeros inside unadjusted rolling means!).
  3. **Demand unconstraining:** Impute censored rows using same-weekday/non-stockout local seasonal level or survival/Tobit right-censored regression, and clearly tag unconstrained vs. observed history in model reports.
