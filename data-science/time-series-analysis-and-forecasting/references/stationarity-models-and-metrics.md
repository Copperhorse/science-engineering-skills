# Stationarity, Model Selection, Multi-Step Strategies & Forecast Metrics

This reference provides the mathematical diagnostics, decision matrices, and metric formulas supporting `SKILL.md`.

---

## 1. Stationarity & Joint ADF + KPSS Interpretation

A time series $\{y_t\}$ is **weakly (covariance) stationary** if:
1. Constant mean: $\mathbb{E}[y_t] = \mu$ for all $t$.
2. Finite constant variance: $\text{Var}(y_t) = \sigma^2 < \infty$ for all $t$.
3. Time-invariant autocovariance: $\text{Cov}(y_t, y_{t+k}) = \gamma(k)$ depends only on lag $k$, not $t$.

Never rely on a single unit-root test. **ADF** tests the null hypothesis of a unit root (non-stationary), while **KPSS** tests the null hypothesis of level or trend stationarity. Run both on the **training window only** using matching deterministic specifications (`regression="c"` for constant/level, `regression="ct"` when testing around a linear trend).

### ADF + KPSS 2×2 Joint Decision Table ($\alpha = 0.05$)

| ADF Result ($H_0$: unit root) | KPSS Result ($H_0$: stationary) | Statistical Diagnosis | Recommended Action |
|---|---|---|---|
| **Reject $H_0$** ($p < 0.05$) | **Fail to reject $H_0$** ($p \ge 0.05$) | **Stationary** (both agree) | Set $d = 0$; proceed to ARMA/SARIMAX order selection on $y_t$ (still check seasonal unit root $D$). |
| **Fail to reject $H_0$** ($p \ge 0.05$) | **Reject $H_0$** ($p < 0.05$) | **Non-stationary (unit root)** (both agree) | Difference once ($d = 1$, or seasonal $D = 1$ if strong seasonal persistence); re-run ADF + KPSS. Rarely exceed $d + D \le 2$. |
| **Reject $H_0$** ($p < 0.05$) | **Reject $H_0$** ($p < 0.05$) | **Trend-stationary or structural break / fractional integration** | Re-run with `regression="ct"` (linear trend). If stationary around trend, include a deterministic trend term or use damped trend / difference $d=1$ if trend slope shifts over time. Inspect for level shifts. |
| **Fail to reject $H_0$** ($p \ge 0.05$) | **Fail to reject $H_0$** ($p \ge 0.05$) | **Inconclusive (low statistical power)** — common in short series ($T < 60$) or near-unit-root AR($1$) ($\phi \approx 0.95$) | Rely on visual inspection, ACF decay rate, domain knowledge, and **rolling-origin CV** comparing $d=0$ vs. $d=1$ rather than trusting a single $p$-value. |

**Practical caveats:**
- `statsmodels.tsa.stattools.kpss` clamps printed $p$-values to `[0.01, 0.10]` and emits `InterpolationWarning` when the statistic falls outside tabulated critical values. Compare `kpss_stat` directly against `crit["5%"]` when exact boundary checks matter.
- Always stabilize growing variance (log / Box-Cox) **before** differencing and running stationarity tests; multiplicative heteroscedasticity distorts unit-root test size.

---

## 2. Decomposition & ACF/PACF Diagnostics

### Additive vs. Multiplicative Decomposition

- **Additive:** $y_t = T_t + S_t + R_t$ when seasonal amplitude stays roughly constant across levels.
- **Multiplicative:** $y_t = T_t \cdot S_t \cdot R_t$ (or $\log y_t = \log T_t + \log S_t + \log R_t$) when seasonal swings scale proportionally with the level.
- **Classical (`seasonal_decompose`) vs. `STL` vs. `MSTL`:**
  - Avoid classical moving-average decomposition for production analysis: it loses endpoints, assumes rigid constant seasonality, and is easily corrupted by outliers.
  - Use **`STL(y, period=s, robust=True)`** (`statsmodels.tsa.seasonal.STL`) for single seasonality; it allows evolving seasonal patterns and downweights anomalies.
  - Use **`MSTL(y, periods=(s1, s2), stl_kwargs={"robust": True})`** for multiple seasonalities (e.g., `(24, 168)` for hourly or `(7, 365)` for daily series).
- **Trend and Seasonal Strength** (Wang, Smith & Hyndman):
  $$F_T = \max\left(0,\; 1 - \frac{\text{Var}(R_t)}{\text{Var}(T_t + R_t)}\right), \qquad F_S = \max\left(0,\; 1 - \frac{\text{Var}(R_t)}{\text{Var}(S_t + R_t)}\right)$$
  Values near $1$ indicate strong trend/seasonality; values near $0$ indicate noise-dominated components where complex seasonal models overfit.

### ACF & PACF Order Identification Guide (on Stationary Series)

| Process | ACF Behavior | PACF Behavior | Modeling Note |
|---|---|---|---|
| **White noise** | All lags $\approx 0$ (within $\pm 1.96/\sqrt{T}$) | All lags $\approx 0$ | No extractable linear serial structure left |
| **Non-stationary** | Very slow linear decay across many lags | Large spike near $1$ at lag $1$ | Apply regular ($d=1$) or seasonal ($D=1$) differencing first |
| **AR($p$)** | Exponential decay or damped sinusoid | Cuts off sharply after lag $p$ | Start with `order=(p, d, 0)` |
| **MA($q$)** | Cuts off sharply after lag $q$ | Exponential decay or damped sinusoid | Start with `order=(0, d, q)` |
| **ARMA($p, q$)** | Tails off after lag $q - p$ | Tails off after lag $p - q$ | Compare small grids ($p, q \le 3$) via AICc + rolling-origin CV |
| **Seasonal AR($P$) / MA($Q$)** | Spikes/decay at multiples $s, 2s, 3s$ | Spikes/decay at multiples $s, 2s, 3s$ | Keep $P, Q \le 2$ and $D \le 1$; prefer Fourier `exog` when $s \ge 52$ |

**Residual White-Noise Test (Ljung-Box):**
- Run `acorr_ljungbox(resid, lags=[l1, l2], model_df=p + q + P + Q, return_df=True)`.
- Choose `lags` at $\min(10, T/5)$ for non-seasonal data and $\min(2s, T/5)$ for seasonal data, always ensuring `lag > model_df`.
- Rejecting $H_0$ (`lb_pvalue < 0.05`) signals unmodeled autocorrelation: point forecasts are suboptimal and analytical prediction intervals underestimate uncertainty.

---

## 3. Variance Stabilization & Bias-Adjusted Back-Transformation

When applying Box-Cox transformation with parameter $\lambda$:
$$w_t = \begin{cases} \ln(y_t), & \lambda = 0 \\ \frac{y_t^\lambda - 1}{\lambda}, & \lambda \neq 0 \end{cases}$$
(requires $y_t > 0$; for non-negative series with zeros, use `np.log1p` or `scipy.special.boxcox1p`, or switch to count/Poisson models).

Applying the raw inverse transformation to a point forecast $\hat{w}_{t+h}$ yields the **median** forecast, NOT the **mean**. For skewed distributions, summing median forecasts across days or SKUs causes systematic downward bias. Use the **bias-adjusted mean forecast** (Hyndman & Athanasopoulos, FPP3 §5.6) using the $h$-step forecast variance $\sigma_h^2$ on the transformed scale:

$$\hat{y}_{t+h}^{\text{mean}} = \begin{cases} \exp(\hat{w}_{t+h})\left(1 + \frac{\sigma_h^2}{2}\right) \;\text{ or exact lognormal }\; \exp\!\left(\hat{w}_{t+h} + \frac{\sigma_h^2}{2}\right), & \lambda = 0 \\[6pt] (\lambda \hat{w}_{t+h} + 1)^{1/\lambda}\left[1 + \frac{\sigma_h^2(1 - \lambda)}{2(\lambda \hat{w}_{t+h} + 1)^2}\right], & \lambda \neq 0 \end{cases}$$

- Fit $\lambda$ strictly on each training fold (never the full dataset).
- Prediction interval endpoints **do** transform monotonically via the plain inverse `inv_boxcox(lower_w, lam)` and `inv_boxcox(upper_w, lam)` because quantiles are equivariant under monotonic transforms.

---

## 4. Model Selection Matrix

| Model Class | Library / API | Data Requirements | Strengths | Failure Modes / Limitations | Compute Profile |
|---|---|---|---|---|---|
| **Naive / Seasonal Naive / Drift / MA** | Pure NumPy / pandas | Any series ($T \ge s$) | Zero tuning, fast, essential MASE baseline | Cannot model trend+seasonality interactions or exog | Instant ($<1$ ms/series) |
| **Holt-Winters (`ExponentialSmoothing`)** | `statsmodels.tsa.holtwinters` | Univariate, regular, $T \ge 2s$ | Strong baseline for trend + single seasonality; damped trend prevents long-horizon blow-up | No native exogenous variables; no built-in analytical PIs (use `ETSModel` or residual conformal) | Very fast (~5–50 ms/series) |
| **State-Space ETS (`ETSModel`)** | `statsmodels.tsa.exponential_smoothing.ets` | Univariate, regular, $T \ge 2s$ | Exact likelihood, AICc, analytical & simulated prediction intervals (`get_prediction`) | Multiplicative error/seasonality requires $y_t > 0$; no native exog | Fast (~20–200 ms/series) |
| **SARIMA / SARIMAX** | `statsmodels.tsa.statespace.sarimax` | Regular, stationary after $(d,D)$, known future `exog` | Handles autocorrelation + linear exogenous effects + Kalman missing-value handling | Slow for $s \ge 52$; fragile to outliers/breaks; unstable MLE if over-parameterized | Moderate–Slow (0.1–10+ s/series) |
| **MSTL + ETS/ARIMA/Ridge** | `MSTL` + `statsmodels` / `sklearn` | Multiple seasonal periods, $T \ge 2 s_{\max}$ | Cleanly separates high-frequency + annual cycles; interpretable components | Two-stage error propagation; needs residual-based or bootstrap PIs | Fast–Moderate |
| **Local / Global GBDT** | `HistGradientBoostingRegressor` / LightGBM | Panel ($N \ge 50$) or long series ($T \ge 300$) + lags/calendar/exog | Captures nonlinear promo/price/calendar interactions; scales to 100k+ SKUs; supports `loss="quantile"` & `"poisson"` | Trees **cannot extrapolate** outside training target range (must detrend/difference or use linear hybrid for strong trends) | Fast global training; low per-series amortized cost |
| **Intermittent Demand (Croston-SBA / TSB / Poisson-Tweedie GBDT)** | Custom NumPy SBA / `HistGradientBoostingRegressor(loss="poisson")` | High zero fraction ($>30\%$–$50\%$), sporadic counts | Separates arrival interval from demand size (SBA) or respects count support | Standard Gaussian/MAPE pipelines fail catastrophically on sparse zeros | Very fast |

---

## 5. Multi-Step Forecasting Strategies (for Tabular ML)

| Strategy | How It Works | Pros | Cons | Best Used When |
|---|---|---|---|---|
| **Recursive (Iterated)** | Train one 1-step model $\hat{y}_{t+1} = f(y_t, \dots)$; feed $\hat{y}_{t+1}$ back as lag feature for $h=2 \dots H$. | Single model to maintain; consistent step-to-step dynamics. | Errors compound across $h$; distribution shift between true lags (train) and predicted lags (test); biased under nonlinearities. | Short horizons ($H \le 7$), smooth low-noise series, or strict compute limits. |
| **Direct** | Train $H$ separate models $f_h$ using only features available at origin $t_0$ (lags $\ge h$) to predict $y_{t_0+h}$. | Zero recursive error accumulation; each model optimizes directly for horizon $h$. | Trains $H$ models; ignores cross-horizon correlation; loses very recent lags for large $h$. | Moderate horizons ($H \le 28$) with strong exogenous/calendar drivers. |
| **Horizon-Indexed Global (Direct-Pooled)** | Expand training rows across $(t_0, h)$ pairs with `h` as a feature; train one global model. | Single model; shares strength across horizons and series; zero recursive compounding. | Dataset expands by up to factor $H$ (subsample origins if large); careful horizon-stratified weighting needed. | Large panels ($N \ge 100$) with medium-to-long horizons ($H = 14$–$90$). |
| **Multi-Output (MIMO)** | Single model outputs vector $[\hat{y}_{t+1}, \dots, \hat{y}_{t+H}]$. | Preserves cross-horizon structure without recursion. | Limited native support in GBDTs (requires `MultiOutputRegressor` wrapper = Direct); mainly suited to linear/ridge or neural nets. | Regular grids with linear/ridge or sequence models when horizon correlation is vital. |

---

## 6. Forecast Accuracy & Probabilistic Uncertainty Metrics

Let $e_t = y_t - \hat{y}_t$ over evaluation points $t = 1 \dots n$ and training series $y_1^{\text{tr}} \dots y_T^{\text{tr}}$ with seasonal period $s$.

### Point Forecast Metrics

- **MAE:** $\frac{1}{n} \sum_{t=1}^n |e_t|$ — optimal point estimate is the **median**; robust to outliers; scale-dependent.
- **RMSE:** $\sqrt{\frac{1}{n} \sum_{t=1}^n e_t^2}$ — optimal point estimate is the **mean**; penalizes large spikes; scale-dependent.
- **WAPE (Weighted Absolute Percentage Error):**
  $$\text{WAPE} = \frac{\sum_{t=1}^n |y_t - \hat{y}_t|}{\sum_{t=1}^n |y_t|}$$
  Well-defined when individual $y_t = 0$ (as long as total volume $> 0$); naturally weights high-volume periods/SKUs.
- **MASE (Mean Absolute Scaled Error — Hyndman & Koehler, 2006):**
  $$\text{MASE} = \frac{\frac{1}{n}\sum_{t=1}^n |y_t - \hat{y}_t|}{\frac{1}{T - s}\sum_{j=s+1}^T |y_j^{\text{tr}} - y_{j-s}^{\text{tr}}|}$$
  Scale-free, symmetric, safe with zeros, and directly interpretable: **$\text{MASE} < 1$ beats in-sample Seasonal Naive**; **$\text{MASE} > 1$ is worse than Seasonal Naive**. Always compute the denominator strictly on the **training fold** (never include test data). For non-seasonal data set $s = 1$.
- **MAPE & sMAPE (Use with Extreme Caution):**
  - $\text{MAPE} = \frac{100}{n}\sum |e_t / y_t|$ is **undefined (infinite)** whenever $y_t = 0$ and strongly asymmetric (penalizes over-forecasting more than under-forecasting).
  - $\text{sMAPE} = \frac{200}{n}\sum \frac{|y_t - \hat{y}_t|}{|y_t| + |\hat{y}_t|}$ is still unstable near $0$ and asymmetric when $y_t \neq \hat{y}_t$. Prefer **WAPE + MASE**.

### Probabilistic & Prediction Interval Metrics

- **Pinball (Quantile) Loss** for quantile $\tau \in (0, 1)$ and quantile forecast $\hat{q}_\tau$:
  $$L_\tau(y, \hat{q}_\tau) = \max\big(\tau(y - \hat{q}_\tau),\; (\tau - 1)(y - \hat{q}_\tau)\big)$$
  Note: $2 \cdot L_{0.5}(y, \hat{q}_{0.5}) = |y - \hat{q}_{0.5}|$ (MAE). Averaging $2 \cdot L_\tau$ across a uniform quantile grid (e.g., $\tau \in \{0.05, 0.10, \dots, 0.95\}$) approximates **CRPS** (Continuous Ranked Probability Score).
- **PICP (Prediction Interval Coverage Probability):**
  $$\text{PICP}_{1-\alpha} = \frac{1}{n}\sum_{t=1}^n \mathbb{I}\!\left(y_t \in [\hat{L}_t, \hat{U}_t]\right)$$
  Should match nominal coverage $1 - \alpha$ (e.g., 0.80 or 0.95). Always pair PICP with **mean interval width** or **Winkler Score** so trivially wide intervals are penalized:
  $$W_\alpha(y, L, U) = (U - L) + \frac{2}{\alpha}(L - y)\,\mathbb{I}(y < L) + \frac{2}{\alpha}(y - U)\,\mathbb{I}(y > U)$$

### Generating Calibrated Prediction Intervals

1. **Parametric state-space intervals (`SARIMAX.get_forecast().conf_int`, `ETSModel.get_prediction().summary_frame`):** Fast and analytically horizon-widening, but assume Gaussian, homoscedastic, uncorrelated innovations—often **undercover** in real data.
2. **Conformal / Historical Multi-Horizon Residual Quantiles:** Collect out-of-sample rolling-origin residuals $r_{c, h} = y_{c+h} - \hat{y}_{c+h \mid c}$ stratified by horizon step $h$. Construct $[\hat{y}_{t_0+h} + Q_{\alpha/2}(r_{\cdot, h}),\; \hat{y}_{t_0+h} + Q_{1-\alpha/2}(r_{\cdot, h})]$ (asymmetric empirical quantiles) or symmetric conformal half-width $Q_{(1-\alpha)(1 + 1/m)}(|r_{\cdot, h}|)$. Distribution-free and automatically captures horizon growth and skewness.
3. **Quantile Regression (`HistGradientBoostingRegressor(loss="quantile", quantile=...)`):** Directly models conditional heteroscedasticity (wider intervals during promos/holidays); check for quantile crossing and re-calibrate width via conformalized quantile regression (CQR) on validation cutoffs.
4. **STL / Block Residual Bootstrap:** Resample contiguous residual blocks (preserving residual autocorrelation) and re-fit/re-simulate forecast paths when analytical formulas do not exist.
