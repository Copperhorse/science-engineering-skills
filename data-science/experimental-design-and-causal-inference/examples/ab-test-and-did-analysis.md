# Worked Examples: A/B Testing (Power, SRM, CUPED) & Quasi-Experimental DiD / AIPW

Complete, executable Python examples using verified modern APIs (`numpy`, `scipy`, `pandas`, `statsmodels`, `scikit-learn`).

---

## Example 1: Online A/B Test Sizing, SRM Audit, Covariate SMD & CUPED / Lin Estimation

**Scenario:** A subscription platform plans a 50/50 user-level A/B test for a new checkout flow. Primary OEC is 14-day revenue per user (`y_rev`). Historical mean is \$20.00, SD is \$45.00, and 28-day pre-experiment revenue (`x_pre_rev`) has correlation $\rho \approx 0.65$ with post-experiment revenue (new users have `NaN` for `x_pre_rev`).

```python
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.stats.power import TTestIndPower


# ---------------------------------------------------------------------------
# 1. Pre-Experiment Sizing (Power, MDE, Cluster DEFF & CUPED Savings)
# ---------------------------------------------------------------------------
def size_continuous_ab(
    baseline_sd: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
    pre_post_corr: float = 0.0,
    cluster_size: float = 1.0,
    icc: float = 0.0,
) -> dict[str, float]:
    """Compute required sample size per arm with optional CUPED and cluster DEFF."""
    effective_sd = baseline_sd * np.sqrt(1.0 - pre_post_corr**2)
    deff = 1.0 + (cluster_size - 1.0) * icc
    effect_size = mde_abs / (effective_sd * np.sqrt(deff))
    n_control = TTestIndPower().solve_power(
        effect_size=effect_size,
        alpha=alpha,
        power=power,
        ratio=ratio,
        alternative="two-sided",
    )
    n_treat = n_control * ratio
    return {
        "n_control": float(np.ceil(n_control)),
        "n_treat": float(np.ceil(n_treat)),
        "n_total": float(np.ceil(n_control + n_treat)),
        "deff": float(deff),
        "cuped_var_factor": float(1.0 - pre_post_corr**2),
    }


raw_plan = size_continuous_ab(baseline_sd=45.0, mde_abs=1.50, pre_post_corr=0.0)
cuped_plan = size_continuous_ab(baseline_sd=45.0, mde_abs=1.50, pre_post_corr=0.65)
print("Raw sizing:  ", raw_plan)
print("CUPED sizing:", cuped_plan)


# ---------------------------------------------------------------------------
# 2. Simulate Realistic Post-Test Dataset (with New Users Missing Pre-Period)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(42)
n_users = 16_000
treat = rng.binomial(1, 0.5, size=n_users)
is_new_user = rng.binomial(1, 0.20, size=n_users).astype(bool)

# Pre-experiment revenue (observed only for returning users)
latent_activity = rng.lognormal(mean=2.3, sigma=0.95, size=n_users)
x_pre_rev = np.where(is_new_user, np.nan, latent_activity + rng.normal(0.0, 4.0, size=n_users))
x_pre_rev = np.where(np.isnan(x_pre_rev), np.nan, np.maximum(x_pre_rev, 0.0))

# Post-experiment outcome with true ATE = +1.80 (heterogeneous slightly by activity)
noise = rng.normal(0.0, 22.0, size=n_users)
true_tau = 1.80 + 0.03 * (latent_activity - latent_activity.mean())
y_rev = np.maximum(0.0, 0.85 * latent_activity + treat * true_tau + noise)

df = pd.DataFrame({
    "user_id": np.arange(n_users),
    "treat": treat,
    "is_new_user": is_new_user.astype(float),
    "x_pre_rev": x_pre_rev,
    "y_rev": y_rev,
})


# ---------------------------------------------------------------------------
# 3. Hard Integrity Gate: SRM Check & Pre-Treatment Covariate Balance (SMD)
# ---------------------------------------------------------------------------
counts = [int((df["treat"] == 0).sum()), int((df["treat"] == 1).sum())]
srm_res = stats.chisquare(f_obs=counts, f_exp=[n_users * 0.5, n_users * 0.5])
print(f"\nSRM check: counts={counts}, chi2={srm_res.statistic:.3f}, p={srm_res.pvalue:.4f}")
if srm_res.pvalue < 0.001:
    raise RuntimeError("SRM detected (p < 0.001): halt analysis and audit assignment logs.")


def compute_smd_table(data: pd.DataFrame, t_col: str, covs: list[str]) -> pd.DataFrame:
    t1 = data[t_col] == 1
    records = []
    for col in covs:
        a = data.loc[t1, col].dropna()
        b = data.loc[~t1, col].dropna()
        pooled_sd = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
        smd = (a.mean() - b.mean()) / pooled_sd if pooled_sd > 0 else 0.0
        vr = a.var(ddof=1) / b.var(ddof=1) if b.var(ddof=1) > 0 else np.nan
        records.append({
            "covariate": col,
            "mean_ctrl": round(float(b.mean()), 4),
            "mean_trt": round(float(a.mean()), 4),
            "smd": round(float(smd), 4),
            "var_ratio": round(float(vr), 4),
            "pass_smd_0.1": abs(smd) < 0.1,
        })
    return pd.DataFrame(records)


print("\nCovariate Balance (SMD, not p-values):")
print(compute_smd_table(df, "treat", ["is_new_user", "x_pre_rev"]).to_string(index=False))


# ---------------------------------------------------------------------------
# 4. Estimation: Unadjusted vs. CUPED vs. Lin (2013) Interacted OLS (HC3)
# ---------------------------------------------------------------------------
# (a) Unadjusted OLS with HC3 SEs (equivalent to Welch-like robust inference)
fit_raw = sm.OLS(df["y_rev"], sm.add_constant(df[["treat"]])).fit(cov_type="HC3")

# (b) Classic pooled CUPED with missing-indicator safe handling
pre_mean = df["x_pre_rev"].mean()
x_filled = df["x_pre_rev"].fillna(pre_mean)
x_centered = x_filled - x_filled.mean()
theta = np.cov(df["y_rev"], x_centered, ddof=1)[0, 1] / np.var(x_centered, ddof=1)
y_cuped = df["y_rev"] - theta * x_centered
fit_cuped = sm.OLS(y_cuped, sm.add_constant(df[["treat"]])).fit(cov_type="HC3")

# (c) Lin (2013) interacted OLS (recommended default for unequal splits / heterogeneity)
m_centered = df["is_new_user"] - df["is_new_user"].mean()
X_lin = pd.DataFrame({
    "const": 1.0,
    "treat": df["treat"],
    "x_c": x_centered,
    "m_c": m_centered,
    "t_x": df["treat"] * x_centered,
    "t_m": df["treat"] * m_centered,
})
fit_lin = sm.OLS(df["y_rev"], X_lin).fit(cov_type="HC3")

ctrl_mean = float(df.loc[df["treat"] == 0, "y_rev"].mean())
for name, fit in [("Unadjusted", fit_raw), ("CUPED", fit_cuped), ("Lin-OLS", fit_lin)]:
    est = float(fit.params["treat"])
    se = float(fit.bse["treat"])
    lo, hi = fit.conf_int().loc["treat"]
    pval = float(fit.pvalues["treat"])
    rel = 100.0 * est / ctrl_mean
    print(f"{name:10s} | ATE={est:+.3f} ({rel:+.2f}%) | SE={se:.3f} | 95% CI=[{lo:+.3f}, {hi:+.3f}] | p={pval:.4g}")

var_reduction = 1.0 - (fit_lin.bse["treat"] ** 2) / (fit_raw.bse["treat"] ** 2)
print(f"Effective variance reduction (Lin vs Unadjusted): {100.0 * var_reduction:.1f}%")
```

---

## Example 2: Difference-in-Differences Event Study (Clustered SEs) & Cross-Fitted AIPW

### Part A: Panel DiD with Event-Study Pre-Trend Check and Market-Clustered SEs

**Scenario:** A logistics policy launches simultaneously in 30 of 60 regional markets at month `t = 7` (12 months total). Because adoption is simultaneous across treated markets (no staggered timing), canonical TWFE event-study avoids negative-weight staggered bias. Standard errors are clustered at `market_id`.

```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

rng = np.random.default_rng(123)
n_markets = 60
n_periods = 12
treat_start = 7

market_ids = np.arange(n_markets)
treated_markets = set(market_ids[:30])
market_fe = rng.normal(100.0, 15.0, size=n_markets)
time_fe = np.linspace(0.0, 8.0, n_periods) + rng.normal(0.0, 1.0, size=n_periods)

rows = []
for m in market_ids:
    is_trt = int(m in treated_markets)
    # AR(1) serial correlation within market (makes clustered SEs essential)
    ar_err = 0.0
    for t in range(1, n_periods + 1):
        ar_err = 0.65 * ar_err + rng.normal(0.0, 2.5)
        rel_t = t - treat_start
        # Dynamic true effect ramps up after launch
        effect = (4.0 + 0.5 * rel_t) if (is_trt == 1 and t >= treat_start) else 0.0
        y = market_fe[m] + time_fe[t - 1] + effect + ar_err
        rows.append({
            "market_id": m,
            "period": t,
            "treated": is_trt,
            "post": int(t >= treat_start),
            "rel_time": rel_t,
            "y": y,
        })

panel = pd.DataFrame(rows)

# 1. Canonical 2x2 DiD with two-way FE and market-clustered SEs
did_fit = smf.ols("y ~ treated:post + C(market_id) + C(period)", data=panel).fit(
    cov_type="cluster",
    cov_kwds={"groups": panel["market_id"]},
)
att = float(did_fit.params["treated:post"])
att_se = float(did_fit.bse["treated:post"])
att_lo, att_hi = did_fit.conf_int().loc["treated:post"]
print(f"DiD ATT: {att:+.3f} (Clustered SE={att_se:.3f}, 95% CI=[{att_lo:+.3f}, {att_hi:+.3f}])")

# 2. Event-study specification (omit k = -1 as reference period)
rel_levels = sorted(k for k in panel["rel_time"].unique() if k != -1)
for k in rel_levels:
    col = f"ev_{'m' if k < 0 else 'p'}{abs(k)}"
    panel[col] = ((panel["treated"] == 1) & (panel["rel_time"] == k)).astype(float)

ev_cols = [f"ev_{'m' if k < 0 else 'p'}{abs(k)}" for k in rel_levels]
formula = "y ~ " + " + ".join(ev_cols) + " + C(market_id) + C(period)"
ev_fit = smf.ols(formula, data=panel).fit(
    cov_type="cluster",
    cov_kwds={"groups": panel["market_id"]},
)

# Joint Wald F-test on all pre-treatment leads (k <= -2)
pre_cols = [f"ev_m{abs(k)}" for k in rel_levels if k <= -2]
pre_hypothesis = ", ".join(f"{c} = 0" for c in pre_cols)
pre_wald = ev_fit.wald_test(pre_hypothesis, scalar=True)
print(f"Pre-trend joint Wald test (k <= -2): stat={float(pre_wald.statistic):.3f}, p={float(pre_wald.pvalue):.4f}")

for k, col in zip(rel_levels, ev_cols):
    lo, hi = ev_fit.conf_int().loc[col]
    print(f"  k={k:+2d}: coef={ev_fit.params[col]:+6.2f}, SE={ev_fit.bse[col]:4.2f}, 95% CI=[{lo:+6.2f}, {hi:+6.2f}]")
```

### Part B: Cross-Fitted Doubly Robust AIPW with Overlap, ESS & E-Value Diagnostics

**Scenario:** Observational evaluation of an opt-in coaching program (`T`) on 90-day spending (`Y`), confounded by pre-period activity (`X1`, `X2`).

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(7)
n = 4_000
X = rng.normal(0.0, 1.0, size=(n, 2))
logits = -0.3 + 0.9 * X[:, 0] - 0.6 * X[:, 1]
true_e = 1.0 / (1.0 + np.exp(-logits))
T = rng.binomial(1, true_e)
Y = 50.0 + 3.5 * T + 6.0 * X[:, 0] - 4.0 * X[:, 1] + 2.0 * (X[:, 0] ** 2) + rng.normal(0.0, 5.0, size=n)

# 5-fold cross-fitting for propensity e(X) and outcome models mu0(X), mu1(X)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
e_hat = np.empty(n)
mu0_hat = np.empty(n)
mu1_hat = np.empty(n)

for tr_idx, va_idx in skf.split(X, T):
    prop_model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
    prop_model.fit(X[tr_idx], T[tr_idx])
    e_hat[va_idx] = prop_model.predict_proba(X[va_idx])[:, 1]

    m0 = HistGradientBoostingRegressor(max_depth=4, random_state=7)
    m1 = HistGradientBoostingRegressor(max_depth=4, random_state=7)
    m0.fit(X[tr_idx][T[tr_idx] == 0], Y[tr_idx][T[tr_idx] == 0])
    m1.fit(X[tr_idx][T[tr_idx] == 1], Y[tr_idx][T[tr_idx] == 1])
    mu0_hat[va_idx] = m0.predict(X[va_idx])
    mu1_hat[va_idx] = m1.predict(X[va_idx])

# Overlap & ESS diagnostics before estimating
q_ctrl = np.quantile(e_hat[T == 0], [0.01, 0.05, 0.50, 0.95, 0.99])
q_trt = np.quantile(e_hat[T == 1], [0.01, 0.05, 0.50, 0.95, 0.99])
print("Propensity quantiles (ctrl):", np.round(q_ctrl, 3))
print("Propensity quantiles (trt): ", np.round(q_trt, 3))

# Clip only for numerical stability; if substantial mass lies outside [0.05, 0.95], trim & report ATO/overlap estimand
e_clip = np.clip(e_hat, 0.02, 0.98)
w1 = T / e_clip
w0 = (1 - T) / (1 - e_clip)
ess_trt = (w1[T == 1].sum() ** 2) / (w1[T == 1] ** 2).sum()
ess_ctrl = (w0[T == 0].sum() ** 2) / (w0[T == 0] ** 2).sum()
print(f"ESS treated: {ess_trt:.1f}/{T.sum()} | ESS control: {ess_ctrl:.1f}/{(1 - T).sum()}")

# AIPW influence function & SE
psi = (mu1_hat - mu0_hat) + (T * (Y - mu1_hat) / e_clip) - ((1 - T) * (Y - mu0_hat) / (1 - e_clip))
ate_aipw = float(psi.mean())
se_aipw = float(psi.std(ddof=1) / np.sqrt(n))
ci_lo, ci_hi = ate_aipw - 1.96 * se_aipw, ate_aipw + 1.96 * se_aipw
print(f"Cross-fitted AIPW ATE: {ate_aipw:+.3f} (SE={se_aipw:.3f}, 95% CI=[{ci_lo:+.3f}, {ci_hi:+.3f}])")

# Approximate E-value for continuous outcome (VanderWeele & Ding 2017 conversion)
sd_y = float(Y.std(ddof=1))
d_point = abs(ate_aipw) / sd_y
d_ci_bound = max(0.0, ci_lo / sd_y) if ate_aipw > 0 else max(0.0, -ci_hi / sd_y)
rr_point = float(np.exp(0.91 * d_point))
rr_ci = float(np.exp(0.91 * d_ci_bound))
e_val_point = rr_point + np.sqrt(rr_point * (rr_point - 1.0))
e_val_ci = rr_ci + np.sqrt(rr_ci * (rr_ci - 1.0)) if rr_ci > 1.0 else 1.0
print(f"E-value (point): {e_val_point:.2f} | E-value (95% CI limit): {e_val_ci:.2f}")
```
