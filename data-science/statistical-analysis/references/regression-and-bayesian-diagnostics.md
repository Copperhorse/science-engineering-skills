# Regression Diagnostics, GLMs & Bayesian Inference Comparison

Reference guide for verifying OLS and GLM assumptions, selecting heteroscedasticity- and cluster-robust standard errors, diagnosing overdispersion in count models, and conducting transparent conjugate Bayesian analysis alongside frequentist inference.

---

## 1. OLS Assumptions & Diagnostic Checklist

Standard OLS ($\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$) requires distinct assumptions for unbiasedness vs. valid standard errors:

| Assumption | Required For | Diagnostic Check (statsmodels 0.14+) | Remediation When Violated |
|---|---|---|---|
| **Linearity in parameters & correct specification** | Unbiased $\hat{\boldsymbol{\beta}}$ | Residuals vs. fitted plot, partial residual plots, Ramsey RESET (`linear_reset(res, power=3)`) | Add nonlinear splines/polynomials, interactions, or log-transform strictly positive skewed $Y$ |
| **Exogeneity** $\mathbb{E}[\varepsilon \mid X] = 0$ | Causal / unbiased $\hat{\boldsymbol{\beta}}$ | Domain DAG, omitted variable check (cannot be proven from residuals alone) | Include confounders or hand off to `experimental-design-and-causal-inference` |
| **Homoscedasticity** $\text{Var}(\varepsilon_i \mid X) = \sigma^2$ | Valid classical SEs & $t$-tests | Residual vs. fitted fan pattern; Breusch-Pagan `het_breuschpagan(res.resid, res.model.exog)` | **Default to `cov_type="HC3"`**; never rely on classical OLS SEs without verification |
| **Independence of errors** $\text{Cov}(\varepsilon_i, \varepsilon_j) = 0$ | Valid SEs | Cluster structure audit (multiple rows per user/store/day); Ljung-Box `acorr_ljungbox(res.resid)` for time order | Use `cov_type="cluster", cov_kwds={"groups": groups}` (for $G \ge 30$ clusters), cluster bootstrap ($G < 30$), or HAC (`cov_type="HAC"`) for time series |
| **No severe multicollinearity** | Stable $\hat{\boldsymbol{\beta}}$ & interpretable SEs | `variance_inflation_factor(exog, j)` (include intercept in `exog`!). Flag VIF $> 5$, severe $> 10$; condition number $> 30$ | Drop redundant collinear features, combine into indices, center interaction terms, or use Ridge (if prediction, not inference, is the goal) |
| **No dominating influential points** | Robustness of $\hat{\boldsymbol{\beta}}$ | `res.get_influence().cooks_distance` (flag $D_i > 4/n$), high leverage $h_{ii} > 2(p+1)/n$ | Audit for data-entry bugs; report sensitivity with and without influential points, or use Huber/M-estimation (`sm.RLM`) |
| **Residual normality** | Exact finite-sample $t/F$ tests | Q-Q plot of studentized residuals | For large $n$ and finite variance, CLT makes HC3 inference asymptotically valid even for non-normal residuals; for small $n$ + heavy tails, bootstrap residuals/pairs |

### Why `HC3` Is the Default Robust Covariance Estimator

Sandwich estimators adjust $\widehat{\text{Var}}(\hat{\boldsymbol{\beta}}) = (\mathbf{X}^\top \mathbf{X})^{-1}\left(\sum_{i=1}^n w_i e_i^2 \mathbf{x}_i \mathbf{x}_i^\top\right)(\mathbf{X}^\top \mathbf{X})^{-1}$:
- `HC0`: $w_i = 1$ (underestimates variance in finite samples, especially with high-leverage observations).
- `HC1`: $w_i = \frac{n}{n-p}$ (degrees-of-freedom scaling, Stata default, still vulnerable to high leverage).
- **`HC3` (recommended default):** $w_i = \frac{1}{(1 - h_{ii})^2}$, where $h_{ii}$ is the $i$-th diagonal of the hat matrix $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top$. Down-weights leverage distortion and maintains accurate coverage even at moderate $n$ (Long & Ervin, 2000).

```python
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
import numpy as np

# Fit OLS with HC3 robust SEs
model = smf.ols("revenue ~ treat + pre_spend + C(segment)", data=df)
res = model.fit(cov_type="HC3")

# Breusch-Pagan test for heteroscedasticity
lm_stat, lm_pval, f_stat, f_pval = het_breuschpagan(res.resid, res.model.exog)

# VIF audit (exog includes the intercept column automatically from smf.ols)
exog = res.model.exog
vifs = {
    name: float(variance_inflation_factor(exog, i))
    for i, name in enumerate(res.model.exog_names)
    if name != "Intercept"
}

# Influence audit (Cook's distance)
cooks_d, _ = res.get_influence().cooks_distance
n_influential = int(np.sum(cooks_d > 4.0 / len(df)))
```

---

## 2. Generalized Linear Models (GLMs): Logistic, Poisson & Negative Binomial

| Outcome Type | GLM Family & Canonical Link | Interpretation of $\exp(\hat{\beta}_j)$ | Key Failure Mode & Diagnostic |
|---|---|---|---|
| Binary ($0/1$) | `sm.families.Binomial()` (logit) | **Odds Ratio (OR)** per 1-unit increase in $x_j$ | **Complete/quasi-complete separation** (huge coefficients & SEs -> inspect cross-tabs, use Firth/penalized logit); never interpret OR as Relative Risk when baseline rate $> 10\%$; compute marginal effects via `res.get_margeff().summary()` (using `smf.logit`) |
| Counts ($0, 1, 2, \dots$) with $\text{Var}(Y) \approx \mathbb{E}[Y]$ | `sm.families.Poisson()` (log) | **Incidence Rate Ratio (IRR)**; include `offset=np.log(exposure)` when observation windows vary | **Overdispersion:** compute dispersion $\hat{\phi} = \text{Pearson } \chi^2 / \text{df}_{\text{resid}}$. If $\hat{\phi} > 1.5$, Poisson SEs are severely underestimated |
| Overdispersed counts ($\text{Var}(Y) > \mathbb{E}[Y]$) | `sm.NegativeBinomial(y, X)` (MLE estimating $\alpha$) or `smf.negativebinomial(...)` | **Incidence Rate Ratio (IRR)** with quadratic variance $\mu + \alpha \mu^2$ | Note: `sm.GLM(..., family=sm.families.NegativeBinomial(alpha=a))` fixes `alpha` rather than estimating it—prefer `sm.NegativeBinomial` / `smf.negativebinomial` so $\alpha$ is estimated jointly via MLE; check for **excess zeros** (zero-inflated NegBin if zero rate greatly exceeds NB prediction) |
| Strictly positive right-skewed continuous (e.g., spend $> 0$, latency) | `sm.families.Gamma(link=sm.families.links.Log())` | Multiplicative ratio on **mean** $E[Y \mid X]$ without log-retransformation bias | Unlike OLS on $\log(Y)$ (which models geometric mean / median and requires Duan smearing to recover $\mathbb{E}[Y]$), Gamma-log GLM directly targets $\mathbb{E}[Y \mid X]$ |

### Diagnosing Poisson Overdispersion in statsmodels

```python
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

pois = smf.glm(
    "order_count ~ treat + pre_orders",
    data=df,
    family=sm.families.Poisson(),
    offset=np.log(df["exposure_days"]),
).fit()

dispersion = pois.pearson_chi2 / pois.df_resid
if dispersion > 1.5:
    # Estimate dispersion parameter alpha via Negative Binomial MLE
    nb = smf.negativebinomial(
        "order_count ~ treat + pre_orders",
        data=df,
        offset=np.log(df["exposure_days"]),
    ).fit(disp=False)
```

---

## 3. Bayesian Inference: Conjugate Models, Credible Intervals & Prior Sensitivity

### Frequentist Confidence Interval vs. Bayesian Credible Interval

- **95% Frequentist Confidence Interval:** A procedure guarantee—under repeated sampling from the same data-generating process, 95% of computed intervals will contain the fixed true parameter $\theta$. It is **not** a 95% probability statement about $\theta$ for one realized interval.
- **95% Bayesian Credible Interval (CrI):** Conditional on the data **and the prior**, the posterior probability that $\theta$ lies in $[L, U]$ is $0.95$: $P(L \le \theta \le U \mid \text{data}) = 0.95$. Enables direct decision quantities such as $P(\theta_T - \theta_C > \text{MDE} \mid \text{data})$ and expected loss of shipping.

### Closed-Form Conjugate Families

1. **Beta-Binomial (Conversion / Binary Rates):**
   - Prior: $p \sim \text{Beta}(\alpha_0, \beta_0)$ (prior effective sample size $= \alpha_0 + \beta_0$).
   - Likelihood: $k$ conversions in $n$ independent trials.
   - Posterior: $p \mid k, n \sim \text{Beta}(\alpha_0 + k,\; \beta_0 + n - k)$.
   - Posterior mean: $\frac{\alpha_0 + k}{\alpha_0 + \beta_0 + n}$ (shrinks empirical rate toward prior mean).
2. **Normal-Normal (Known or Large-$n$ Approximate Variance $\sigma^2$):**
   - Prior: $\mu \sim \mathcal{N}(\mu_0, \tau_0^2)$.
   - Data: sample mean $\bar{x}$ with sampling variance $v = \sigma^2 / n$.
   - Posterior: $\mu \mid \bar{x} \sim \mathcal{N}(\mu_n, \tau_n^2)$ with precision-weighted updating:
     $$\frac{1}{\tau_n^2} = \frac{1}{\tau_0^2} + \frac{1}{v}, \qquad \mu_n = \tau_n^2 \left(\frac{\mu_0}{\tau_0^2} + \frac{\bar{x}}{v}\right)$$

### Mandatory Prior Sensitivity & ROPE Check

Never report a Bayesian decision using a single unexamined prior. Compare at least three priors:
1. **Weakly informative / reference:** e.g., $\text{Beta}(1, 1)$ (Uniform) or Jeffreys $\text{Beta}(0.5, 0.5)$.
2. **Domain historical baseline:** e.g., centered at historical baseline conversion rate $p_0$ with modest strength (e.g., $\alpha_0 + \beta_0 = 50$ or $100$).
3. **Skeptical (shrinkage toward zero lift):** Same prior applied identically to both arms with stronger concentration around $p_0$ (acts as built-in regularization against noisy early winners).

Pair the posterior with a **ROPE (Region of Practical Equivalence)** $[-\delta_{\text{min}}, +\delta_{\text{min}}]$:
- Report $P(\Delta > \delta_{\text{min}} \mid \text{data})$, $P(|\Delta| \le \delta_{\text{min}} \mid \text{data})$, and **expected loss** $\mathbb{E}[\max(0, \theta_C - \theta_T) \mid \text{data}]$.
- If the decision flips between the weakly informative and skeptical priors, the data are not yet decisive—collect more samples rather than cherry-picking a favorable prior.

```python
import numpy as np
from scipy import stats

def beta_binomial_sensitivity(
    k_t: int, n_t: int, k_c: int, n_c: int, rope: float = 0.002, seed: int = 42
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    p_hist = (k_t + k_c) / (n_t + n_c)
    priors = {
        "uniform_beta_1_1": (1.0, 1.0),
        "jeffreys_beta_0.5_0.5": (0.5, 0.5),
        "skeptical_ess_200": (200.0 * p_hist, 200.0 * (1.0 - p_hist)),
    }
    out: dict[str, dict[str, float]] = {}
    for name, (a0, b0) in priors.items():
        s_t = stats.beta(a0 + k_t, b0 + n_t - k_t).rvs(100_000, random_state=rng)
        s_c = stats.beta(a0 + k_c, b0 + n_c - k_c).rvs(100_000, random_state=rng)
        diff = s_t - s_c
        lo, hi = np.quantile(diff, [0.025, 0.975])
        out[name] = {
            "mean_diff": float(np.mean(diff)),
            "cri95_low": float(lo),
            "cri95_high": float(hi),
            "prob_gt_zero": float(np.mean(diff > 0.0)),
            "prob_gt_rope": float(np.mean(diff > rope)),
            "expected_loss_ship_treat": float(np.mean(np.maximum(0.0, s_c - s_t))),
        }
    return out
```
