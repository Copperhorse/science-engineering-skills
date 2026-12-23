# A/B Testing & Experimental Design Engineering Reference

Detailed mathematical formulations, diagnostic thresholds, and engineering patterns for randomized controlled experiments and online A/B testing.

---

## 1. Unit of Randomization vs. Unit of Analysis

Always distinguish **randomization unit** (the entity assigned to treatment or control, e.g., `user_id`, `org_id`, `market_id`, `geo_time_block`) from **analysis unit** (the granularity of the metric, e.g., page views, sessions, clicks, orders).

### 1.1 Misaligned Units & Ratio Metrics
If you randomize by `user_id` ($i = 1, \dots, N$) but compute a per-session or per-click metric such as Click-Through Rate ($\text{CTR} = \sum_i Y_i / \sum_i X_i$, where $Y_i$ = clicks for user $i$ and $X_i$ = impressions for user $i$), observations within the same user are positively correlated. Treating impressions as independent grossly underestimates variance and inflates false positives.

**Correct variance via the Delta Method** (for ratio $R = \bar{Y} / \bar{X}$ across $n$ independent randomization units):

$$\widehat{\text{Var}}(R) \approx \frac{1}{n\,\bar{X}^2}\left(s_Y^2 - 2 R\, s_{XY} + R^2 s_X^2\right)$$

where $s_Y^2$, $s_X^2$, and $s_{XY}$ are sample variance/covariance across randomization units. Equivalently, linearize per user as $L_i = \frac{1}{\bar{X}}(Y_i - R X_i)$ and run standard two-sample inference on $L_i$ (or cluster-robust SEs grouped by `user_id`).

### 1.2 Cluster Randomization & Design Effect (DEFF)
When interference or product mechanics force assignment at a cluster level (schools, enterprise accounts, cities), units within cluster $g \in \{1, \dots, G\}$ share intracluster correlation $\rho = \frac{\sigma_b^2}{\sigma_b^2 + \sigma_w^2}$ (ICC).

- **Design Effect (equal cluster size $m$):**
  $$\text{DEFF} = 1 + (m - 1)\rho$$
- **Unequal cluster sizes** (with coefficient of variation $\text{CV}_m = s_m / \bar{m}$):
  $$\text{DEFF} \approx 1 + \left[(1 + \text{CV}_m^2)\bar{m} - 1\right]\rho$$
- **Effective sample size:** $N_{\text{eff}} = N / \text{DEFF}$.
- **Degrees of freedom:** When $G < 50$, normal approximations over-reject; use $t$-distribution with $G - 2$ degrees of freedom (or randomization inference / wild cluster bootstrap).

### 1.3 Network Interference & SUTVA Violations
Standard A/B tests require **SUTVA** (no interference: $Y_i$ depends only on $T_i$, not on $T_{-i}$). Common violations:
- **Two-sided marketplaces** (rideshare, delivery, lodging): Treating half of riders increases demand and depletes driver supply for control riders, biasing the naive difference upward (double-counting).
- **Social networks:** Treating a user changes engagement of untreated friends.
- **Ad auctions & shared budgets:** Treatment bids compete directly against control bids.

**Mitigations:**
1. **Cluster randomization** over disconnected markets/geos or graph-partitioned communities (minimizing cross-cluster edges).
2. **Switchback experiments:** Randomize the entire market across time windows (e.g., 1-hour or 1-day blocks) into Treatment vs. Control. Insert a **burn-in / washout period** at the start of each block if carryover exists (e.g., drivers repositioning across hours), and analyze block-level averages with Newey–West / block-cluster SEs or randomization inference.
3. **Two-stage / ego-cluster randomization:** Vary cluster saturation (e.g., 20% vs. 80% treated) to explicitly estimate both direct and spillover effects.

### 1.4 Novelty & Primacy Effects
- **Novelty effect:** Returning users click a new UI element out of curiosity, inflating short-term lift that decays toward zero.
- **Primacy effect:** Habitual users temporarily underperform when muscle memory is disrupted, masking true long-term gains.
- **Diagnostics:** Plot treatment effect by **days since first exposure** separately for **new users** (immune to primacy/habit disruption) vs. **returning users**. Run experiments for at least 1–2 full weekly cycles, and keep a long-term holdout (e.g., 5% for 4–8 weeks) for major UX or pricing changes.

---

## 2. Power Analysis, Sample Size & MDE

### 2.1 Fixed-Horizon Sample Size Formulas
For a two-sided test at significance $\alpha$ (critical value $z_{1-\alpha/2}$) and power $1-\beta$ ($z_{1-\beta}$), with allocation fraction $p_t \in (0, 1)$ in treatment and $1 - p_t$ in control:

- **Continuous outcome** (baseline variance $\sigma^2$, absolute MDE $\Delta$):
  $$N_{\text{total}} = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2\,\sigma^2}{p_t(1 - p_t)\,\Delta^2}$$
  For a 50/50 split ($p_t = 0.5$), sample size **per arm** is:
  $$n_{\text{arm}} = \frac{2\,(z_{1-\alpha/2} + z_{1-\beta})^2\,\sigma^2}{\Delta^2} \approx \frac{15.7\,\sigma^2}{\Delta^2} \quad (\alpha=0.05,\; 1-\beta=0.80)$$

- **Binary proportion** (baseline $p_0$, treatment $p_1 = p_0 + \Delta$, pooled $\bar{p} = p_t p_1 + (1-p_t)p_0$):
  $$N_{\text{total}} = \frac{\left[z_{1-\alpha/2}\sqrt{\bar{p}(1-\bar{p})\left(\frac{1}{p_t}+\frac{1}{1-p_t}\right)} + z_{1-\beta}\sqrt{\frac{p_1(1-p_1)}{p_t}+\frac{p_0(1-p_0)}{1-p_t}}\right]^2}{\Delta^2}$$

- **Minimum Detectable Effect (MDE)** given fixed total traffic $N_{\text{total}}$:
  $$\text{MDE} = (z_{1-\alpha/2} + z_{1-\beta})\,\sqrt{\frac{\sigma^2}{N_{\text{total}}\,p_t(1-p_t)}}$$

- **Cluster adjustment:** Multiply $N_{\text{total}}$ by $\text{DEFF}$ and verify total clusters $G = N_{\text{total}} / \bar{m}$ gives sufficient degrees of freedom.

### 2.2 `statsmodels.stats.power` Practical Notes
- `TTestIndPower().solve_power(effect_size=delta/sd, alpha=0.05, power=0.80, ratio=1.0, alternative="two-sided")` returns **control group size** $n_0$ (treatment size is `ratio * n0`).
- For binary metrics, convert proportions using `statsmodels.stats.proportion.proportion_effectsize(p1, p0)` (Cohen's $h$) with `NormalIndPower().solve_power(...)`, or use the exact unpooled variance formula above when $p_0$ is very small ($< 0.01$).
- **Heavy-tailed revenue metrics:** Extreme outliers inflate $\sigma^2$ and collapse power. Pre-specify winsorization/capping thresholds (e.g., 99.5th percentile derived from **pre-experiment** data—never post-hoc) or combine with CUPED.

---

## 3. Variance Reduction: CUPED & Lin (2013) Regression Adjustment

### 3.1 CUPED (Controlled-Experiment Using Pre-Experiment Data)
Given a strictly **pre-experiment** covariate $X_i$ (e.g., user's revenue in the 14–28 days prior to assignment), define the adjusted outcome:

$$Y_i^{\text{cuped}} = Y_i - \theta\,(X_i - \bar{X})$$

Because $X$ is determined before randomization, $\mathbb{E}[X \mid T=1] = \mathbb{E}[X \mid T=0]$, so $\mathbb{E}[Y^{\text{cuped}} \mid T=1] - \mathbb{E}[Y^{\text{cuped}} \mid T=0] = \text{ATE}$ remains **unbiased**.

- **Variance-minimizing $\theta$:**
  $$\theta^* = \frac{\text{Cov}(Y, X)}{\text{Var}(X)}$$
  Estimate $\hat{\theta}$ on the **pooled** sample (combining treatment and control without using $T$, or cross-fit/within-arm pooled) to avoid degrees-of-freedom bias.
- **Variance reduction factor:**
  $$\text{Var}(Y^{\text{cuped}}) = \text{Var}(Y)\,(1 - \rho_{XY}^2)$$
  A pre-post correlation $\rho_{XY} = 0.70$ reduces variance by $49\%$, cutting required sample size or experiment duration nearly in half!

### 3.2 Lin (2013) Interacted Regression Adjustment (Preferred Generalization)
When allocation is unequal ($p_t \ne 0.5$) or treatment effects vary with $X$, simple pooled OLS ($Y \sim T + X$) can have slightly miscalibrated asymptotic variance. **Lin (2013)** proves that OLS with centered covariates $\tilde{X}_i = X_i - \bar{X}$ **and** treatment-by-covariate interactions:

$$Y_i = \alpha + \tau T_i + \beta^\top \tilde{X}_i + \gamma^\top (T_i \tilde{X}_i) + \varepsilon_i$$

with heteroskedasticity-robust SEs (`HC2` or `HC3`) is consistent for the ATE and **asymptotically never has larger variance** than the unadjusted difference-in-means, even under misspecification and unequal splits.

### 3.3 Handling Missing Pre-Period Values & Multiple Covariates
- **New users (missing $X_i$):** NEVER drop users without pre-experiment history—that changes the estimand and breaks ITT. Instead, create a binary indicator $M_i = \mathbb{1}[X_i \text{ is missing}]$, impute missing $X_i$ with the overall observed mean (so centered $\tilde{X}_i = 0$ for missing users), center $M_i$, and include both $\tilde{X}_i$ and $\tilde{M}_i$ (plus interactions in Lin's estimator).
- **CUPAC / ML control variates:** When predicting $\hat{Y}_i = f(X_{i,1}, \dots, X_{i,p})$ using gradient boosting or ridge regression on many pre-experiment features, **fit $f$ on historical data or via $K$-fold cross-fitting** (strictly without using $T$) to prevent overfitting leakage into variance estimates.

---

## 4. Randomization Integrity: SRM & Covariate Balance

### 4.1 Sample Ratio Mismatch (SRM)
Test observed assignment counts $(n_0, n_1, \dots, n_{k-1})$ against configured traffic weights $(r_0, r_1, \dots, r_{k-1})$ using Pearson's $\chi^2$ goodness-of-fit test:

$$\chi^2 = \sum_{j=0}^{k-1} \frac{(n_j - N r_j)^2}{N r_j} \sim \chi^2_{k-1}$$

- **Threshold:** Use $\alpha_{\text{SRM}} = 0.001$ (or $0.0001$ in automated platforms monitoring hundreds of experiments) to flag severe bugs without false alarms.
- **Hard Rule:** **Never ship or interpret metrics from an experiment with an unresolved SRM.** Even a 50.5/49.5 mismatch can easily create a 1–5% phantom lift due to missing-not-at-random units.
- **Common SRM root causes (check in order):**
  1. **Post-assignment filtering / trigger mismatch:** Counting only users who reached a downstream screen where treatment has different load latency or crash rate.
  2. **Redirect / telemetry loss:** Treatment redirects to a new page or delays beacon firing before navigation away.
  3. **Bot / crawler / internal traffic asymmetry:** Filtering applied inconsistently across arms, or bots hitting one variant more.
  4. **Hash salt reuse / carryover:** Reusing the same salt as a previous experiment that caused differential churn.
  5. **Browser/OS/app-version bug:** Slice SRM by platform, OS, app version, country, and day to isolate the exact broken segment.

### 4.2 Covariate Balance: SMD, Not Balance $p$-Values
**Why p-value balance tables are an anti-pattern:**
- In a truly randomized experiment, we *already know* the null hypothesis of equal population means is true; any $p < 0.05$ is a Type I error by definition.
- With $N = 10^6$, a trivial, irrelevant difference produces $p < 0.001$; with $N = 50$, a dangerous imbalance produces $p = 0.30$.

**Use Standardized Mean Difference (SMD) and Variance Ratio (VR) instead:**

$$\text{SMD} = \frac{\bar{X}_1 - \bar{X}_0}{\sqrt{\frac{s_1^2 + s_0^2}{2}}}, \qquad \text{VR} = \frac{s_1^2}{s_0^2}$$

- For binary covariates with proportions $p_1, p_0$: $\text{SMD} = \frac{p_1 - p_0}{\sqrt{[p_1(1-p_1) + p_0(1-p_0)]/2}}$.
- **Thresholds:** $|\text{SMD}| < 0.1$ (and ideally $< 0.05$ for large online tests); $\text{VR} \in [0.8, 1.25]$.

---

## 5. Stopping Rules, Peeking & Sequential Testing

### 5.1 Why Peeking Breaks Fixed-Horizon Tests
If you check a fixed-horizon two-sided test ($\alpha = 0.05$) every day for 14–30 days and stop whenever $p < 0.05$, the true family-wise false positive rate rises from **5% to ~20%–30%+** (and approaches 100% as looks $\to \infty$ by the Law of the Iterated Logarithm). Stopping early also induces **Winner's Curse** (severely upward-biased effect estimates).

### 5.2 Valid Stopping Frameworks

| Method | Monitoring Cadence | Alpha Control Mechanism | Sample Size Overhead vs. Fixed Horizon | Best Used When |
|---|---|---|---|---|
| **Fixed Horizon** | Single readout at pre-specified $N$ | Standard $\alpha = 0.05$ | 0% (baseline) | High-discipline product tests where waiting 1–2 weeks is cheap |
| **Group Sequential Testing (GST)** | Pre-planned $K$ interim looks (e.g., 25%, 50%, 75%, 100% of $N$) | $\alpha$-spending function: **O'Brien–Fleming** (very strict early, $\approx 0.048$ at final look) or **Pocock** (constant boundary) | ~2–5% (O'Brien–Fleming) to ~20% (Pocock) | Planned checkpoints with early stopping for strong wins or futility |
| **Always-Valid Inference (mSPRT / Confidence Sequences)** | Continuous / arbitrary peeking at any $t$ | Mixture likelihood ratio / martingale bound ensuring $P(\exists t: p_t^{\text{av}} \le \alpha) \le \alpha$ | ~15–35% larger expected $N$ at MDE (smaller if true effect is huge) | Automated experiment platforms, safety/guardrail monitoring, rapid early-stop ops |

### 5.3 Practical mSPRT Formulation (Normal Approximation)
For standardized difference $Z_n = \hat{\Delta}_n / \hat{\sigma}_n$ with pooled variance estimate $V_n = \hat{\sigma}_n^2$ and mixing variance hyperparameter $\tau^2$ (tuned near the squared expected effect size, e.g., $\text{MDE}^2$):

$$\Lambda_n = \sqrt{\frac{V_n}{V_n + \tau^2}} \exp\left(\frac{\tau^2 \hat{\Delta}_n^2}{2 V_n (V_n + \tau^2)}\right)$$

The **always-valid p-value** is $p_n^{\text{av}} = \min\left(1,\; \inf_{m \le n} \Lambda_m^{-1}\right)$, and the corresponding $(1-\alpha)$ **confidence sequence** radius is:

$$r_n = \sqrt{\frac{V_n (V_n + \tau^2)}{\tau^2}\left[-2\ln\alpha + \ln\left(\frac{V_n + \tau^2}{V_n}\right)\right]}$$

Reject at any time $n$ when $0 \notin [\hat{\Delta}_n - r_n,\; \hat{\Delta}_n + r_n]$ without inflating Type I error.

---

## 6. Metric Hierarchy & Multiple Testing Context

- **One Primary OEC:** Avoid testing 15 success metrics and celebrating whichever crosses $p < 0.05$. If multiple primary metrics or multiple treatment arms ($K > 2$) are tested simultaneously, control FWER (Holm–Bonferroni, Dunnett for multi-arm vs. single control) or FDR (Benjamini–Hochberg); defer detailed multiple-testing computation to `statistical-analysis`.
- **Guardrail metrics:** Tested primarily for **non-inferiority** (e.g., confirm p99 latency increase is $< +20\text{ ms}$ or crash rate increase is $< +0.05\%$), not just absence of statistically significant harm.
- **Minimum duration rule:** Even with sequential testing early-stop triggers, do not ship after 6 hours—keep experiments running across full day-of-week cycles unless an emergency guardrail kill-switch fires.
