# Statistical Test Selection, Distributions, Effect Sizes & Multiplicity

Reference guide for choosing valid estimators and tests, diagnosing probability distributions, calculating exact effect sizes and confidence intervals, sizing power/MDE, and controlling false positives across multiple hypotheses.

---

## 1. Probability Distributions & Goodness-of-Fit Diagnostics

| Distribution | Support & Parameters | Canonical Data-Generating Process | Key Moments & Properties | SciPy 1.14+ API |
|---|---|---|---|---|
| **Normal** $\mathcal{N}(\mu, \sigma^2)$ | $(-\infty, \infty)$; $\mu, \sigma > 0$ | Additive independent shocks; asymptotic sample means (CLT) | Mean $\mu$, Var $\sigma^2$, Skew $0$, Excess Kurtosis $0$ | `stats.norm(loc=mu, scale=sigma)` |
| **Student's $t_\nu$** | $(-\infty, \infty)$; $\nu > 0$ | Sample mean standardized by sample SD; heavier tails than Normal | Mean $0$ ($\nu>1$), Var $\frac{\nu}{\nu-2}$ ($\nu>2$); converges to Normal as $\nu\to\infty$ | `stats.t(df=nu)` |
| **Chi-square** $\chi^2_k$ | $[0, \infty)$; $k \in \mathbb{N}$ | Sum of $k$ squared i.i.d. $\mathcal{N}(0,1)$; deviance & contingency tests | Mean $k$, Var $2k$, right-skewed | `stats.chi2(df=k)` |
| **$F_{d_1, d_2}$** | $[0, \infty)$; $d_1, d_2 > 0$ | Ratio of two scaled $\chi^2$ variables (ANOVA variance ratios) | Mean $\frac{d_2}{d_2-2}$ ($d_2 > 2$) | `stats.f(dfn=d1, dfd=d2)` |
| **Binomial** $\text{Bin}(n, p)$ | $\{0,\dots,n\}$; $p \in [0,1]$ | Count of successes in $n$ independent Bernoulli($p$) trials | Mean $np$, Var $np(1-p)$ | `stats.binom(n=n, p=p)` |
| **Poisson** $\text{Pois}(\lambda)$ | $\{0,1,2,\dots\}$; $\lambda > 0$ | Rare independent events in fixed window | Equidispersion: Mean $=$ Var $= \lambda$ | `stats.poisson(mu=lam)` |
| **Negative Binomial** $\text{NB}(r, p)$ | $\{0,1,2,\dots\}$; $r>0, p\in(0,1]$ | Overdispersed counts (Gamma-Poisson mixture) | Var $= \mu + \alpha \mu^2 > \mu$ (where $\alpha = 1/r$) | `stats.nbinom(n=r, p=p)` |
| **Log-normal** | $(0, \infty)$; $\mu, \sigma > 0$ on log scale | Multiplicative growth (revenue, latency, session duration) | Mean $e^{\mu + \sigma^2/2} > \text{Median } e^\mu$; heavy right tail | `stats.lognorm(s=sigma, scale=np.exp(mu))` |
| **Beta** $\text{Beta}(\alpha, \beta)$ | $[0, 1]$; $\alpha, \beta > 0$ | Proportions, CTRs; conjugate prior/posterior for Binomial | Mean $\frac{\alpha}{\alpha+\beta}$, Var $\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ | `stats.beta(a=alpha, b=beta)` |
| **Exponential** $\text{Exp}(\lambda)$ | $[0, \infty)$; rate $\lambda > 0$ | Memoryless inter-arrival times of a Poisson process | Mean $1/\lambda$, Var $1/\lambda^2$ | `stats.expon(scale=1/lam)` |

### Goodness-of-Fit Diagnostics (and Their Traps)

- **Visual first:** Always inspect Q-Q plots (`sm.qqplot(x, line="45", fit=True)`), ECDF overlays, and empirical skewness/excess kurtosis before running formal GOF tests.
- **Shapiro-Wilk (`stats.shapiro(x)`):** Powerful for small-to-moderate $n$ ($n \le 2000$), but practically useless as a gate for $t$-tests at large $n$ (SciPy warns for $n > 5000$, and trivial non-normality produces $p < 10^{-6}$ even when the CLT makes Welch's $t$ highly accurate).
- **Lilliefors & Anderson-Darling:** Never run standard `stats.kstest(x, "norm", args=(x.mean(), x.std()))` with sample-estimated parameters—its $p$-values are conservatively biased. Use `statsmodels.stats.diagnostic.lilliefors(x, dist="norm")` or `stats.anderson(x, dist="norm")`.
- **Discrete counts:** Check the dispersion ratio $s^2 / \bar{x}$ (or GLM Pearson $\chi^2 / \text{df}$). Values $\gg 1$ falsify Poisson and point toward Negative Binomial or zero-inflated models.

---

## 2. Robust vs. Non-Robust Descriptives & CLT Failure Modes

| Property | Non-Robust | Robust Alternative | Breakdown Point | Use When |
|---|---|---|---|---|
| **Location** | Sample mean $\bar{x}$ | Median; 10% trimmed mean (`stats.trim_mean(x, 0.1)`) | Mean: $0\%$; Median: $50\%$; 10% trim: $10\%$ | Report **both** mean (needed for total revenue/cost additivity) and median/trimmed mean (typical user) |
| **Scale** | Sample SD $s$ | IQR ($Q_3 - Q_1$); MAD (`stats.median_abs_deviation(x, scale="normal")`) | SD: $0\%$; IQR: $25\%$; MAD: $50\%$ | Heavy tails, whale outliers, contaminated logs |

### Sampling Theory & Central Limit Theorem (CLT) Failure Modes

For i.i.d. draws with finite mean $\mu$ and finite variance $\sigma^2 < \infty$, $\text{SE}(\bar{x}) = \sigma / \sqrt{n}$ and $\sqrt{n}(\bar{x} - \mu)/\sigma \xrightarrow{d} \mathcal{N}(0, 1)$. The classic "$n \ge 30$" heuristic fails in three common production settings:
1. **Extreme skewness / heavy tails (e.g., revenue, power-law spend):** Berry-Esseen bounds depend on $\mathbb{E}[|X - \mu|^3] / \sigma^3$. When skewness $\gamma_1 > 5$ (or variance is near-infinite / Pareto $\alpha \le 2$), $n$ may need to exceed $10{,}000+$ before $\bar{x}$ is approximately symmetric. Diagnose by comparing Welch $t$-CI against BCa bootstrap CI.
2. **Clustered / dependent observations:** If $G$ users each generate $m$ correlated events with intra-cluster correlation $\rho$, the true variance of the event-level mean is inflated by the **design effect**:
   $$\text{DEFF} = 1 + (m - 1)\rho, \qquad n_{\text{eff}} = \frac{Gm}{1 + (m - 1)\rho}$$
   Ignoring clustering produces falsely tiny SEs and severe Type I error inflation (often $> 30\%$ at nominal $\alpha = 0.05$). Fix by aggregating to the cluster unit or using cluster-robust SEs / cluster bootstrap.
3. **Ratio metrics** (e.g., click-through rate per impression when randomized by user, $\hat{R} = \sum Y_i / \sum X_i$): Both numerator and denominator are random at the user level. Compute variance via the **delta method**:
   $$\widehat{\text{Var}}(\hat{R}) \approx \frac{1}{n \bar{X}^2}\left(s_Y^2 - 2\hat{R}\, s_{XY} + \hat{R}^2 s_X^2\right)$$
   or via user-level cluster bootstrap.

---

## 3. Comprehensive Hypothesis Test Selection Matrix

| Data Type | Design | Parametric Test | Non-Parametric / Exact Alternative | Core Assumptions & Pitfalls |
|---|---|---|---|---|
| Continuous | 1 sample vs. $\mu_0$ | One-sample $t$-test (`stats.ttest_1samp`) | Wilcoxon signed-rank (`stats.wilcoxon(x - mu0)`) or sign test | $t$-test needs CLT for $\bar{x}$; Wilcoxon assumes symmetric distribution around pseudo-median |
| Continuous | 2 independent groups | **Welch's $t$-test** (`stats.ttest_ind(..., equal_var=False)`) | **Mann-Whitney $U$** (`stats.mannwhitneyu`), **Permutation test** (`stats.permutation_test`) | Always default to Welch over Student's $t$ (negligible power loss under equal variances; protects Type I error under unequal variances/sample sizes). Mann-Whitney tests stochastic dominance $P(X > Y) + \frac{1}{2}P(X=Y) = 0.5$, **not** equality of medians unless shapes match |
| Continuous | 2 paired groups | Paired $t$-test (`stats.ttest_rel`) | Wilcoxon signed-rank (`stats.wilcoxon(x, y)`) | Check normality/symmetry of **paired differences** $d_i = x_i - y_i$, not marginal distributions |
| Continuous | $k \ge 3$ independent groups | **Welch's ANOVA** (`anova_oneway(..., use_var="unequal")`); classic `stats.f_oneway` only if homoscedastic | **Kruskal-Wallis** (`stats.kruskal`) | Follow significant omnibus test with adjusted pairwise comparisons (Games-Howell / pairwise Welch + Holm) |
| Binary | 1 proportion vs. $p_0$ | Exact binomial (`stats.binomtest(k, n, p0)`) | Exact binomial is already exact | Prefer `binomtest` over normal $z$-approximation for small $n$ or extreme $p_0$ |
| Binary | 2 independent proportions | Two-proportion $z$-test (`proportions_ztest`) or $\chi^2$ (`chi2_contingency(..., correction=False)`) | **Fisher's exact** (`stats.fisher_exact`) when any expected cell $< 5$ | Yates continuity correction (`correction=True`) is overly conservative for large $n$ |
| Categorical | $R \times C$ independence | Pearson $\chi^2$ (`stats.chi2_contingency(table, correction=False)`) | Monte Carlo exact / Fisher-Freeman-Halton | Require $\ge 80\%$ of expected counts $\ge 5$ and none $< 1$ |
| Binary | Paired before/after ($2 \times 2$) | McNemar's test (`statsmodels.stats.contingency_tables.mcnemar`) | Exact McNemar (`exact=True` when discordant pairs $b + c < 25$) | Never use Pearson $\chi^2$ on paired binary observations |

---

## 4. Confidence Interval Formulas

### Proportions (1-Sample & 2-Sample)
- **Wald (avoid near boundaries or small $n$):** $\hat{p} \pm z_{1-\alpha/2}\sqrt{\hat{p}(1-\hat{p})/n}$. Severe undercoverage when $np < 10$ or $n(1-p) < 10$, and collapses to $[0, 0]$ when $k = 0$.
- **Wilson score (recommended default):**
  $$\frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
  API: `proportion_confint(k, n, alpha=0.05, method="wilson")`.
- **Agresti-Coull (simple approximate score):** Add $z^2/2 \approx 2$ successes and $z^2/2 \approx 2$ failures ($\tilde{n} = n + z^2$, $\tilde{p} = (k + z^2/2)/\tilde{n}$), then apply Wald to $(\tilde{p}, \tilde{n})$. API: `method="agresti_coull"`.
- **Two-proportion difference (Newcombe-Wilson hybrid score):** Combines the individual Wilson intervals $(l_1, u_1)$ and $(l_2, u_2)$:
  $$\left[(\hat{p}_1 - \hat{p}_2) - \sqrt{(\hat{p}_1 - l_1)^2 + (u_2 - \hat{p}_2)^2},\; (\hat{p}_1 - \hat{p}_2) + \sqrt{(u_1 - \hat{p}_1)^2 + (\hat{p}_2 - l_2)^2}\right]$$
  API: `confint_proportions_2indep(k1, n1, k2, n2, method="newcomb", compare="diff")`.

### Means & Bootstrap Resampling
- **Welch $t$-interval:** $(\bar{x}_1 - \bar{x}_2) \pm t_{1-\alpha/2,\nu}\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}$, with Welch-Satterthwaite degrees of freedom:
  $$\nu = \frac{(s_1^2/n_1 + s_2^2/n_2)^2}{\frac{(s_1^2/n_1)^2}{n_1 - 1} + \frac{(s_2^2/n_2)^2}{n_2 - 1}}$$
- **Bootstrap Percentile vs. BCa:** Percentile CIs take empirical quantiles $(\hat{\theta}^*_{\alpha/2}, \hat{\theta}^*_{1-\alpha/2})$ of $B$ resamples but remain first-order inaccurate under skewness or bias. **BCa (Bias-Corrected and Accelerated)** adjusts quantile indices using bias factor $\hat{z}_0$ and jackknife acceleration $\hat{a}$, achieving second-order accuracy (`stats.bootstrap(..., method="BCa", n_resamples=9999)`). Fall back to `"percentile"` if jackknife acceleration hits a degenerate constant sample.

---

## 5. Effect Size Formulas & Interpretation

Never report a test statistic or $p$-value without both the **raw (unstandardized) effect** in business/physical units and an appropriate **standardized effect size**.

| Metric | Formula | Domain / Use Case |
|---|---|---|
| **Cohen's $d$** | $d = \frac{\bar{x}_1 - \bar{x}_2}{s_p},\quad s_p = \sqrt{\frac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1+n_2-2}}$ | Standardized mean difference (slight upward bias for $n < 20$) |
| **Hedges' $g$** | $g = d \cdot J(df),\quad J(df) \approx 1 - \frac{3}{4(n_1 + n_2) - 9}$ | Bias-corrected standardized mean difference (preferred default over Cohen's $d$) |
| **Glass's $\Delta$** | $\Delta = \frac{\bar{x}_{\text{treat}} - \bar{x}_{\text{ctrl}}}{s_{\text{ctrl}}}$ | Preferred when treatment alters variance substantially |
| **Cliff's $\delta$** | $\delta = P(X > Y) - P(X < Y) = \frac{2 U_1}{n_1 n_2} - 1 \in [-1, 1]$ | Non-parametric stochastic dominance paired with Mann-Whitney $U$; invariant to monotone transforms |
| **Risk Difference / RR / OR** | $\text{RD} = p_1 - p_2$, $\text{RR} = \frac{p_1}{p_2}$, $\text{OR} = \frac{p_1/(1-p_1)}{p_2/(1-p_2)}$ | Binary outcomes; note $\text{OR} \approx \text{RR}$ only when baseline $p_2 < 0.10$ (never call OR a "relative risk" for common events) |
| **Cramér's $V$** | $V = \sqrt{\frac{\chi^2}{N \cdot \min(R-1, C-1)}}$ | Association strength in $R \times C$ contingency tables ($0$ = independent, $1$ = perfect association) |
| **Partial $\eta^2$** | $\eta_p^2 = \frac{SS_{\text{effect}}}{SS_{\text{effect}} + SS_{\text{error}}}$ | Variance proportion in ANOVA/linear models (report alongside $\omega^2$ for smaller $n$, since $\eta_p^2$ is slightly upwardly biased) |
| **$R^2$ / Adjusted $R^2$** | $R^2_{\text{adj}} = 1 - (1 - R^2)\frac{n - 1}{n - p - 1}$ | Explained variance in OLS; adjusted $R^2$ penalizes added predictors |

> **Threshold caution:** Generic benchmarks (e.g., Cohen's $d = 0.2 / 0.5 / 0.8$) are only rough fallbacks when domain context is absent. Always anchor practical significance to domain economics, safety margins, or cost-benefit thresholds.

---

## 6. Statistical Power & Minimum Detectable Effect (MDE)

For a two-sided two-sample comparison with equal allocation ($n$ per arm), significance $\alpha$, and power $1 - \beta$:
$$n_{\text{per arm}} \approx \frac{2 (z_{1-\alpha/2} + z_{1-\beta})^2 \sigma^2}{\Delta^2}, \qquad \text{MDE} \approx (z_{1-\alpha/2} + z_{1-\beta})\sqrt{\frac{2\sigma^2}{n}}$$
For $\alpha = 0.05$ and $80\%$ power, $(z_{0.975} + z_{0.80})^2 \approx (1.96 + 0.84)^2 \approx 7.84$, yielding the quick sanity check $n_{\text{per arm}} \approx 16 \sigma^2 / \Delta^2$.

- **Verified statsmodels APIs:**
  - Continuous means: `TTestIndPower().solve_power(effect_size=delta/sd, alpha=0.05, power=0.80, ratio=1.0)`
  - Proportions: `h = proportion_effectsize(p_treat, p_ctrl)` then `NormalIndPower().solve_power(effect_size=h, alpha=0.05, power=0.80, ratio=1.0)`
- **Post-hoc power warning:** Do **not** compute "observed power" by plugging the sample point estimate $\hat{\Delta}$ back into power formulas—observed power is a redundant 1-to-1 function of the observed $p$-value. Instead, inspect the **95% confidence interval** to see which effect sizes remain plausible, or compute power against the **pre-specified MDE**.

---

## 7. Multiple Testing Corrections

Testing $m$ independent true nulls at level $\alpha$ yields Family-Wise Error Rate $\text{FWER} = 1 - (1 - \alpha)^m$ (at $m = 15, \alpha = 0.05$, $\text{FWER} = 53.7\%$).

| Method | Controls | Procedure (for sorted $p_{(1)} \le \dots \le p_{(m)}$) | Trade-Off & When to Use |
|---|---|---|---|
| **Bonferroni** | FWER (any dependence) | Adjust $p_i^{\text{adj}} = \min(1, m \cdot p_i)$; reject if $p_i \le \alpha / m$ | Simplest, valid under arbitrary correlation, but lowest power |
| **Holm-Bonferroni** | FWER (any dependence) | Step-down: reject $p_{(i)}$ while $p_{(k)} \le \frac{\alpha}{m - k + 1}$ for all $k \le i$; $p_{(i)}^{\text{adj}} = \max_{k \le i}\min(1, (m-k+1)p_{(k)})$ | **Strictly dominates Bonferroni** (same FWER guarantee, higher power); default for confirmatory families / primary launch metrics |
| **Benjamini-Hochberg (BH)** | FDR $= \mathbb{E}[V / \max(R, 1)]$ (independent or PRDS) | Step-up: find largest $k$ with $p_{(k)} \le \frac{k}{m} q$; reject $1 \dots k$ | Much higher power for $m \ge 10$ exploratory tests (feature screens, segment scans, gene/metric panels) |
| **Benjamini-Yekutieli (BY)** | FDR (arbitrary dependence) | Replace $q$ with $q / \sum_{j=1}^m \frac{1}{j}$ in BH | Conservative; use when test statistics have strong negative or arbitrary dependence (`method="fdr_by"`) |

**APIs:** `statsmodels.stats.multitest.multipletests(pvals, alpha=0.05, method="holm" | "fdr_bh" | "fdr_by" | "bonferroni")` or `scipy.stats.false_discovery_control(pvals, method="bh" | "by")`.
