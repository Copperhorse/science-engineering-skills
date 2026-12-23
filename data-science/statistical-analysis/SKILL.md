---
name: statistical-analysis
description: Perform rigorous statistical estimation, hypothesis testing, regression modeling, resampling, and Bayesian inference using SciPy 1.14+ and statsmodels 0.14+. Activate for A/B metric comparisons, confidence intervals, effect sizes, multiple-testing corrections, distribution diagnostics, OLS/GLM modeling with robust or cluster-robust SEs, power/MDE checks, or bootstrap/permutation tests. Separates statistical from practical significance and hands off study design/causal identification to experimental-design-and-causal-inference, initial profiling to data-profiling-and-eda, and final methodology audits to scientific-methodology-reviewer.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-science
---

# Statistical Analysis

## Purpose & Scope

Deliver defensible statistical inference grounded in data-generating assumptions, calibrated uncertainty, and practical decision thresholds rather than raw $p$-value fishing. Covers descriptive statistics, distribution diagnostics, CLT validity, confidence and credible intervals, parametric and non-parametric tests, effect sizes, power/MDE checks, multiple-testing control, OLS/GLM regression diagnostics, conjugate Bayesian analysis, and bootstrap/permutation inference.

**Scope boundaries and handoffs:**
- **Upstream profiling (`data-profiling-and-eda`):** Run first when schema, missingness, duplicates, or unit-of-analysis anomalies are unknown.
- **Data contracts (`data-quality-and-validation`):** Hand off to enforce schema, eligibility, or deduplication rules in pipelines.
- **Causal & study design (`experimental-design-and-causal-inference`):** Hand off for pre-experiment randomization architecture, SRM root-cause audits, DAG confounding analysis, DiD, IV, or propensity methods.
- **Temporal forecasting (`time-series-analysis-and-forecasting`):** Hand off when serial dependence, seasonality, or multi-horizon forecasting drives the problem.
- **Methodological gate (`scientific-methodology-reviewer`):** Activate before finalizing high-stakes experiment readouts, causal claims, or published comparisons.

## When to Activate

- Comparing conversion rates, continuous metrics, counts, or skewed revenue across two or more groups.
- Computing confidence intervals (Wilson, Agresti-Coull, Welch $t$, BCa bootstrap) or Bayesian credible intervals with prior sensitivity.
- Selecting and executing parametric vs. non-parametric tests (`ttest_ind`, `mannwhitneyu`, `wilcoxon`, Welch ANOVA, `kruskal`, `chi2_contingency`, `fisher_exact`).
- Quantifying standardized and unstandardized effect sizes, statistical power, or minimum detectable effect (MDE).
- Adjusting $p$-values across families of simultaneous hypotheses (Holm-Bonferroni, Benjamini-Hochberg).
- Fitting explanatory OLS or GLM models (logistic, Poisson, Negative Binomial) with heteroscedasticity-robust (`HC3`) or cluster-robust standard errors.
- Auditing whether a tiny $p$-value reflects genuine practical importance or sample-size inflation.

## Prerequisites & Initial Inspection

Inspect data structure and runtime before running any test:

1. **Unit of analysis & independence:** Identify the randomization/sampling unit (e.g., `user_id`) vs. the observation row (e.g., `session_id`, `order_id`). Multiple rows per user violate i.i.d. assumptions and require user-level aggregation or cluster-robust/cluster-bootstrap SEs.
2. **Scale, distribution & tails:** Inspect both non-robust (`mean`, `std`) and robust (`median`, `IQR`, `MAD`, 10% trimmed mean) summaries plus tail quantiles (`p95`, `p99`, `p99.9`, skewness, zero inflation).
3. **Sample size & missingness:** Check per-group $n$, cluster counts $G$, missing-value rates by group (differential missingness biases comparisons), and expected cell counts for contingency tables.
4. **Pre-specified vs. exploratory hypotheses:** Record the primary estimand, minimum practically meaningful effect (MDE / ROPE), family size $m$ for multiplicity, and whether hypotheses were set before viewing results.
5. **Environment & compute budget:** Verify installed versions (`python -c "import numpy, scipy, statsmodels; print(numpy.__version__, scipy.__version__, statsmodels.__version__)"`) and available CPU/RAM before running large resamples.

## Decision-Making Framework

Select inference methods by estimand, distribution, and dependence structure—not habit. For exact formulas, distribution diagnostics, and full matrices, see [references/statistical-test-selection.md](references/statistical-test-selection.md).

| Scenario / Estimand | Default Method | Interval & Effect Size | Unsuitable When / Alternative |
|---|---|---|---|
| 2 independent continuous groups (mean diff, moderate skew, $n$ sufficient for CLT) | **Welch's $t$-test** (`equal_var=False`); never default to Student's $t$ | Welch $t$-CI; **Hedges' $g$** (or Glass's $\Delta$ if control SD is reference) | Extreme heavy tails/outliers or tiny $n$ -> **BCa bootstrap CI** + **permutation test** on mean/trimmed mean |
| 2 independent skewed/ordinal groups (stochastic dominance) | **Mann-Whitney $U$** (rank-sum) | Bootstrap CI on $\delta$; **Cliff's $\delta$** or Vargha-Delaney $A$ | Do **not** report as a median shift unless distributions have identical shape; for mean revenue use BCa bootstrap |
| 2 paired/repeated continuous measures | **Paired $t$-test** on differences $d_i$ | $t$-CI on $\bar{d}$; paired Cohen's $d_z$ | Skewed differences -> **Wilcoxon signed-rank** (tests pseudo-median symmetry) or paired bootstrap |
| $k \ge 3$ independent continuous groups | **Welch's ANOVA** (`anova_oneway(..., use_var="unequal")`) | Partial $\eta^2$ (OLS) + pairwise Welch tests with Holm/Games-Howell | Heavy skew/ordinal -> **Kruskal-Wallis** + Dunn/pairwise Mann-Whitney with Holm adjustment |
| Binary proportions (1 or 2 groups) | Two-proportion $z$-test or **Fisher's exact** (if any expected count $< 5$) | **Wilson** / **Agresti-Coull** (1-sample), **Newcombe-Wilson** (diff); RD, RR, OR | Never use Wald CIs near $p \in \{0, 1\}$ or small $n$ (undercoverage and out-of-bounds limits) |
| $R \times C$ contingency table | **Pearson $\chi^2$** (`correction=False` for $R \times C > 2 \times 2$; check expected $\ge 5$) | **Cramér's $V$** (bias-corrected) | Sparse counts (expected $< 5$ in $>20\%$ cells or any $< 1$) -> Fisher-Freeman-Halton / Monte Carlo exact |
| Clustered / repeated user rows | Aggregate to cluster unit **or** OLS/GLM with `cov_type="cluster"` | Cluster-robust CI or **cluster bootstrap** resampling clusters | Row-level tests underestimate SE by $\sqrt{1 + (m-1)\rho}$ (design effect) |
| Linear / count / binary covariate adjustment | **OLS + HC3**; **Logistic GLM**; **NegBin** when $\text{Var}(Y) > \mathbb{E}[Y]$ | $R^2$/adj-$R^2$, OR, IRR, average marginal effects | Unadjusted OLS SEs fail under heteroscedasticity; Poisson fails under overdispersion |
| Sequential / prior-informed decision | **Conjugate Beta-Binomial** / Normal-Normal | 95% **credible interval**, $P(\Delta > \text{ROPE} \mid \text{data})$ | Always run prior sensitivity (weak vs. skeptical vs. informative priors) |

## Step-by-Step Workflow

1. **Frame the estimand and practical threshold:** Define the exact parameter (difference in means, trimmed means, proportions, log-odds, or Cliff's $\delta$) and the smallest effect worth acting on before computing $p$-values.
2. **Inspect distributions and dependence:** Compute mean/SD alongside median/IQR/MAD, inspect Q-Q / tail quantiles, and verify whether rows are independent or clustered by entity/time.
3. **Choose primary estimator and test:** Follow the decision table above. If rows are clustered, aggregate to the randomization unit (or use cluster-robust SEs / cluster bootstrap). For proportions, use Wilson/Newcombe intervals.
4. **Check power and MDE:** Before interpreting a null result ($p \ge \alpha$), verify whether the sample had $\ge 80\%$ power to detect the practical MDE; an underpowered null is inconclusive ("absence of evidence $\neq$ evidence of absence").
5. **Compute point estimate, CI, effect size, and $p$-value:** Always report all four together. For heavy tails, cross-check asymptotic CIs against BCa bootstrap (`n_resamples >= 9999`) or permutation tests.
6. **Apply multiple-testing control:** Group all simultaneous tests into explicit families. Use **Holm-Bonferroni** when controlling Family-Wise Error Rate (FWER, e.g., primary launch guardrails) and **Benjamini-Hochberg** when controlling False Discovery Rate (FDR, e.g., exploratory screening of $m \ge 10$ metrics).
7. **Run model and assumption diagnostics:** For OLS/GLM check residual plots, Breusch-Pagan heteroscedasticity, VIF ($< 5$ target, $> 10$ severe), leverage/Cook's $D$, and dispersion ($\chi^2/\text{df} \approx 1$ for Poisson). See [references/regression-and-bayesian-diagnostics.md](references/regression-and-bayesian-diagnostics.md).
8. **Evaluate practical vs. statistical significance:** Compare the 95% CI against the practical MDE/ROPE. Reject the temptation to ship or claim impact from a statistically significant but operationally negligible effect.

**Non-negotiable $p$-value guardrails:**
- A $p$-value is $P(\text{data at least as extreme} \mid H_0)$—**never** $P(H_0 \text{ is true} \mid \text{data})$ and **never** $1 - P(\text{treatment wins})$.
- A $p$-value is **not** an effect size; with $n = 500{,}000$, a practically worthless $+0.05\%$ lift yields $p < 0.001$.
- $p > 0.05$ is **not** proof of "no effect"; check the 95% CI bounds and power at the practical MDE.
- Always pair every $p$-value with the raw difference in domain units, a 95% CI (or Bayesian CrI), and a standardized effect size.

## Technical Implementation

Verified for **NumPy 2.x**, **SciPy 1.14+**, and **statsmodels 0.14+**. For a complete end-to-end executable script, see [examples/scipy-statsmodels-analysis.md](examples/scipy-statsmodels-analysis.md).

```python
import numpy as np
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
    proportion_effectsize,
)

rng = np.random.default_rng(42)

# 1. Welch's t-test (default) + Welch CI + Hedges' g
res_t = stats.ttest_ind(treat, ctrl, equal_var=False, alternative="two-sided")
ci_t = res_t.confidence_interval(confidence_level=0.95)
n1, n2 = len(treat), len(ctrl)
s_pool = np.sqrt(((n1 - 1) * np.var(treat, ddof=1) + (n2 - 1) * np.var(ctrl, ddof=1)) / (n1 + n2 - 2))
hedges_g = ((np.mean(treat) - np.mean(ctrl)) / s_pool) * (1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0))

# 2. Vectorized BCa bootstrap CI & permutation test (heavy-tail safe)
def diff_means(x: np.ndarray, y: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.mean(x, axis=axis) - np.mean(y, axis=axis)

boot = stats.bootstrap(
    (treat, ctrl), diff_means, n_resamples=9999,
    confidence_level=0.95, method="BCa", random_state=rng,
)
perm = stats.permutation_test(
    (treat, ctrl), diff_means, permutation_type="independent",
    vectorized=True, n_resamples=9999, alternative="two-sided", random_state=rng,
)

# 3. Mann-Whitney U + Cliff's delta (stochastic dominance, NOT median shift)
mw = stats.mannwhitneyu(treat, ctrl, alternative="two-sided")
cliffs_delta = (2.0 * mw.statistic) / (n1 * n2) - 1.0

# 4. Proportions: Wilson CI & Newcombe-Wilson diff CI (never Wald near 0/1)
lo_w, hi_w = proportion_confint(count=48, nobs=1200, alpha=0.05, method="wilson")
diff_lo, diff_hi = confint_proportions_2indep(
    count1=62, nobs1=1200, count2=48, nobs2=1200, method="newcomb", compare="diff"
)

# 5. Multiple testing: Holm-Bonferroni (FWER) & Benjamini-Hochberg (FDR)
reject_holm, p_holm, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")
reject_bh, p_bh, _, _ = multipletests(raw_pvals, alpha=0.05, method="fdr_bh")

# 6. Power / MDE check (continuous means & two proportions)
n_req_mean = TTestIndPower().solve_power(effect_size=0.20, alpha=0.05, power=0.80, ratio=1.0)
cohens_h = proportion_effectsize(prop1=0.055, prop2=0.050)
n_req_prop = NormalIndPower().solve_power(effect_size=cohens_h, alpha=0.05, power=0.80, ratio=1.0)

# 7. OLS with HC3 (or cluster-robust) SEs & conjugate Beta-Binomial posterior
ols_hc3 = smf.ols("y ~ treat + pre_metric", data=df).fit(cov_type="HC3")
ols_cl = smf.ols("y ~ treat + pre_metric", data=df).fit(
    cov_type="cluster", cov_kwds={"groups": df["user_id"]}
)
post_t = stats.beta(1 + 62, 1 + 1200 - 62)   # Beta(1, 1) prior
post_c = stats.beta(1 + 48, 1 + 1200 - 48)
prob_lift = float(np.mean(post_t.rvs(50_000, random_state=rng) > post_c.rvs(50_000, random_state=rng)))
```

## Validation & Quality Assurance

Run these verification checks before reporting any statistical conclusion:
- **Independence audit:** Confirm `n_rows == n_unique_units` before row-level tests; otherwise verify cluster-level aggregation or `cov_type="cluster"` with $G \ge 30$ clusters (use cluster bootstrap if $G < 30$).
- **CLT & tail check:** Compare Welch $t$-CI width and symmetry against BCa bootstrap CI; divergence $> 10\%$ signals skewness/kurtosis where the asymptotic $t$-interval is unreliable.
- **Zero/boundary check:** Verify expected cell counts $\ge 5$ for $\chi^2$, and ensure proportion CIs lie strictly in $[0, 1]$ (Wilson/Newcombe).
- **Bootstrap sanity:** Check for `DegenerateDataWarning` in BCa (fall back to percentile or studentized bootstrap if jackknife values are constant) and confirm Monte Carlo SE of the CI endpoints is negligible (`n_resamples >= 9999`).
- **Regression diagnostics:** Verify `VIF < 10`, inspect residual-vs-fitted heteroscedasticity, confirm `cov_type="HC3"` (or `"cluster"`), and check Pearson $\chi^2/\text{df}$ for Poisson GLMs ($> 1.5$ -> switch to Negative Binomial).
- **P-value interpretation check:** Confirm the report never calls $p$ the probability that $H_0$ is true, never equates small $p$ with large effect, and explicitly evaluates practical significance.

## Failure Modes & Troubleshooting

| Symptom / Trap | Root Cause | Diagnostic & Fix |
|---|---|---|
| $p = 0.0001$ on $n = 500{,}000$, yet revenue/conversion lift is negligible | Standard error shrinks as $1/\sqrt{n}$; any non-zero $\Delta$ becomes "significant" | Compare 95% CI against practical MDE / ROPE; report standardized effect size and dollar/operational impact |
| Implausibly narrow CIs on event/session logs | Pseudoreplication: treating repeated events per user as i.i.d. | Aggregate to `user_id` (unit of randomization) or use `cov_type="cluster"` / cluster bootstrap |
| Welch $t$-test unstable or dominated by 3 whale users | Heavy-tailed / log-normal / Pareto data breaks finite-sample CLT | Report median/IQR/MAD + trimmed mean + BCa bootstrap CI; inspect Winsorization sensitivity explicitly |
| "Significant" hit found after slicing 15 segments/metrics | Multiple-testing inflation: $1 - (1 - 0.05)^{15} = 53.7\%$ FWER | Apply Holm-Bonferroni (FWER) or Benjamini-Hochberg (FDR); label post-hoc slices as exploratory |
| Proportion CI includes negative values or collapses to $[0, 0]$ | Wald interval $\hat{p} \pm z\sqrt{\hat{p}(1-\hat{p})/n}$ fails near $0$ or $1$ | Switch to Wilson (`method="wilson"`), Agresti-Coull, or Clopper-Pearson (`method="beta"`) |
| Mann-Whitney $p < 0.01$ reported as "medians differ" | Mann-Whitney tests stochastic dominance $P(X > Y) \neq 0.5$, not equality of medians under shape/variance differences | Report Cliff's $\delta$ / $P(X > Y)$, or run quantile/median bootstrap if the median is the true estimand |
| Poisson GLM shows massive $z$-scores on count data | Overdispersion ($\text{Var}(Y) \gg \mathbb{E}[Y]$) inflates false positives | Check `res.pearson_chi2 / res.df_resid`; switch to `sm.NegativeBinomial` or quasi-Poisson / HC3 |
| Shapiro-Wilk rejects normality at $n = 20{,}000$ | Goodness-of-fit tests are overpowered for trivial departures at large $n$ | Inspect Q-Q plot, skewness/kurtosis, and bootstrap vs. $t$-CI agreement rather than relying on Shapiro-Wilk $p$ |

## Performance & Resource Optimization

- **Aggregate before resampling:** When working with millions of event rows, push user-level aggregation (`SUM`, `COUNT`, `AVG`) into SQL/DuckDB/Polars before loading arrays into SciPy.
- **Vectorize resamples:** Pass `vectorized=True` with an `axis=-1` statistic to `scipy.stats.bootstrap` and `permutation_test`, and set `batch=1000` when `n * n_resamples * 8 bytes` exceeds ~500 MB RAM to prevent OOM spikes.
- **Scale resampling to $n$:** For $n > 10^5$ with bounded/moderate tails, analytical Welch $t$ / Newcombe-Wilson / HC3 OLS runs in milliseconds and matches BCa closely; reserve 10k-resample BCa or cluster bootstrap for $n \le 10^5$ or heavy-tailed metrics (or use `n_resamples=2000` for exploratory checks, `9999` for final reporting).
- **Avoid materializing dense design matrices for high-cardinality fixed effects:** Demean / absorb high-cardinality group indicators or use sparse encodings rather than creating tens of thousands of dummy columns in `smf.ols`.

## Security, Privacy & Responsible Engineering

- **Prevent re-identification in subgroup tables:** Suppress or aggregate contingency cells and subgroup estimates with small counts (typically $n < 5$ or $n < 10$ depending on policy) before exporting reports.
- **Strip PII from analysis artifacts:** Hash or drop direct identifiers (`email`, `ip`, raw `user_id`) before saving residual plots, outlier lists, or serialized summary tables; never log raw user rows in diagnostic output.
- **Guarding against Simpson's paradox & subgroup harm:** Check whether aggregate effects reverse across key strata (platform, geography, demographic cohorts) and report subgroup disparities with multiplicity-adjusted uncertainty.
- **Intellectual honesty against p-hacking & HARKing:** Distinguish pre-registered confirmatory tests from post-hoc exploratory findings; report all planned metrics in the family, including null and negative results.

## Output Expectations

Every statistical analysis deliverable must include:
1. **Estimand & practical threshold:** Exact metric definition, unit of analysis, and minimum practically meaningful effect (MDE / ROPE).
2. **Sample & data summary:** Group sizes ($n$, cluster counts $G$), missingness, and both mean/SD and median/IQR/MAD when skewed.
3. **Inference table:** Point estimate, 95% confidence or credible interval, standardized + raw effect size, raw $p$-value, and multiplicity-adjusted $p$-value (with family size $m$ and method).
4. **Diagnostics & sensitivity:** Key assumption checks (tail/bootstrap agreement, expected counts, VIF, dispersion, or Bayesian prior sensitivity).
5. **Decision & limitations:** Clear separation of statistical vs. practical significance, power/MDE caveats for nulls, and explicit scope limits (correlation vs. causation).

## References

- **Test selection, distributions, CIs, effect sizes, multiplicity & power formulas:** Open [references/statistical-test-selection.md](references/statistical-test-selection.md) when selecting tests, computing exact effect size formulas, checking distribution goodness-of-fit, or calculating power/MDE.
- **OLS/GLM diagnostics, HC3/cluster SEs, overdispersion & Bayesian comparison:** Open [references/regression-and-bayesian-diagnostics.md](references/regression-and-bayesian-diagnostics.md) when fitting regression models, diagnosing collinearity/heteroscedasticity/overdispersion, or comparing frequentist CIs with Bayesian credible intervals.
- **End-to-end executable workflow:** Open [examples/scipy-statsmodels-analysis.md](examples/scipy-statsmodels-analysis.md) for a complete, runnable SciPy 1.14+ / statsmodels 0.14+ script covering Welch's $t$-test, Hedges' $g$, BCa bootstrap, Mann-Whitney $U$ + Cliff's $\delta$, Holm/BH correction, and OLS with HC3 SEs.
- **Official documentation:** [SciPy `scipy.stats` Reference](https://docs.scipy.org/doc/scipy/reference/stats.html), [statsmodels Documentation](https://www.statsmodels.org/stable/), [NumPy Random Generator Docs](https://numpy.org/doc/stable/reference/random/generator.html).
