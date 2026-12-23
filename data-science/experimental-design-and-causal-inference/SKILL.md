---
name: experimental-design-and-causal-inference
description: Designs, validates, and analyzes randomized controlled experiments (online A/B tests, cluster/switchback trials) and quasi-experimental or observational causal studies (DAGs, IPW/AIPW, Difference-in-Differences, Regression Discontinuity, Instrumental Variables). Use when sizing experiments (power, MDE, CUPED), checking randomization integrity (SRM, covariate SMD balance), preventing peeking, SUTVA, collider, or immortal-time bias, or estimating causal effects from observational data. Hands off general hypothesis testing to statistical-analysis and final audit to scientific-methodology-reviewer.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-science
---

# Experimental Design & Causal Inference

## Purpose & Scope

Design trustworthy experiments and credible observational causal analyses that separate causal effects from selection bias, confounding, instrumentation bugs, and p-hacking. Every causal claim requires an explicit target estimand (ATE, ATT, CATE, or LATE), stated identification assumptions, integrity diagnostics, and sensitivity bounds.

**Scope boundaries & handoffs (`SKILL_ROUTING.md`):**
- **Upstream:** Use `data-profiling-and-eda` to inspect raw metric distributions, heavy tails, and missingness, and `data-quality-and-validation` to enforce assignment deduplication and eligibility schemas before causal estimation.
- **Adjacent (`statistical-analysis`):** Hand off general parametric/non-parametric hypothesis tests, resampling mechanics, generalized linear regression diagnostics, and multiple-testing procedures once the causal design and estimand are fixed.
- **Downstream (`scientific-methodology-reviewer`):** Gate major launch decisions, observational causal claims, or published effect estimates with an independent methodological audit.

## When to Activate

Activate this skill when the user asks to:
- Size an A/B test, cluster-randomized trial, or switchback experiment (power, sample size, MDE, runtime, variance reduction via CUPED/Lin adjustment).
- Audit an experiment for Sample Ratio Mismatch (SRM), covariate imbalance, peeking/early stopping, novelty/primacy effects, or network interference (SUTVA violations).
- Draw a causal DAG, choose a minimal adjustment set, or diagnose confounding, collider bias, M-bias, post-treatment bias, survivorship bias, or immortal time bias.
- Estimate causal impact without clean randomization using propensity scores (IPW, matching, doubly robust AIPW), Difference-in-Differences (DiD / staggered event study), Regression Discontinuity (RDD), or Instrumental Variables (IV / 2SLS).
- Quantify robustness to unmeasured confounding (E-values, Rosenbaum bounds) or decide whether a causal claim is scientifically justified.

## Prerequisites & Initial Inspection

Before choosing an estimator or writing analysis code, inspect the data-generating process and environment:

1. **Randomization vs. observational mechanism:** Confirm whether treatment was randomly assigned (hash salt, unit, split ratio, eligibility trigger) or self-selected/policy-assigned.
2. **Unit alignment:** Compare the **unit of randomization** (user, account, market, time block) against the **unit of analysis** (event, session, user-week). Misalignment requires aggregation, delta-method variance, or cluster-robust standard errors.
3. **Temporal & exposure integrity:** Verify treatment start timestamps, pre-treatment covariate cutoffs (strictly prior to assignment), deduplicated assignment logs, and crossover/contamination rates.
4. **Interference & marketplace structure:** Check whether treating unit $i$ changes outcomes for unit $j$ (shared inventory, social graphs, ad auctions, dispatch networks).
5. **Runtime versions:** Check installed Python libraries (`numpy`, `scipy`, `pandas`/`polars`, `statsmodels`, `scikit-learn`) and available RAM/CPU before choosing SQL pushdown vs. in-memory estimation.

## Decision-Making Framework

Select the simplest identification strategy whose assumptions are defensible for the data-generating process:

| Strategy | Target Estimand | Core Identification Assumptions | Unsuitable When | Key Diagnostics & Alternatives |
|---|---|---|---|---|
| **Individual RCT / Online A/B** | ATE (ITT / CACE) | Known random assignment; SUTVA (no interference); valid logging | Strong spillover/network effects; unethical/infeasible randomization | SRM ($\chi^2$, $\alpha=0.001$), pre-treatment SMD $<0.1$; use CUPED/Lin adjustment for precision |
| **Cluster / Switchback RCT** | Cluster ATE | Independent clusters or washout between time blocks; enough clusters ($G \ge 30$ ideal) | Few clusters ($G < 10$) with high ICC; long carryover effects | Estimate ICC & DEFF; cluster-robust SEs or wild cluster bootstrap / randomization inference |
| **Propensity (IPW / AIPW / Matching)** | ATE / ATT / ATO | Conditional ignorability ($Y(t)\perp T\mid X$); positivity ($0<e(X)<1$); SUTVA | Unmeasured confounders; severe non-overlap ($e(X)\approx 0$ or $1$) | Overlap plots, ESS, post-weight SMD $<0.1$, cross-fitted AIPW, E-value sensitivity |
| **Difference-in-Differences (DiD)** | ATT (or group-time $\text{ATT}(g,t)$) | Parallel trends (scale-dependent); no anticipation; stable composition | Time-varying confounders; differential pre-trends; naive TWFE on staggered rollouts | Event-study pre-trend leads, cluster SEs at unit/region level; use Callaway–Sant'Anna / Sun–Abraham for staggered adoption |
| **Regression Discontinuity (RDD)** | Local ATE at cutoff $c$ | Continuity of potential outcomes at $c$; no precise manipulation of running variable | Heaping/sorting at cutoff; effect needed far from $c$ | McCrary density test, covariate continuity at $c$, local linear CCT bandwidth sensitivity, fuzzy IV if imperfect compliance |
| **Instrumental Variables (IV / 2SLS)** | LATE (Compliers) | Relevance (first-stage $F>10$); exclusion restriction; exogeneity; monotonicity | Weak instrument; direct $Z\to Y$ pathway; defiers | First-stage partial $F$ ($>10$, ideally $tF$-adjusted / Anderson–Rubin CI), overidentification & falsification checks |
| **No Causal Claim** | Association only | N/A | Broken randomization (unresolved SRM), unmeasured confounding with no quasi-experiment, or severe non-overlap | Report descriptive association, state exact identification blocker, and propose an experiment or better data collection |

> **Reference triggers:** Open [references/ab-testing-engineering.md](references/ab-testing-engineering.md) for power/MDE formulas, cluster DEFF, ratio-metric delta method, CUPED math, SRM troubleshooting, and sequential testing (GST/mSPRT). Open [references/causal-identification-methods.md](references/causal-identification-methods.md) for DAG d-separation rules, collider/M-bias/immortal-time traps, AIPW/DiD/RDD/IV formulas, and sensitivity analysis (E-values, Rosenbaum bounds).

### Quick DAG & Adjustment Decision Rules
Before fitting any regression, propensity model, or control-variate model, classify every candidate variable relative to treatment $T$ and outcome $Y$:
- **Confounder ($T \leftarrow C \to Y$):** **Adjust.** Blocks backdoor path; required for conditional ignorability.
- **Pure outcome predictor ($P \to Y$, pre-treatment):** **Adjust (optional).** Improves precision (CUPED / Lin adjustment) without biasing the estimand.
- **Instrument ($Z \to T$, no direct $Z \to Y$):** **Do NOT adjust in OLS/IPW.** Conditioning on an instrument when unmeasured confounding exists causes bias amplification (Z-bias); use $Z$ strictly in IV/2SLS.
- **Mediator / Post-treatment variable ($T \to M \to Y$):** **Do NOT adjust** when estimating total causal effect. Adjusting removes indirect effects and opens collider bias if $M$ shares an unmeasured cause $U$ with $Y$.
- **Collider ($T \to S \leftarrow Y$) or M-bias pre-treatment collider ($T \leftarrow U_1 \to M \leftarrow U_2 \to Y$):** **Do NOT adjust or filter on $S$ / $M$.** Conditioning opens a non-causal path (Berkson's paradox / selection bias).

### Quick Experimental Sizing & Stopping Rules
- **Two-arm continuous sizing (50/50 split, $\alpha=0.05$, 80% power):** $n_{\text{arm}} \approx 15.7\,\sigma^2 / \Delta^2$; multiply by $\text{DEFF} = 1 + (\bar{m}-1)\rho$ for cluster randomization and by $(1 - \rho_{XY}^2)$ when pre-experiment CUPED adjustment is applied.
- **Ratio metrics (e.g., CTR, revenue/order) under user randomization:** Never treat impressions or sessions as independent rows; compute variance via the **delta method** or per-user linearization.
- **Stopping rule:** Never peek daily with fixed-horizon $p < 0.05$ (inflates false positives to 20–30%+). Lock a fixed horizon over full weekly cycles ($\ge 1$–$2$ weeks), or pre-specify Group Sequential Testing (O'Brien–Fleming $\alpha$-spending) or always-valid inference (mSPRT confidence sequences).

## Step-by-Step Workflow

### Phase 1: Formulate Causal Question & Design (Before Touching Outcome Data)
1. **Define estimand & metric hierarchy:** Specify one Primary Overall Evaluation Criterion (OEC), guardrail metrics (latency, error rate, retention/revenue floor), and diagnostic metrics.
2. **Draw the causal DAG:** Map treatment $T$, outcome $Y$, confounders $C$, mediators $M$, colliders $S$, and unmeasured nodes $U$. Derive a **minimal sufficient adjustment set** via the backdoor criterion; explicitly mark post-treatment variables and colliders as **do-not-adjust**.
3. **Branch by study type:**
   - **Experimental track:** Lock randomization unit, split ratio, Minimum Detectable Effect (MDE), $\alpha$ (typically $0.05$), power ($0.80$–$0.90$), duration (full weekly cycles $\ge 1$–$2$ weeks), and stopping rule (fixed horizon, Group Sequential Testing, or always-valid mSPRT).
   - **Observational track:** Choose identification strategy (AIPW, DiD, RDD, IV) before inspecting treatment-effect estimates; specify placebo/falsification tests and sensitivity thresholds in advance.

### Phase 2: Data Integrity & Assumption Verification (Hard Gates)
4. **Experimental integrity gate:** Run SRM $\chi^2$ goodness-of-fit test on assignment counts and compute pre-treatment covariate **Standardized Mean Differences (SMD)** (never p-value balance tables). **Halt analysis if SRM $p < 0.001$** until the logging/eligibility bug is fixed.
5. **Observational diagnostic gate:** Check propensity score overlap & Effective Sample Size (ESS) for IPW/AIPW; event-study pre-trends & staggered timing for DiD; McCrary density & covariate continuity for RDD; first-stage $F$ & exclusion plausibility for IV.

### Phase 3: Estimation, Variance Reduction & Sensitivity Analysis
6. **Estimate effect with appropriate SEs:**
   - For RCTs, apply **CUPED** or **Lin (2013) interacted OLS** using strictly pre-experiment covariates with HC3 (or cluster-robust) standard errors.
   - For observational designs, prefer **cross-fitted doubly robust AIPW** over naive IPW, heterogeneity-robust DiD over naive staggered TWFE, local linear regression with triangular kernel for RDD, and weak-IV-robust CIs when $F$ is modest.
7. **Run falsification & sensitivity checks:** Execute placebo outcomes/cutoffs, subgroup heterogeneity checks (pre-specified), and unmeasured confounding bounds (E-values or Rosenbaum $\Gamma$).
8. **Completion criteria:** Proceed to decision recommendation only when integrity gates pass, uncertainty intervals and practical significance (relative to MDE/business cost) are quantified, and residual assumptions are documented.

## Technical Implementation

Verify installed versions before running (`python -c "import numpy, scipy, statsmodels, sklearn; print(numpy.__version__, scipy.__version__, statsmodels.__version__, sklearn.__version__)"`). Below is a minimal, non-deprecated core template for SRM, SMD balance, and CUPED/Lin-adjusted estimation (see [examples/ab-test-and-did-analysis.md](examples/ab-test-and-did-analysis.md) for full executable A/B, DiD event-study, and cross-fitted AIPW scripts):

```python
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm


def check_srm(counts: list[int], expected_ratios: list[float], alpha: float = 0.001) -> dict:
    total = sum(counts)
    expected = [total * r for r in expected_ratios]
    res = stats.chisquare(f_obs=counts, f_exp=expected)
    return {"chi2": float(res.statistic), "p_value": float(res.pvalue), "srm_flag": res.pvalue < alpha}


def e_value_from_rr(rr: float) -> float:
    """VanderWeele & Ding (2017) E-value for an observed risk ratio (or CI bound)."""
    rr_eff = rr if rr >= 1.0 else (1.0 / rr)
    return float(rr_eff + np.sqrt(rr_eff * (rr_eff - 1.0))) if rr_eff > 1.0 else 1.0


def covariate_smd(df: pd.DataFrame, treat_col: str, cov_cols: list[str]) -> pd.DataFrame:
    t_mask = df[treat_col] == 1
    rows = []
    for col in cov_cols:
        x1, x0 = df.loc[t_mask, col].dropna(), df.loc[~t_mask, col].dropna()
        pooled_sd = np.sqrt(0.5 * (x1.var(ddof=1) + x0.var(ddof=1)))
        smd = (x1.mean() - x0.mean()) / pooled_sd if pooled_sd > 0 else 0.0
        vr = x1.var(ddof=1) / x0.var(ddof=1) if x0.var(ddof=1) > 0 else np.nan
        rows.append({"covariate": col, "smd": float(smd), "var_ratio": float(vr), "balanced": abs(smd) < 0.1})
    return pd.DataFrame(rows)


def lin_cuped_ate(df: pd.DataFrame, y_col: str, t_col: str, pre_col: str) -> dict:
    """Lin (2013) interacted OLS adjustment; handles missing pre-period values safely."""
    work = df[[y_col, t_col, pre_col]].copy()
    work["pre_missing"] = work[pre_col].isna().astype(float)
    pre_filled = work[pre_col].fillna(work[pre_col].mean())
    work["x_c"] = pre_filled - pre_filled.mean()
    work["m_c"] = work["pre_missing"] - work["pre_missing"].mean()
    work["t_x"] = work[t_col] * work["x_c"]
    work["t_m"] = work[t_col] * work["m_c"]
    X = sm.add_constant(work[[t_col, "x_c", "m_c", "t_x", "t_m"]])
    fit = sm.OLS(work[y_col], X).fit(cov_type="HC3")
    ci_low, ci_high = fit.conf_int().loc[t_col]
    return {"ate": float(fit.params[t_col]), "se": float(fit.bse[t_col]),
            "ci95": (float(ci_low), float(ci_high)), "p_value": float(fit.pvalues[t_col])}
```

## Validation & Quality Assurance

Code running without exceptions proves nothing about causal validity. Verify all applicable checks before reporting an effect:
- **SRM gate:** $\chi^2$ $p \ge 0.001$ overall and across key slices (platform, browser, app version, new vs. returning).
- **Covariate balance:** $|\text{SMD}| < 0.1$ (prefer $< 0.05$ for high-$N$ online tests) and variance ratio in $[0.8, 1.25]$ pre-treatment (and post-weighting for IPW/matching).
- **Positivity & weight stability:** Effective Sample Size $\text{ESS} = (\sum w_i)^2 / \sum w_i^2$ is not collapsed by extreme weights; no single unit dominates $>1$–$5\%$ of total weight.
- **Null/placebo validation:** A/A test or pre-period placebo outcome shows effect centered near zero; RDD shows no jump at placebo cutoffs and smooth running-variable density; DiD event-study pre-treatment leads are jointly indistinguishable from zero *and* bounded against economically meaningful pre-trends.
- **Sensitivity disclosure:** Report E-value (for point estimate and lower CI bound) or Rosenbaum $\Gamma$ for observational studies so decision-makers see how strong unmeasured confounding would need to be to overturn the result.

## Failure Modes & Troubleshooting

| Failure Mode | Observable Symptom | Root Cause | Fix / Mitigation |
|---|---|---|---|
| **Sample Ratio Mismatch (SRM)** | Observed split deviates from design (e.g., 51.5/48.5, $p < 0.001$) | Client-side redirect/latency drop, bot filter asymmetry, post-assignment eligibility filter, broken hash | Stop analysis; audit raw assignment logs prior to downstream joins; fix trigger logging and re-run |
| **Fixed-Horizon Peeking** | Daily $p$-value checks stopped as soon as $p < 0.05$ | Multiple looks inflate false positive rate from 5% to 20–30%+ | Pre-commit fixed horizon, or switch to Group Sequential Testing (O'Brien–Fleming) / always-valid mSPRT |
| **SUTVA / Interference** | Control arm degrades while treatment gains in shared marketplace | Shared supply/demand, network spillover, ad auction cannibalization | Switch to geo/cluster randomization or switchback design with washout periods |
| **Collider / Post-Treatment Bias** | Adjusting for a post-launch metric flips or fabricates effect | Conditioning on a common effect (Berkson's paradox) or mediator opens spurious backdoor path | Remove all post-treatment controls from adjustment set; analyze Intent-to-Treat (ITT) on all randomized units |
| **Immortal Time / Survivorship** | Massive apparent benefit in cohort/retention studies | Pre-treatment survival time credited to treated group, or excluding churned/non-surviving units | Align time-zero ($t_0$) across arms; use target-trial emulation or time-varying exposure models |
| **Staggered TWFE Bias** | Event-study signs flip or attenuate unexpectedly across cohorts | Already-treated units act as controls for late-treated units, causing negative weights | Replace naive TWFE with Callaway–Sant'Anna, Sun–Abraham, or stacked DiD |
| **Weak Instrument** | Huge 2SLS SEs; estimate drifts toward biased OLS | First-stage partial $F < 10$ amplifies even tiny exclusion violations | Report Anderson–Rubin weak-IV-robust CI; find a stronger instrument or abandon IV |

## Performance & Resource Optimization

- **Push aggregations to SQL / Polars Lazy:** For online experiments with $10^7$–$10^9$ event rows, never load raw clickstreams into pandas. Compute unit-level sufficient statistics (`COUNT`, `SUM(y)`, `SUM(y^2)`, `SUM(x)`, `SUM(x^2)`, `SUM(x*y)`) inside the warehouse or DuckDB/Polars lazy scan, then run SRM, Welch/delta-method, and CUPED in $O(1)$ memory.
- **Avoid $O(N^2)$ matching matrices:** On $>50\text{k}$ units, prefer propensity-score IPW/AIPW, coarsened exact matching, or KD-tree caliper matching on low-dimensional propensity/Mahalanobis space over dense pairwise distance matrices.
- **Fast variance estimation on constrained CPUs:** Prefer analytical HC3 / cluster-robust sandwich SEs or influence-function SEs (for AIPW) over 10,000-iteration bootstraps; when cluster counts are small ($G < 40$), use Rademacher wild cluster bootstrap (fast vectorized matrix multiply on aggregated cluster residuals).

## Security, Privacy & Responsible Engineering

- **Privacy-preserving randomization:** Derive bucket assignments via deterministic salted cryptographic hashing (`HMAC-SHA256(experiment_salt, entity_id)`) rather than exposing raw PII (emails, phone numbers, SSNs) in experiment logs or analytical exports.
- **Human-subject & safety guardrails:** Live experiments affecting health, finances, pricing, or safety require ethical/IRB review where applicable, automated kill-switches on guardrail degradation (crash rate, latency, harm metrics), and fairness checks across protected or vulnerable subgroups (CATE heterogeneity).
- **Epistemic integrity:** Never p-hack, HARK (Hypothesize After Results are Known), drop inconvenient cohorts, or present observational correlations as proven causality. When assumptions fail, explicitly state that no causal conclusion is supported.

## Output Expectations

Every experimental design or causal analysis deliverable MUST include:
1. **Study Spec or Causal DAG:** Exact estimand (ATE/ATT/LATE/CATE), unit of randomization/analysis, adjustment set (with excluded colliders/post-treatment variables), and stopping rule or identification strategy.
2. **Integrity & Diagnostic Table:** SRM $\chi^2$ & $p$-value, covariate SMD/variance ratios, overlap/ESS (IPW/AIPW), pre-trend checks (DiD), density/bandwidth checks (RDD), or first-stage $F$ (IV).
3. **Effect Estimates & Practical Significance:** Point estimate, absolute and relative effect, 95% confidence interval (with SE type stated: HC3, cluster-robust, influence-function, or anytime-valid), $p$-value, and comparison against MDE / business decision threshold.
4. **Sensitivity, Assumptions & Limitations:** Unmeasured-confounding bounds (E-value / Rosenbaum $\Gamma$) for observational work, external validity limits (e.g., LATE/RDD locality, novelty decay), and an explicit stop-claim statement whenever identification fails.

## References

- **Local A/B testing & sequential design guide (open when sizing experiments, computing cluster DEFF/delta-method/CUPED, debugging SRM, or setting GST/mSPRT stopping rules):** [references/ab-testing-engineering.md](references/ab-testing-engineering.md)
- **Local causal identification & observational guide (open when building DAGs, auditing collider/M-bias/immortal-time traps, or implementing IPW/AIPW, DiD, RDD, IV, and E-values):** [references/causal-identification-methods.md](references/causal-identification-methods.md)
- **Executable worked examples (open for end-to-end Python implementations of power/SRM/SMD/CUPED/Lin-OLS, DiD event-study with clustered SEs, and cross-fitted AIPW):** [examples/ab-test-and-did-analysis.md](examples/ab-test-and-did-analysis.md)
- **Foundational texts & official docs:**
  - Hernán, M. A. & Robins, J. M., *Causal Inference: What If* — https://miguelhernan.org/whatifbook
  - Kohavi, R., Tang, D., & Xu, Y. (2020), *Trustworthy Online Controlled Experiments*
  - Pearl, J. (2009), *Causality*
  - SciPy `scipy.stats` documentation — https://docs.scipy.org/doc/scipy/
  - statsmodels power & regression documentation — https://www.statsmodels.org/stable/
  - scikit-learn documentation — https://scikit-learn.org/stable/
