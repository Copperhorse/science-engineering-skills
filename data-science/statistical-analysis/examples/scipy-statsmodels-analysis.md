# Worked Example: End-to-End Statistical Analysis with SciPy 1.14+ & statsmodels 0.14+

This self-contained, executable Python script demonstrates a complete statistical readout on a simulated e-commerce checkout experiment with right-skewed user revenue, pre-experiment covariate adjustment, multiple secondary metrics, and explicit separation of statistical vs. practical significance.

## Scenario

- **Unit of analysis:** `user_id` (1 row per randomized user after aggregating session-level events).
- **Primary estimand:** Difference in 14-day revenue per user (RPU) between Treatment ($n = 2{,}500$) and Control ($n = 2{,}500$).
- **Practical MDE (ROPE):** At least **\$0.50** incremental RPU to justify engineering maintenance costs.
- **Secondary family ($m = 4$):** RPU, conversion rate, items per user, and page latency—adjusted with Holm-Bonferroni (FWER) and Benjamini-Hochberg (FDR).

## Executable Python Script

Requirements: `numpy>=1.26`, `pandas>=2.2`, `scipy>=1.14`, `statsmodels>=0.14.2`.

```python
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest


def simulate_experiment(n_per_arm: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Generate realistic zero-inflated, right-skewed user-level experiment data."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_arm
    treat = np.array([0] * n_per_arm + [1] * n_per_arm)
    pre_spend = np.where(rng.random(n) < 0.35, rng.lognormal(mean=2.8, sigma=0.9, size=n), 0.0)
    segment = rng.choice(["mobile", "desktop"], size=n, p=[0.65, 0.35])

    # Conversion probability depends on pre_spend, segment, and treatment
    logit_p = -1.6 + 0.015 * np.minimum(pre_spend, 100.0) + 0.25 * (segment == "desktop") + 0.14 * treat
    p_conv = 1.0 / (1.0 + np.exp(-logit_p))
    converted = rng.binomial(1, p_conv)

    # Conditional order value is log-normal (right-skewed with whales)
    order_value = rng.lognormal(mean=3.6 + 0.05 * treat, sigma=0.85, size=n)
    revenue = converted * order_value
    items = converted * (1 + rng.poisson(lam=1.2 + 0.05 * treat, size=n))
    latency_ms = rng.lognormal(mean=5.4 + 0.015 * treat, sigma=0.35, size=n)

    return pd.DataFrame(
        {
            "user_id": np.arange(n),
            "treat": treat,
            "segment": segment,
            "pre_spend": pre_spend,
            "converted": converted,
            "revenue": revenue,
            "items": items,
            "latency_ms": latency_ms,
        }
    )


def summarize_distribution(x: np.ndarray) -> dict[str, float]:
    """Return both non-robust and robust summaries to expose skewness/tails."""
    q25, q50, q75, q99 = np.percentile(x, [25, 50, 75, 99])
    return {
        "n": float(len(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "trim10_mean": float(stats.trim_mean(x, proportiontocut=0.10)),
        "median": float(q50),
        "iqr": float(q75 - q25),
        "mad_norm": float(stats.median_abs_deviation(x, scale="normal")),
        "p99": float(q99),
        "zero_frac": float(np.mean(x == 0.0)),
    }


def hedges_g(treat: np.ndarray, ctrl: np.ndarray) -> float:
    """Bias-corrected standardized mean difference (Hedges' g)."""
    n1, n2 = len(treat), len(ctrl)
    s_pool = np.sqrt(
        ((n1 - 1) * np.var(treat, ddof=1) + (n2 - 1) * np.var(ctrl, ddof=1)) / (n1 + n2 - 2)
    )
    d = (np.mean(treat) - np.mean(ctrl)) / s_pool
    correction = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
    return float(d * correction)


def diff_of_means(x: np.ndarray, y: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.mean(x, axis=axis) - np.mean(y, axis=axis)


def main() -> None:
    df = simulate_experiment(n_per_arm=2500, seed=42)
    assert df["user_id"].is_unique, "Expected one row per user (unit of randomization)."

    rng = np.random.default_rng(2025)
    mde_practical = 0.50  # $0.50 minimum practically meaningful RPU lift

    rev_t = df.loc[df["treat"] == 1, "revenue"].to_numpy()
    rev_c = df.loc[df["treat"] == 0, "revenue"].to_numpy()

    print("=== 1. Robust vs. Non-Robust Descriptives (Revenue per User) ===")
    print("Control  :", {k: round(v, 3) for k, v in summarize_distribution(rev_c).items()})
    print("Treatment:", {k: round(v, 3) for k, v in summarize_distribution(rev_t).items()})

    # 2. Primary Parametric Test: Welch's t-test (default) + Welch CI + Hedges' g
    welch = stats.ttest_ind(rev_t, rev_c, equal_var=False, alternative="two-sided")
    welch_ci = welch.confidence_interval(confidence_level=0.95)
    raw_diff = float(np.mean(rev_t) - np.mean(rev_c))
    g_val = hedges_g(rev_t, rev_c)

    # 3. Heavy-Tail Cross-Check: Vectorized BCa Bootstrap CI (9,999 resamples)
    boot = stats.bootstrap(
        (rev_t, rev_c),
        statistic=diff_of_means,
        n_resamples=9999,
        confidence_level=0.95,
        method="BCa",
        batch=1000,
        random_state=rng,
    )

    # 4. Non-Parametric Stochastic Dominance: Mann-Whitney U + Cliff's delta
    mw = stats.mannwhitneyu(rev_t, rev_c, alternative="two-sided")
    cliffs_d = float((2.0 * mw.statistic) / (len(rev_t) * len(rev_c)) - 1.0)

    print("\n=== 2. Primary Metric Inference (Revenue per User) ===")
    print(f"Raw diff (Treat - Ctrl): ${raw_diff:.3f}")
    print(f"Welch t = {welch.statistic:.3f}, df = {welch.df:.1f}, p = {welch.pvalue:.4g}")
    print(f"Welch 95% CI           : [${welch_ci.low:.3f}, ${welch_ci.high:.3f}]")
    print(f"BCa Bootstrap 95% CI   : [${boot.confidence_interval.low:.3f}, ${boot.confidence_interval.high:.3f}]")
    print(f"Hedges' g              : {g_val:.4f}")
    print(f"Mann-Whitney U p-value : {mw.pvalue:.4g} | Cliff's delta = {cliffs_d:.4f} (stochastic dominance)")
    print(f"Practical MDE check    : lower BCa CI ({boot.confidence_interval.low:.3f}) vs MDE (${mde_practical:.2f})")

    # 5. Secondary Metric Family + Multiple-Testing Correction (Holm & BH)
    k_t, n_t = int(df.loc[df["treat"] == 1, "converted"].sum()), len(rev_t)
    k_c, n_c = int(df.loc[df["treat"] == 0, "converted"].sum()), len(rev_c)
    _, p_conv = proportions_ztest([k_t, k_c], [n_t, n_c])
    conv_ci = confint_proportions_2indep(k_t, n_t, k_c, n_c, method="newcomb", compare="diff")

    p_items = stats.ttest_ind(
        df.loc[df["treat"] == 1, "items"], df.loc[df["treat"] == 0, "items"], equal_var=False
    ).pvalue
    p_lat = stats.ttest_ind(
        df.loc[df["treat"] == 1, "latency_ms"], df.loc[df["treat"] == 0, "latency_ms"], equal_var=False
    ).pvalue

    family_names = ["revenue_welch", "conversion_z", "items_welch", "latency_welch"]
    raw_pvals = np.array([welch.pvalue, p_conv, p_items, p_lat], dtype=float)
    rej_holm, p_holm, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")
    rej_bh, p_bh, _, _ = multipletests(raw_pvals, alpha=0.05, method="fdr_bh")

    mt_table = pd.DataFrame(
        {
            "metric": family_names,
            "raw_p": raw_pvals,
            "p_holm_fwer": p_holm,
            "sig_holm": rej_holm,
            "p_bh_fdr": p_bh,
            "sig_bh": rej_bh,
        }
    )
    print("\n=== 3. Family-Wise & FDR Multiple-Testing Summary (m = 4) ===")
    print(mt_table.to_string(index=False))
    print(f"Conversion diff = {(k_t/n_t - k_c/n_c)*100:.2f} pp, Newcombe 95% CI = [{conv_ci[0]*100:.2f}, {conv_ci[1]*100:.2f}] pp")

    # 6. Covariate-Adjusted OLS with HC3 Heteroscedasticity-Robust SEs (CUPED-style)
    ols_hc3 = smf.ols("revenue ~ treat + pre_spend + C(segment)", data=df).fit(cov_type="HC3")
    _, bp_pval, _, _ = het_breuschpagan(ols_hc3.resid, ols_hc3.model.exog)
    vifs = {
        name: round(float(variance_inflation_factor(ols_hc3.model.exog, i)), 3)
        for i, name in enumerate(ols_hc3.model.exog_names)
        if name != "Intercept"
    }
    ci_ols = ols_hc3.conf_int().loc["treat"]

    print("\n=== 4. Covariate-Adjusted OLS (HC3 Robust SEs) ===")
    print(
        f"Adjusted treat effect  : ${ols_hc3.params['treat']:.3f} "
        f"(HC3 SE = ${ols_hc3.bse['treat']:.3f}, p = {ols_hc3.pvalues['treat']:.4g}, "
        f"95% CI = [${ci_ols.iloc[0]:.3f}, ${ci_ols.iloc[1]:.3f}])"
    )
    print(f"Breusch-Pagan p-value  : {bp_pval:.4g} (confirms heteroscedasticity -> HC3 required)")
    print(f"VIFs                   : {vifs}")


if __name__ == "__main__":
    main()
```

## Interpreting the Output Correctly

1. **Check Welch CI vs. BCa Bootstrap CI:** If the BCa endpoints shift noticeably right or widen relative to Welch's $t$-CI, right-skewness is still affecting the sampling distribution at $n = 2{,}500$; trust the BCa interval for decision-making.
2. **Covariate adjustment (`pre_spend`) reduces variance without changing the estimand:** Because `pre_spend` is measured prior to treatment assignment, adding it to OLS with `HC3` SEs preserves unbiasedness under randomization while tightening the CI on `treat`.
3. **Read Mann-Whitney $U$ carefully:** Cliff's $\delta$ quantifies $P(R_{\text{treat}} > R_{\text{ctrl}}) - P(R_{\text{treat}} < R_{\text{ctrl}})$. Because $>60\%$ of users have \$0 revenue, both medians are \$0 even when mean revenue increases—another reason never to call Mann-Whitney a median test.
4. **Decision rule:** Even if `p_holm_fwer < 0.05`, ship only if the lower bound (or posterior probability above ROPE) supports an economically meaningful lift relative to the \$0.50 MDE.
