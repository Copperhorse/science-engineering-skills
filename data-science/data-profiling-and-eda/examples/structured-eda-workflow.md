# Worked Example: End-to-End Structured EDA & Facts-vs-Hypotheses Report

This example demonstrates a complete, reproducible EDA workflow on a realistic B2B SaaS churn dataset containing six common real-world hazards:
1. **Grain violations:** exact duplicate rows *and* conflicting duplicate `account_id` records.
2. **Sentinel nulls:** `-999` in `monthly_spend_usd`, `"N/A"` and `""` in `industry`.
3. **MAR & post-outcome leakage missingness:** `company_size` missing preferentially for self-serve signups (MAR), and `churn_reason` populated *only* for churned accounts (target leakage!).
4. **Zero-inflation + heavy tails + hard errors:** `api_calls_30d` has 55% zeros (breaking naive MAD!) plus legitimate enterprise outliers; `account_age_days` contains impossible negative numbers.
5. **High-cardinality long tail:** `referral_code` has mostly singleton values.
6. **Class imbalance:** `churned_30d` positive rate ~8.5%.

---

## Part 1: Executable Profiling Workflow (Polars 1.x + pandas 2.2+ + SciPy 1.14+)

Run this script to generate the synthetic snapshot, profile it lazily with Polars, and compute robust outliers and associations with SciPy:

```python
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats


def build_sample_dataset(out_path: Path, n: int = 12_000, seed: int = 42) -> None:
    """Create a deterministic synthetic SaaS table with realistic EDA hazards."""
    rng = np.random.default_rng(seed)
    account_ids = np.array([f"acct_{i:06d}" for i in range(n)])
    signup_channel = rng.choice(["self_serve", "sales_led", "partner"], size=n, p=[0.62, 0.28, 0.10])
    plan_tier = rng.choice(["starter", "pro", "enterprise"], size=n, p=[0.55, 0.35, 0.10])

    # Monthly spend with sentinel -999 (~3% of rows)
    base_spend = np.where(plan_tier == "enterprise", 2400.0, np.where(plan_tier == "pro", 320.0, 49.0))
    monthly_spend = np.round(base_spend * rng.lognormal(0.0, 0.25, size=n), 2)
    monthly_spend[rng.random(n) < 0.03] = -999.0

    # Zero-inflated heavy-tailed API calls (55% zeros + lognormal tail)
    is_active_api = rng.random(n) > 0.55
    api_calls = np.where(is_active_api, rng.lognormal(mean=5.0, sigma=1.6, size=n).astype(int), 0)

    # Account age with 0.4% impossible negative pipeline bug
    age_days = rng.integers(1, 900, size=n)
    age_days[rng.random(n) < 0.004] = -rng.integers(1, 30, size=1)[0]

    # Industry with string sentinels ("N/A", "")
    industry = rng.choice(["saas", "fintech", "health", "retail", "N/A", ""], size=n, p=[0.35, 0.22, 0.18, 0.15, 0.06, 0.04])

    # MAR missingness: company_size missing 48% in self_serve vs 4% in sales_led
    company_size = rng.choice(["1-10", "11-50", "51-250", "250+"], size=n).astype(object)
    miss_prob = np.where(signup_channel == "self_serve", 0.48, 0.04)
    company_size[rng.random(n) < miss_prob] = None

    # High-cardinality referral codes (mostly singletons)
    referral = np.array([f"REF-{rng.integers(1, 8000):05d}" for _ in range(n)])

    # Imbalanced churn target (~8.5%)
    logit = -2.8 + 0.9 * (plan_tier == "starter") - 0.7 * (api_calls > 100) + 0.5 * (signup_channel == "self_serve")
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.random(n) < churn_prob).astype(int)

    # Post-outcome leakage column: populated ONLY after churn occurs
    churn_reason = np.where(
        churned == 1,
        rng.choice(["price", "missing_feature", "competitor", "other"], size=n),
        None,
    )

    df = pl.DataFrame(
        {
            "account_id": account_ids,
            "signup_channel": signup_channel,
            "plan_tier": plan_tier,
            "monthly_spend_usd": monthly_spend,
            "api_calls_30d": api_calls,
            "account_age_days": age_days,
            "industry": industry,
            "company_size": company_size.tolist(),
            "referral_code": referral,
            "churn_reason": churn_reason.tolist(),
            "churned_30d": churned,
        }
    )

    # Inject 60 exact row duplicates and 35 conflicting account_id duplicates
    exact_dupes = df.head(60)
    conflict_dupes = df.slice(60, 35).with_columns(pl.lit("enterprise").alias("plan_tier"))
    full_df = pl.concat([df, exact_dupes, conflict_dupes])
    full_df.write_parquet(out_path)


def cramers_v_corrected(series_x: pd.Series, series_y: pd.Series) -> float:
    """Bergsma (2013) bias-corrected Cramer's V for categorical pairs."""
    ct = pd.crosstab(series_x, series_y)
    chi2 = stats.chi2_contingency(ct, correction=False).statistic
    n = ct.to_numpy().sum()
    r, c = ct.shape
    if n <= 1 or min(r, c) <= 1:
        return 0.0
    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - ((r - 1) * (c - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    c_corr = c - ((c - 1) ** 2) / (n - 1)
    denom = min(r_corr - 1, c_corr - 1)
    return float(np.sqrt(phi2_corr / denom)) if denom > 0 else 0.0


def run_eda(parquet_path: Path) -> None:
    lf = pl.scan_parquet(parquet_path)

    # 1. Structural & Grain Audit (exact vs conflicting key duplicates)
    total_rows = lf.select(pl.len()).collect().item()
    unique_rows = lf.unique().select(pl.len()).collect().item()
    exact_dupes = total_rows - unique_rows

    key_stats = (
        lf.group_by("account_id")
        .agg(
            pl.len().alias("row_cnt"),
            pl.n_unique("plan_tier").alias("n_plans"),
        )
        .filter(pl.col("row_cnt") > 1)
        .collect()
    )
    conflicting_keys = key_stats.filter(pl.col("n_plans") > 1).height

    # 2. Sentinel Audit & Recast (read-only expression; source file untouched)
    clean_lf = lf.with_columns(
        pl.when(pl.col("monthly_spend_usd") == -999.0)
        .then(None)
        .otherwise(pl.col("monthly_spend_usd"))
        .alias("monthly_spend_clean"),
        pl.when(pl.col("industry").str.strip_chars().str.to_lowercase().is_in(["", "n/a", "na", "null"]))
        .then(None)
        .otherwise(pl.col("industry"))
        .alias("industry_clean"),
    )

    sentinel_counts = lf.select(
        (pl.col("monthly_spend_usd") == -999.0).sum().alias("spend_sentinel_neg999"),
        pl.col("industry").str.strip_chars().str.to_lowercase().is_in(["", "n/a"]).sum().alias("industry_sentinels"),
        (pl.col("account_age_days") < 0).sum().alias("negative_age_rows"),
    ).collect()

    # 3. MAR & Target-Leakage Missingness Check
    mar_check = (
        clean_lf.group_by("signup_channel")
        .agg(
            pl.len().alias("n"),
            pl.col("company_size").is_null().mean().alias("company_size_null_rate"),
        )
        .sort("company_size_null_rate", descending=True)
        .collect()
    )
    leakage_check = (
        clean_lf.group_by("churned_30d")
        .agg(
            pl.len().alias("n"),
            pl.col("churn_reason").is_not_null().mean().alias("churn_reason_populated_rate"),
        )
        .collect()
    )

    # 4. Zero-inflation & MAD check in pandas/NumPy on deduplicated clean snapshot
    pdf = clean_lf.unique(subset=["account_id"], keep="first").collect().to_pandas()
    api = pdf["api_calls_30d"].to_numpy()
    zero_rate = float(np.mean(api == 0))
    mad_all = float(np.median(np.abs(api - np.median(api))))
    api_pos = api[api > 0]
    med_pos = float(np.median(api_pos))
    mad_pos = float(np.median(np.abs(api_pos - med_pos)))
    mod_z_pos = 0.6745 * (api_pos - med_pos) / mad_pos

    # 5. Associations: Pearson vs Spearman + bias-corrected Cramer's V
    valid = pdf[["monthly_spend_clean", "api_calls_30d"]].dropna()
    pearson_r = stats.pearsonr(valid["monthly_spend_clean"], valid["api_calls_30d"]).statistic
    spearman_rho = stats.spearmanr(valid["monthly_spend_clean"], valid["api_calls_30d"]).statistic
    v_plan_churn = cramers_v_corrected(pdf["plan_tier"], pdf["churned_30d"])

    print(f"Rows={total_rows:,} | Exact dupes={exact_dupes} | Conflicting account_id keys={conflicting_keys}")
    print("Sentinels & domain errors:", sentinel_counts.to_dicts()[0])
    print("MAR check (company_size nulls by signup_channel):\n", mar_check)
    print("Leakage check (churn_reason populated by churned_30d):\n", leakage_check)
    print(f"api_calls_30d: zero_rate={zero_rate:.1%}, global_MAD={mad_all:.1f}, pos_MAD_outliers={np.mean(np.abs(mod_z_pos) > 3.5):.2%}")
    print(f"spend vs api_calls: Pearson r={pearson_r:.3f}, Spearman rho={spearman_rho:.3f}")
    print(f"plan_tier vs churned_30d: bias-corrected Cramer's V={v_plan_churn:.3f}")


if __name__ == "__main__":
    target = Path("/tmp/eda_saas_sample.parquet")
    build_sample_dataset(target)
    run_eda(target)
```

---

## Part 2: Sample Structured EDA Report (Facts vs. Hypotheses)

> **Dataset:** `eda_saas_sample.parquet` (full scan, 12,095 rows × 11 columns; read-only)
> **Environment:** Python 3.11+, Polars 1.x, pandas 2.2+, SciPy 1.14+; synthetic snapshot (`seed=42`)

### 1. Observed Facts (Measured Directly from Data)
- **Grain & Duplicates:** The file contains `12,095` rows representing `12,000` unique `account_id` values: `60` exact duplicate rows (`0.50%`) and `35` duplicate `account_id` records (`0.29%`) with conflicting `plan_tier` values.
- **Sentinel Values & Domain Violations:**
  - `monthly_spend_usd` contains `~3.0%` rows equal to `-999.0` (distortion lowers raw mean and inflates variance if unmasked).
  - `industry` contains `~10.0%` string sentinels (`"N/A"` and `""`), unreported by naive `.is_null()` checks.
  - `account_age_days` contains `~0.4%` negative integers (`< 0`), which violate physical domain bounds.
- **Missingness Structure:**
  - `company_size` is null in `~48%` of `self_serve` rows vs. `~4%` of `sales_led` and `partner` rows.
  - `churn_reason` is non-null in `100.0%` of `churned_30d == 1` rows and `0.0%` of `churned_30d == 0` rows.
- **Distributions & Cardinality:**
  - `api_calls_30d` is zero-inflated (`~55%` exact zeros), causing global $\mathrm{MAD} = 0$. On the positive subset (`api_calls_30d > 0`), the distribution is strongly right-skewed with heavy enterprise tails.
  - `referral_code` is high-cardinality with a large fraction of singletons, creating high unseen-category risk on future splits.
- **Target Distribution:** `churned_30d == 1` accounts for `~8.5%` of unique accounts (class ratio ~11:1).

### 2. Hypotheses & Candidate Explanations (Unverified — Require Domain Confirmation)
- *Hypothesis H1 (Conflicting Keys):* The 35 conflicting `account_id` rows likely come from an append-only billing export capturing plan upgrades without deduplicating to latest `updated_at`.
- *Hypothesis H2 (MAR Mechanism):* `company_size` appears Missing at Random conditional on `signup_channel`, likely because self-serve onboarding does not require firmographic fields whereas sales-led CRM records do.
- *Hypothesis H3 (Heavy Tail vs. Error):* Extreme upper values in `api_calls_30d` appear consistent with legitimate high-volume enterprise traffic rather than sensor errors, whereas negative `account_age_days` likely reflect clock skew or backfilled trial timestamps.

### 3. Data Risks & Modeling Constraints
- **Critical Target Leakage:** `churn_reason` is a post-outcome attribute and **must be excluded** from predictive features; keeping it would yield near-perfect artificial validation scores.
- **Split Grain Requirement:** Splitting rows randomly before deduplicating `account_id` will leak identical accounts across train and test folds. Deduplicate at the `account_id` grain (or use grouped/temporal splitting).
- **Metric & Encoding Constraints:** Accuracy is uninformative under 8.5% churn prevalence; evaluate with PR-AUC / calibrated probabilities. Do not one-hot encode `referral_code` directly without frequency/target-encoding inside CV folds.

### 4. Open Questions & Recommended Skill Handoffs
1. **Ask data owner:** Which timestamp defines the authoritative record for conflicting `account_id` rows, and what generates `-999.0` in `monthly_spend_usd` (unbilled trial vs. billing sync failure)?
2. **Hand off to `data-quality-and-validation`:** Codify Pandera/dbt assertions (`account_id` uniqueness, `account_age_days >= 0`, sentinel recast rules, allowed `industry` enum).
3. **Hand off to `model-validation-and-data-leakage-audit`:** Enforce `account_id`-grouped / temporal splits and verify `churn_reason` exclusion.
4. **Hand off to `feature-engineering`:** Design zero-inflation indicators + log transforms for `api_calls_30d` and leak-free missingness indicators for `company_size`.
