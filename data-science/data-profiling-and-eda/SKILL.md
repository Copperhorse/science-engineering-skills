---
name: data-profiling-and-eda
description: Perform systematic exploratory data analysis (EDA) and structural profiling on tabular, time-indexed, or event datasets using stdlib streaming, pandas, Polars, NumPy, or DuckDB. Use when inspecting new CSV/TSV/JSONL/Parquet/SQL tables, auditing row grain and primary keys, diagnosing missingness (MCAR/MAR/MNAR) and sentinel nulls (-999, "N/A", ""), separating exact vs. conflicting key duplicates, evaluating skewed/zero-inflated/censored distributions and robust outliers (IQR/MAD), analyzing high-cardinality categories, class imbalance, and nonlinear associations (Spearman, Kendall, Cramér's V, MI), designing honest scalable visualizations, or writing facts-vs-hypotheses EDA reports. Hand off enforceable schema contracts to data-quality-and-validation, formal hypothesis tests to statistical-analysis, causal claims to experimental-design-and-causal-inference, and split/leakage audits to model-validation-and-data-leakage-audit.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-science
---

# Data Profiling and Exploratory Data Analysis (EDA)

## 1. Purpose & Scope

Discover dataset structure, grain, quality hazards, statistical distributions, subgroup heterogeneity, and leakage suspects **before** modeling, feature engineering, or codifying pipeline contracts. Keep raw data read-only and strictly separate **Observed Facts** from **Hypotheses**.

### Explicit Scope Boundaries & Handoffs
| When You Discover / Need To... | Hand Off To |
|---|---|
| Turn discovered expectations into enforceable Pandera, Great Expectations, or dbt contracts | `data-quality-and-validation` |
| Run formal hypothesis tests, confidence intervals, or regression inference | `statistical-analysis` |
| Evaluate causal claims, A/B power, confounding, or DAG identification | `experimental-design-and-causal-inference` |
| Define ML objective, loss function, and heuristic/simple baselines | `ml-problem-framing-and-baselines` |
| Build leak-free transforms, imputations, or high-cardinality encodings | `feature-engineering` |
| Audit split strategies (group/temporal) and post-outcome target leakage | `model-validation-and-data-leakage-audit` |
| Model stationarity, seasonality, ACF/PACF, and rolling-origin forecasts | `time-series-analysis-and-forecasting` |
| Independently critique final methodological rigor before publication or launch | `scientific-methodology-reviewer` |

---

## 2. When to Activate

- Onboarding an unfamiliar CSV, TSV, JSONL, Parquet, or SQL table before building pipelines or models.
- Auditing suspected data corruption, sentinel nulls, schema drift, or conflicting primary keys.
- Pre-modeling inspection of target balance, feature distributions, high-cardinality tails, and candidate leakage.
- Investigating unexpected metric shifts, subgroup anomalies, or stakeholder claims about correlations/outliers.
- Pre-checking unit of analysis, heavy tails, and missingness ahead of A/B analysis or time-series forecasting.

---

## 3. Prerequisites & Initial Inspection

Before loading any dataset into memory, inspect the runtime environment, file metadata, and sensitivity boundaries:

1. **Check hardware & installed versions:** Verify available RAM, disk space, CPU cores, and package versions (`python3 -c "import pandas, polars, scipy; print(pandas.__version__, polars.__version__, scipy.__version__)"`) before choosing an engine or calling version-sensitive APIs.
2. **Verify file size & read-only access:** Compare on-disk size against available RAM (plain CSV expands 3–5× in pandas; compressed Parquet can expand 5–15×). Never overwrite raw source files during EDA.
3. **Establish expected grain & data dictionary:** Confirm what one row represents (event, entity-day snapshot, line item), candidate primary key, event timestamp vs. ingestion timestamp, and target definition.
4. **Screen for PII before printing rows:** Check column names (`email`, `ssn`, `phone`, `address`, `token`) and avoid printing raw sensitive records into notebooks, terminals, or reports.
5. **Run zero-dependency triage first when packages are absent or files are unfamiliar:** Execute [scripts/profile_dataset.py](scripts/profile_dataset.py) on CSV/TSV/JSONL (including `.gz`) to get immediate streaming shape, sentinel, duplicate, cardinality, and quantile diagnostics.

---

## 4. Decision-Making Framework

### Execution Engine Selection
| Dataset Scale & Context | Preferred Engine | Avoid / Trade-off |
|---|---|---|
| Restricted env / quick CSV, TSV, JSONL triage | [scripts/profile_dataset.py](scripts/profile_dataset.py) (stdlib) | No Parquet support; slower than Rust/C++ on multi-GB files. |
| File size $\le \frac{1}{5}\times\text{RAM}$ (typically $< 1\text{–}2\text{ GB}$), rich stats/plotting | `pandas` (2.2/2.3+) + `SciPy` / `NumPy` | Avoid eager loads near RAM limit; never use chained assignment. |
| $500\text{ MB}$ to $100+\text{ GB}$ Parquet/CSV/NDJSON on 1 machine | `Polars` 1.x LazyFrame (`scan_*` + streaming) | Convert only aggregated summaries or bounded samples to pandas for plotting. |
| Multi-file Parquet lakes, complex SQL joins/window grain checks | `DuckDB` SQL pushdown (`SUMMARIZE`, `read_parquet`) | Pull compact aggregates/samples into Python for MI or bespoke stats. |

### Method & Visualization Routing
- **Formulas & diagnostic criteria** (MCAR/MAR/MNAR, sentinel taxonomy, zero-MAD fallback, bias-corrected Cramér's V, mutual information, full engine trade-offs): open [references/eda-methods-and-associations.md](references/eda-methods-and-associations.md) before selecting statistical metrics or outlier rules.
- **Chart selection & 1M+ row plotting** (ECDF vs. histogram, box+strip vs. violin, hexbin/2D pre-aggregation, perceptual pitfalls): open [references/visualization-selection-guide.md](references/visualization-selection-guide.md) before generating plots.

---

## 5. Step-by-Step EDA Workflow

Follow this 7-stage sequence; do not jump to bivariate correlations or modeling before clearing Stages 1–3.

1. **Structural & Grain Audit:** Measure exact row/column counts, physical & in-memory footprint, inferred vs. stored dtypes (watch numeric columns parsed as `object`/string), timestamp min/max/timezone/gaps, and candidate key uniqueness. *Completion check:* expected grain confirmed or discrepancy documented.
2. **Sentinel & Missingness Audit:** Scan for string sentinels (`""`, `"NA"`, `"N/A"`, `"null"`, `"-"`, `"unknown"`) and numeric/date sentinels (`-999`, `9999`, `1970-01-01`, `0` in strictly positive fields). Compute effective missingness rates, missingness co-occurrence, temporal missingness shifts, and stratified missingness by subgroup/target to distinguish MCAR, MAR, and suspected MNAR.
3. **Duplicate & Entity Integrity Check:** Separate **exact row duplicates** from **business-key duplicates with conflicting attributes**. Verify the reconciliation identity: `total_rows == unique_keys + identical_key_dupes + conflicting_key_dupes + null_key_rows`. Never silently drop duplicates without recording the cause.
4. **Univariate Distributions & Robust Outliers:** For every numeric feature, compute `min`, `p01`, `p05`, `p25`, `p50`, `p75`, `p95`, `p99`, `max`, zero fraction, negative count, skewness, and kurtosis. Check for multimodality, zero-inflation, and boundary censoring/truncation. Flag anomalies using domain bounds, Tukey IQR, and MAD modified Z-score ($|M_i| > 3.5$; use positive-subset MAD or MeanAD if $\mathrm{MAD} = 0$). Separate **impossible errors** from **legitimate heavy-tail events**.
5. **Categorical, High-Cardinality & Target Analysis:** Audit `n_unique`, casing/whitespace fragmentation, top-$K$ coverage, and singleton fraction (unseen-category risk). For classification targets, report raw counts, proportions, imbalance ratio, effective minority sample size, and prevalence stability over time and major segments.
6. **Bivariate & Multivariate Exploration:** Pair linear (`Pearson`) with rank (`Spearman`/`Kendall`) and nonlinear (`MI`, bias-corrected `Cramér's V`, `η²`) measures. Stratify top relationships by cohort/time to catch Simpson's paradox. Flag near-perfect associations or target-only non-null fields as **post-outcome leakage suspects**. Never state causal claims from observational association.
7. **Synthesize Facts-vs-Hypotheses Report:** Produce the structured EDA deliverable (Section 11) and route confirmed constraints and open risks to the appropriate downstream skill.

---

## 6. Technical Implementation

### A. Zero-Dependency Streaming Triage (CSV / TSV / JSONL / `.gz`)
```bash
python3 scripts/profile_dataset.py data/orders.csv.gz \
  --key-cols order_id \
  --extra-numeric-sentinels -1 \
  --max-rows 500000 \
  --json > /tmp/orders_profile.json
```

### B. Polars 1.x Lazy Streaming Structural, Sentinel & Key-Conflict Audit
```python
import polars as pl

# Check pl.__version__; Polars >= 1.25 uses engine="streaming" (older 1.x used streaming=True)
lf = pl.scan_parquet("data/orders/*.parquet")

# 1. Grain & conflicting business-key check (lazy pushdown, low RAM)
key_conflicts = (
    lf.group_by("order_id")
    .agg(pl.len().alias("n_rows"), pl.n_unique("amount_usd").alias("n_amounts"))
    .filter(pl.col("n_rows") > 1)
    .select(
        pl.len().alias("duplicated_keys"),
        (pl.col("n_amounts") > 1).sum().alias("conflicting_keys"),
    )
    .collect(engine="streaming")
)

# 2. Sentinel audit before summary statistics (read-only recast)
sentinels = ["", "na", "n/a", "null", "none", "unknown"]
summary = (
    lf.select(["amount_usd", "country", "churned"])
    .with_columns(
        pl.when(pl.col("amount_usd") == -999.0).then(None).otherwise(pl.col("amount_usd")).alias("amount_clean"),
        pl.when(pl.col("country").str.strip_chars().str.to_lowercase().is_in(sentinels))
        .then(None)
        .otherwise(pl.col("country"))
        .alias("country_clean"),
    )
    .select(
        pl.len().alias("rows"),
        (pl.col("amount_usd") == -999.0).sum().alias("amount_neg999"),
        pl.col("amount_clean").null_count().alias("amount_eff_nulls"),
        pl.col("amount_clean").quantile(0.50).alias("amount_p50"),
        pl.col("amount_clean").quantile(0.99).alias("amount_p99"),
        pl.col("country_clean").n_unique().alias("country_n_unique"),
    )
    .collect(engine="streaming")
)
```

### C. Robust Outlier (MAD with Zero-MAD Guard) & Association Check (`pandas` 2.2+ / `SciPy` 1.14+)
```python
import numpy as np
import pandas as pd
from scipy import stats

def mad_outlier_mask(values: pd.Series, threshold: float = 3.5) -> tuple[pd.Series, str]:
    x = values.dropna().to_numpy(dtype=np.float64)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad > 0.0:
        mod_z = 0.6745 * np.abs(values - med) / mad
        return mod_z > threshold, "mad"
    mean_ad = np.mean(np.abs(x - med))
    if mean_ad == 0.0:
        return pd.Series(False, index=values.index), "constant"
    mod_z = np.abs(values - med) / (1.253314 * mean_ad)
    return mod_z > threshold, "mean_ad_fallback"

# Pair Pearson and Spearman to surface nonlinearity or outlier-driven correlation
valid = df.loc[:, ["amount_clean", "items_count"]].dropna()
r_val = stats.pearsonr(valid["amount_clean"], valid["items_count"]).statistic
rho_val = stats.spearmanr(valid["amount_clean"], valid["items_count"]).statistic
```

### D. Multi-GB SQL Pushdown via DuckDB
```python
import duckdb

con = duckdb.connect()
profile = con.sql("SUMMARIZE SELECT * FROM read_parquet('data/orders/*.parquet')").pl()
```

For a complete executable walkthrough—including synthetic dataset generation, Polars + SciPy profiling, bias-corrected Cramér's V, and a formatted Facts-vs-Hypotheses report—open [examples/structured-eda-workflow.md](examples/structured-eda-workflow.md).

---

## 7. Validation & Quality Assurance

An EDA script exiting with code `0` does not validate its findings. Confirm every item before reporting:

- **Row reconciliation:** `rows_profiled` matches source file/table count (or explicit sampling fraction, method, and seed are logged).
- **Sentinel-first stats:** Means, quantiles, and correlations were computed *after* unmasking discovered sentinels (or raw vs. unmasked deltas are explicitly shown).
- **Duplicate reconciliation:** Exact duplicates and conflicting key duplicates are counted separately and sum cleanly with unique keys.
- **Sample stability:** When profiling a subsample, compare key quantiles and missingness rates across two independent seeds or against a full-scan aggregate to confirm representativeness.
- **Subgroup/time slice check:** Confirm key associations hold across major cohorts and time windows (guards against Simpson's paradox and temporal regime shifts).

---

## 8. Failure Modes & Troubleshooting

| Symptom | Root Cause | Diagnostic & Fix |
|---|---|---|
| Numeric column loads as `object`/string | Embedded commas (`"1,200"`), currency symbols, or `"N/A"` tokens | Inspect non-numeric tokens via regex/type breakdown; recast sentinels before casting numeric. |
| Huge discrepancy between mean and median, or tiny Pearson $r$ vs. high Spearman $\rho$ | Sentinel spikes (`-999`), heavy tails, or nonlinear monotonic trend | Check min/max spikes and p01–p99; report median/IQR and rank/MI associations. |
| `MAD == 0` divides by zero or flags all nonzero points | $\ge 50\%$ of values identical (zero-inflation or coarse integers) | Report zero rate separately; compute MAD on nonzero subset or use `MeanAD` fallback. |
| Suspiciously strong feature ($r > 0.9$ or AUC $> 0.98$) | Post-outcome leakage column, target proxy, or duplicate entities | Stratify feature missingness & timestamps by target; inspect business generation time. |
| Out-of-Memory crash on CSV/Parquet load | Eager pandas ingestion exceeding RAM (3–5× CSV expansion) | Switch to Polars `scan_*` streaming or DuckDB SQL pushdown with column pruning. |
| Global positive correlation contradicts domain intuition | Confounding or Simpson's paradox across segments/time | Facet scatter/summary statistics by cohort, plan tier, region, and month. |

---

## 9. Performance & Resource Optimization

- **Push projection and aggregation down:** Read only needed columns (`columns=[...]` / `.select(...)`) and aggregate inside Polars LazyFrame or DuckDB before pulling results into Python.
- **Avoid Python row loops:** Use vectorized Polars/NumPy expressions or SQL; if pure Python is required, stream line-by-line with bounded memory caps (`--max-cardinality-track`, `--max-unique-hashes`, reservoir quantiles).
- **Bound expensive estimators:** Mutual information (`mutual_info_classif`) and Kendall's $\tau$ scale superlinearly; run on a documented deterministic sample (e.g., 50k–100k rows, fixed seed) for multi-million-row tables.
- **Scalable plotting:** Never pass $> 10^5$ raw points to scatter/strip plots. Pre-aggregate histograms/2D density grids in Polars/DuckDB or use deterministic stratified sampling with `plt.close(fig)` after saving (see [references/visualization-selection-guide.md](references/visualization-selection-guide.md)).

---

## 10. Security, Privacy & Responsible Engineering

- **PII minimization:** Never paste raw emails, SSNs, phone numbers, credentials, or user free-text containing PII into reports, logs, or commit-tracked notebooks. Mask or hash sensitive fields (note: `scripts/profile_dataset.py` redacts email/SSN patterns by default).
- **Untrusted data handling:** Treat CSV/JSON/Parquet inputs as untrusted; neutralize CSV formula injection (`=`, `+`, `-`, `@` prefixes) when exporting spreadsheet summaries, use UTF-8 error handling, and **never** deserialize untrusted `.pkl` datasets via `pickle`.
- **Fairness & representation checks:** When data concerns people, check coverage gaps, missingness disparities, and base-rate differences across demographic or geographic groups without introducing unjustified protected-attribute proxies.

---

## 11. Output Expectations

Every EDA deliverable must contain:

1. **Scope & Reproducibility Header:** Source path/table, snapshot date or hash, exact row/column counts, full-scan vs. sampled flag (with seed & fraction), and library versions.
2. **Observed Facts:** Concrete measured metrics (grain & duplicate counts, null + sentinel rates, quantiles/zero rates, anomaly counts, cardinality tail, class balance, association table, key plots).
3. **Hypotheses & Candidate Explanations:** Clearly separated, explicitly labeled as unverified hypotheses requiring domain confirmation or formal statistical/causal testing.
4. **Data Risks & Modeling Constraints:** Leakage suspects, censoring/truncation, unseen-category risk, recommended split grain, and baseline metric implications.
5. **Open Questions & Handoff Actions:** Specific questions for data owners and concrete handoffs (e.g., schema assertions for `data-quality-and-validation`).

---

## 12. References

### Bundled Skill Resources
- [references/eda-methods-and-associations.md](references/eda-methods-and-associations.md) — Open when selecting MCAR/MAR/MNAR diagnostics, sentinel rules, IQR/MAD outlier formulas, correlation/association metrics (including bias-corrected Cramér's V and MI), or choosing between pandas, Polars, DuckDB, and NumPy.
- [references/visualization-selection-guide.md](references/visualization-selection-guide.md) — Open when selecting EDA chart types, preventing perceptual pitfalls, or implementing out-of-core plotting for 1M+ rows.
- [examples/structured-eda-workflow.md](examples/structured-eda-workflow.md) — Open for a complete executable Polars + pandas + SciPy EDA script and a model Facts-vs-Hypotheses report.
- [scripts/profile_dataset.py](scripts/profile_dataset.py) — Run for zero-dependency streaming structural profiling of CSV, TSV, and JSONL files (supports `.gz`, sentinels, conflicting key duplicates, bounded cardinality, and quantiles).

### Verified Official Documentation
- pandas Documentation (2.2/2.3+): https://pandas.pydata.org/docs/
- Polars User Guide & API (1.x): https://docs.pola.rs/
- NumPy Documentation (2.x): https://numpy.org/doc/stable/
- SciPy Stats & Contingency API (1.14+): https://docs.scipy.org/doc/scipy/reference/stats.html
- scikit-learn Feature Selection (Mutual Information): https://scikit-learn.org/stable/modules/feature_selection.html
- DuckDB Python & Summarization Docs: https://duckdb.org/docs/
