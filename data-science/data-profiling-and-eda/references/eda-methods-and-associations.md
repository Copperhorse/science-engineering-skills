# EDA Statistical Methods, Diagnostics, and Engine Selection Reference

This reference provides formulas, decision criteria, failure modes, and library comparisons for exploratory data analysis. Use it alongside `SKILL.md` when choosing missingness diagnostics, robust outlier rules, association metrics, or out-of-core execution engines.

---

## 1. Missing-Data Mechanisms (MCAR, MAR, MNAR)

Let $Y$ be the complete data matrix, $Y_{\text{obs}}$ the observed entries, $Y_{\text{mis}}$ the unobserved entries, and $M$ the binary missingness indicator matrix ($M_{ij} = 1$ if $Y_{ij}$ is missing, else $0$).

| Mechanism | Formal Condition | Practical Meaning | Diagnostic Signal in EDA |
|---|---|---|---|
| **MCAR** (Missing Completely at Random) | $P(M \mid Y_{\text{obs}}, Y_{\text{mis}}) = P(M)$ | Missingness is independent of both observed and unobserved values (e.g., uniform random packet drops). | Missingness indicator $M_j$ shows near-zero association with every observed feature $Y_{\text{obs}}$, time, and source batch. |
| **MAR** (Missing at Random) | $P(M \mid Y_{\text{obs}}, Y_{\text{mis}}) = P(M \mid Y_{\text{obs}})$ | Missingness depends on *other observed variables* (e.g., `company_size` missing mainly when `signup_channel == "self_serve"`). | Stratified missingness rates vary sharply across observed covariates, timestamps, or ingestion sources; simple classifier predicting $M_j$ from $Y_{\text{obs}}$ achieves ROC-AUC $\gg 0.5$. |
| **MNAR** (Missing Not at Random) | $P(M \mid Y_{\text{obs}}, Y_{\text{mis}})$ depends on $Y_{\text{mis}}$ | Missingness depends on the *unobserved value itself* (e.g., high earners skip income; broken sensors saturate above a threshold). | **Cannot be proven solely from observed data.** Suspect MNAR when domain knowledge, censoring patterns, or external aggregates contradict observed distributions. |

### Actionable Missingness Diagnostics
1. **Unmask sentinels first:** Never compute missingness rates before auditing sentinel tokens (see Section 2).
2. **Missingness co-occurrence matrix:** Compute pairwise correlation or Jaccard similarity of binary null indicators $M_j$ and $M_k$:
   $$J(M_j, M_k) = \frac{|M_j = 1 \cap M_k = 1|}{|M_j = 1 \cup M_k = 1|}$$
   Near-1.0 blocks usually indicate a failed upstream join, an optional form section, or a schema migration date.
3. **Temporal / batch clustering:** Plot missingness rate by ingestion date or event timestamp. Step changes indicate pipeline regressions or feature rollouts rather than random noise.
4. **Target-stratified missingness:** Compare missingness rate of feature $X$ across target classes $Y$. A large gap may be predictive signal (MAR/MNAR) *or* post-outcome leakage (e.g., a field populated only after an order ships or an account churns).

---

## 2. Sentinel Value Taxonomy

Upstream databases, legacy exports, and CSV writers frequently encode missing or special states as valid-looking literals. Audit these explicitly before computing quantiles, means, or correlations:

| Category | Common Sentinels | Detection Heuristic |
|---|---|---|
| **String nulls** | `""`, `" "`, `"NA"`, `"N/A"`, `"null"`, `"NULL"`, `"None"`, `"nan"`, `"-"`, `"?"`, `"unknown"`, `"unset"`, `"#N/A"` | Lowercase + strip whitespace; inspect top-30 values and short-string frequencies. |
| **Numeric sentinels** | `-1`, `-99`, `-999`, `-9999`, `999`, `9999`, `999999`, `2147483647` (`INT32_MAX`), `0` in strictly positive domains (age, height, price, duration) | Check extreme min/max spikes, isolated point masses at negative or power-of-10-minus-1 values, and exact value counts at boundaries. |
| **Date/Timestamp sentinels** | `1970-01-01` (Unix epoch), `1900-01-01`, `0001-01-01`, `9999-12-31`, `2099-12-31` | Inspect min/max timestamps, year frequency table, and records predating business launch or in the future. |
| **Boolean/Flag ambiguity** | `"Y"/"N"`, `"0"/"1"`, `"true"/"True"/"TRUE"`, mixed numeric and string encodings | Inspect distinct normalized values; verify whether `0` means `False` or `Unknown`. |

---

## 3. Duplicate Taxonomy & Grain Checks

Always establish the **expected grain** (what one row represents: one event, one entity-day snapshot, one line item) before counting rows or computing statistics.

1. **Exact row duplicates:** All columns identical. Cause: retry storms, non-idempotent appends, double file loads.
2. **Primary/business key duplicates with conflicting attributes:** Same key $K$ appears multiple times with different non-key values. Cause: uncollapsed Slowly Changing Dimension (SCD) history, late-arriving updates appended without upsert, or wrong assumed grain.
3. **Fan-out join duplicates:** One-to-many join accidentally multiplies rows, inflating aggregate sums and creating spurious significance in downstream analysis.
4. **Near-duplicates (entity fragmentation):** Same real-world entity split across `"Acme Inc."`, `"acme inc"`, `"Acme  Inc"` or trailing whitespace.

**Reconciliation invariant:** For any candidate key $K$:
$$N_{\text{rows}} = N_{\text{unique keys}} + N_{\text{extra identical key rows}} + N_{\text{extra conflicting key rows}}$$
Verify this identity explicitly before deduplicating; never silently run `.drop_duplicates(subset=[K])` without inspecting why conflicts exist.

---

## 4. Distribution Diagnostics & Shape Pathology

| Property | Diagnostic Measure | Practical Interpretation & Risk |
|---|---|---|
| **Skewness** | Sample skewness $g_1$ and Bowley quartile skewness $\frac{Q_3 + Q_1 - 2Q_2}{Q_3 - Q_1}$ | Bowley skewness is robust to extreme outliers. Heavy right skew ($g_1 > 1$) makes arithmetic mean and standard deviation unrepresentative; report median + IQR + p95/p99. |
| **Tail Heaviness (Kurtosis)** | Excess kurtosis $g_2$ and tail ratio $\frac{p_{99} - p_{50}}{p_{50} - p_{01}}$ | High kurtosis signals heavy tails or mixtures; Gaussian $\mu \pm 3\sigma$ rules flag far too many legitimate extreme events. |
| **Multimodality** | Histogram + ECDF inflection points + subgroup faceting | Multiple peaks usually indicate unmodeled subpopulations (e.g., SMB vs. Enterprise, weekday vs. weekend, mixed currencies/units). |
| **Zero-Inflation** | Fraction exact zero $P(X = 0)$ + conditional quantiles of $X \mid X > 0$ | Standard scaling and MAD fail when $P(X = 0) \ge 0.5$. Report zero rate and positive-subset distribution separately. |
| **Truncation / Censoring** | Boundary pile-up ($P(X = x_{\min})$ or $P(X = x_{\max})$), sudden cutoff | Examples: age capped at 90+, income top-coded at \$250k, active users right-censored at observation cutoff date. Naive averages are biased downward/upward. |

---

## 5. Outlier & Anomaly Detection Formulas

### 5.1 Tukey IQR Fence
$$\mathrm{IQR} = Q_3 - Q_1, \quad \text{Inner fences: } [Q_1 - 1.5\,\mathrm{IQR},\; Q_3 + 1.5\,\mathrm{IQR}], \quad \text{Outer fences: } [Q_1 - 3.0\,\mathrm{IQR},\; Q_3 + 3.0\,\mathrm{IQR}]$$
- **Best for:** Unimodal, roughly symmetric to moderately skewed distributions.
- **Limitation:** Flags an excessive fraction of valid observations in heavy-tailed (log-normal, Pareto) or discrete/zero-inflated data. For strictly positive right-skewed variables, apply IQR to $\log(x)$ or $\log(1 + x)$ as a diagnostic check.

### 5.2 Modified Z-Score via Median Absolute Deviation (MAD)
$$\tilde{x} = \mathrm{median}(x), \quad \mathrm{MAD} = \mathrm{median}(|x_i - \tilde{x}|), \quad M_i = \frac{0.6745\,(x_i - \tilde{x})}{\mathrm{MAD}}$$
- **Rule of thumb (Iglewicz & Hoaglin):** Flag $|M_i| > 3.5$ as potential outliers. The constant $0.6745 = \Phi^{-1}(0.75)$ scales $\mathrm{MAD}$ to match $\sigma$ under a normal distribution.
- **Zero-MAD edge case:** When $\ge 50\%$ of values equal the median (common in zero-inflated counts or coarse discrete features), $\mathrm{MAD} = 0$ and $M_i$ is undefined. Fallback options:
  1. Compute Mean Absolute Deviation $\mathrm{MeanAD} = \frac{1}{n}\sum_i |x_i - \tilde{x}|$ and use $M_i^{\text{fallback}} = \frac{x_i - \tilde{x}}{1.253314 \cdot \mathrm{MeanAD}}$, **or**
  2. Report the zero fraction separately and compute MAD on the nonzero subset $x \mid x \neq \tilde{x}$.

### 5.3 Domain Bounds vs. Statistical Outliers
Always separate:
- **Impossible values (hard data errors):** negative duration, probability $> 1$, timestamp in 2099, latitude outside $[-90, 90]$. Escalate to upstream fix or explicit quarantine rule in `data-quality-and-validation`.
- **Plausible extreme events (heavy tails):** enterprise accounts generating 500× median API traffic, whale orders, viral spikes. **Never blindly drop these**—they often dominate business revenue, risk, or fraud cost.

---

## 6. Correlation & Association Selection Matrix

| Metric | Variable Types | Captures | Formula / Range | Key Limitations & Caveats | Verified Python API |
|---|---|---|---|---|---|
| **Pearson $r$** | Continuous × Continuous | Linear association only | $r \in [-1, 1]$ | Highly sensitive to outliers, skew, and non-linear curves (can be $0$ for $y = x^2$). | `scipy.stats.pearsonr` / `df.corr(method="pearson")` |
| **Spearman $\rho$** | Continuous/Ordinal × Continuous/Ordinal | Any monotonic relationship | Pearson $r$ on ranks; $\rho \in [-1, 1]$ | Misses non-monotonic patterns (U-shapes); ties degrade power slightly. | `scipy.stats.spearmanr` |
| **Kendall $\tau_b$** | Continuous/Ordinal × Continuous/Ordinal | Concordance of pairs (handles ties) | $\tau_b \in [-1, 1]$ | $O(n \log n)$ via merge-sort; slower than Spearman on huge $n$, preferred for small $n$ or heavy ties. | `scipy.stats.kendalltau` |
| **Bias-Corrected Cramér's V ($\tilde{V}$)** | Categorical × Categorical | Nominal association strength | $\tilde{V} \in [0, 1]$ (Bergsma 2013 correction) | Uncorrected $V = \sqrt{\chi^2 / (n \cdot \min(r-1, c-1))}$ is inflated for high-cardinality tables or small $n$; always prefer bias-corrected $\tilde{V}$ or inspect table sparsity. | `scipy.stats.contingency.association(table, method="cramer")` + manual Bergsma correction |
| **Theil's U (Uncertainty Coeff.)** | Categorical × Categorical | Asymmetric uncertainty reduction $U(Y \mid X)$ | $U(Y \mid X) = \frac{I(X;Y)}{H(Y)} \in [0, 1]$ | Asymmetric (reveals functional dependencies $X \to Y$); biased upward by high cardinality without finite-sample adjustment. | Custom via `scipy.stats.entropy` / `sklearn.metrics.mutual_info_score` |
| **Correlation Ratio ($\eta^2$)** | Categorical × Continuous | Fraction of continuous variance explained by group means | $\eta^2 = \frac{\text{SS}_{\text{between}}}{\text{SS}_{\text{total}}} \in [0, 1]$ | Sensitive to outliers (mean-based); inflated when category count approaches $n$. | One-way group variance decomposition in NumPy/Polars |
| **Mutual Information (MI)** | Mixed (Continuous/Discrete) | Arbitrary linear & non-linear statistical dependence | $I(X; Y) \ge 0$ (nats or bits) | $k$-NN estimator (`n_neighbors`) has estimation variance and $O(n \log n)$ cost; subsample large datasets with fixed `random_state`; not directly comparable across scales without normalization. | `sklearn.feature_selection.mutual_info_classif` / `mutual_info_regression` |

### Bias-Corrected Cramér's V Formula (Bergsma, 2013)
For an $r \times c$ contingency table with sample size $n$ and Pearson statistic $\chi^2$:
$$\phi^2 = \frac{\chi^2}{n}, \quad \tilde{\phi}^2 = \max\!\left(0,\; \phi^2 - \frac{(r-1)(c-1)}{n-1}\right)$$
$$\tilde{r} = r - \frac{(r-1)^2}{n-1}, \quad \tilde{c} = c - \frac{(c-1)^2}{n-1}, \quad \tilde{V} = \sqrt{\frac{\tilde{\phi}^2}{\min(\tilde{r}-1,\; \tilde{c}-1)}}$$
Use $\tilde{V}$ whenever comparing categorical associations across columns with differing cardinalities.

### Correlation Is Never Causation
High observed association can arise from:
1. **Confounding:** $Z \to X$ and $Z \to Y$ (e.g., enterprise plan drives both high support usage and low churn).
2. **Reverse causality / Post-outcome leakage:** $Y \to X$ (e.g., cancellation fee or exit survey populated *after* churn).
3. **Selection / Collider bias:** Conditioning on a common effect $X \to C \leftarrow Y$ induces spurious correlation.
4. **Simpson's paradox:** Aggregate association reverses sign inside subgroups; always stratify key bivariate checks by major segments and time periods.
5. **Spurious time-series co-movement:** Two trending or seasonal series yield high Pearson $r$ without causal relation.

Hand off causal questions to `experimental-design-and-causal-inference` and formal hypothesis testing to `statistical-analysis`.

---

## 7. High-Cardinality & Class Imbalance Diagnostics

- **High-cardinality metrics:** Report `n_unique`, cardinality ratio `n_unique / n_non_null`, top-10 cumulative share, singleton rate (fraction of unique categories appearing only once, and fraction of rows they cover), and unseen-category risk (high singleton fraction implies future splits/production will encounter unseen values).
- **Class imbalance diagnostics:** Report raw counts *and* proportions for every class, minority-to-majority ratio, effective minority sample size (50 positive events in 50,000 rows behaves very differently from 50,000 positive events in 50,000,000 rows), and class prevalence over time and key entities.

---

## 8. Execution Engine Selection Matrix

| Engine | Ideal Scale & Workload | Strengths | Unsuitable Cases / Trade-offs |
|---|---|---|---|
| **Stdlib (`scripts/profile_dataset.py`)** | Quick structural triage of CSV/TSV/JSONL in zero-dependency or restricted environments | Zero external dependencies, streaming memory profile, sentinel + key-conflict checks out of the box | No Parquet support, slower than compiled engines on multi-GB files, no complex joins/plots |
| **pandas (2.2 / 2.3+)** | $\le 1\text{–}2\text{ GB}$ in-memory tabular data (rule of thumb: file size $\le \frac{1}{5}\times\text{RAM}$) | Rich ecosystem integration (`scipy`, `statsmodels`, `seaborn`, `scikit-learn`), flexible indexing | Single-threaded core, high RAM overhead (3–5× CSV size), eager execution causes OOM on large files |
| **Polars (1.x Lazy + Streaming)** | $500\text{ MB}$ to $100+\text{ GB}$ Parquet/CSV/NDJSON on single machine | Rust multi-threaded execution, predicate & projection pushdown, streaming engine (`collect(engine="streaming")` in modern 1.x; check `pl.__version__`), Arrow memory layout, strict typing | Slightly smaller plotting ecosystem (convert aggregated summary to pandas/NumPy before plotting) |
| **DuckDB (SQL Pushdown)** | Multi-GB to 100+ GB Parquet/CSV/JSON lakes, multi-file globs, complex SQL joins/window checks | Zero-copy Arrow/Polars/pandas interop, `SUMMARIZE` command, automatic out-of-core disk spilling, expressive SQL for grain/join checks | SQL-first syntax; statistical/MI estimators still require pulling aggregated/sampled arrays into Python |
| **NumPy (2.x)** | Dense numeric arrays, custom vectorized outlier/quantile/bootstrap math | Minimal memory overhead, fast BLAS/vectorized ops, deterministic `np.random.default_rng(seed)` | No native heterogeneous schema, nullable strings, or groupby ergonomics |
