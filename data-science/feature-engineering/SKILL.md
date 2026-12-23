---
name: feature-engineering
description: Designs leak-free, model-family-aware feature representations for tabular, temporal, and mixed-type ML datasets. Covers numerical transformations (log1p, Yeo-Johnson, Box-Cox, quantile, splines, winsorization), scaling, low- and high-cardinality categorical encoding (OneHotEncoder with min_frequency, Ordinal, Frequency, out-of-fold TargetEncoder, FeatureHasher), missingness strategies and indicators, cyclical and calendar datetime features, TF-IDF + SVD text baselines, lagged rolling/expanding group aggregations, and CV-scoped feature selection inside scikit-learn Pipeline/ColumnTransformer. Activate when engineering features, fixing preprocessing leakage, or optimizing representations; hand off CV split auditing to model-validation-and-data-leakage-audit and estimator tuning to scikit-learn-model-development.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-science
---

# Feature Engineering

## Purpose & Scope

Design minimal, domain-grounded, leak-free feature transformations matched to the target model family and serving constraints. Every stateful transformer (scaler, imputer, encoder, vectorizer, feature selector) is fit strictly on training partitions inside a reproducible `Pipeline`/`ColumnTransformer` or fold-scoped routine.

**Scope Boundaries & Handoffs:**
- **Upstream:** Use `data-profiling-and-eda` to discover distributions, missingness, and anomalies; `data-quality-and-validation` to lock schema contracts; `ml-problem-framing-and-baselines` to fix target definition, loss, and baseline benchmarks before engineering features.
- **Downstream / Adjacent:** Hand off split design and full leakage audits to `model-validation-and-data-leakage-audit`; estimator selection, hyperparameter search, and persistence to `scikit-learn-model-development`; dedicated forecasting models (ETS/SARIMA/prediction intervals) to `time-series-analysis-and-forecasting`; subgroup/SHAP error diagnostics to `model-error-analysis-and-interpretability`.

---

## When to Activate

- Transforming raw tabular, timestamped, grouped, or mixed text/tabular columns into model-ready matrices.
- Choosing different preprocessing paths for linear/distance/neural models versus tree ensembles (GBDTs).
- Encoding high-cardinality categoricals (`merchant_id`, `zip_code`, `user_agent`) or rare categories without overfitting.
- Constructing lagged rolling, expanding, or point-in-time entity/group aggregations without lookahead leakage.
- Adding missingness indicators, cyclical time encodings, ratios/interactions, or TF-IDF + SVD text baselines.
- Pruning collinear, zero-variance, or noisy features inside cross-validation folds.
- Auditing or refactoring pipelines suspected of train/test preprocessing leakage (global scaling, imputation, target encoding, or feature selection).

---

## Prerequisites & Initial Inspection

Inspect data structure, serving availability, and local runtime before writing transforms:

1. **Schema & Cardinality:** Column dtypes, unique counts, rare-level tails, exact value ranges (negatives/zeros block Box-Cox and `log1p`).
2. **Missingness Mechanism:** Null rates per column and whether missingness correlates with the target (MNAR/MAR requires indicators).
3. **Entity & Temporal Keys:** Entity IDs, event timestamps, timezone/UTC consistency, and label maturity delay ($\Delta_{\text{label}}$ between prediction time and outcome availability).
4. **Target & Model Family:** Regression vs. classification, class imbalance, and candidate model families (Linear/GLM, GBDT, kNN/SVM, NN).
5. **Runtime & Serving Budget:** Check CPU/RAM, sparse matrix support, latency SLA, and installed library versions:

```python
import numpy as np, pandas as pd, sklearn
print(f"numpy={np.__version__}, pandas={pd.__version__}, sklearn={sklearn.__version__}")
```

*(Baseline assumptions: Python 3.11+, NumPy 2.x, pandas 2.2+, scikit-learn 1.5+ with `TargetEncoder`, `OneHotEncoder(min_frequency=...)`, and `sparse_output`.)*

---

## Decision-Making Framework

Choose transforms by **model family** and **feature type**—avoid unnecessary transforms (e.g., scaling monotonic features for GBDTs). For full math, regularization formulas, and edge cases, open [references/encoding-and-transformation-matrix.md](references/encoding-and-transformation-matrix.md).

| Feature Type | Linear / GLM / Logistic | GBDT (`HistGradientBoosting` / LightGBM / XGBoost) | kNN / SVM / Neural Nets | Unsuitable / Watch-Outs |
|---|---|---|---|---|
| **Skewed Numeric** | `log1p` ($x \ge 0$), `PowerTransformer("yeo-johnson")`, or `SplineTransformer` | Usually raw; optional winsorization only if extreme errors hurt leaf averages | `PowerTransformer` or `QuantileTransformer(output_distribution="normal")` | Box-Cox fails on $x \le 0$; `QuantileTransformer` distorts linear distances |
| **Feature Scaling** | **Required** (`StandardScaler` or `RobustScaler` with outliers) | **Not needed** (invariant to monotonic transforms) | **Required** (`StandardScaler` / `RobustScaler` / `MinMaxScaler`) | Never fit scalers before train/val split |
| **Low-Card Categorical** ($\le 15$–$30$ levels) | `OneHotEncoder(handle_unknown="ignore", min_frequency=...)` | Native categorical support or `OrdinalEncoder`; OHE fine for $\le 20$ levels | `OneHotEncoder` (or learned embeddings for NN) | High-cardinality OHE explodes sparse/dense width |
| **High-Card Categorical** ($> 30$ levels) | Out-of-fold `TargetEncoder(smooth="auto", cv=5)` + frequency/count | Out-of-fold `TargetEncoder`, frequency encoding, or native GBDT categorical splits | Out-of-fold `TargetEncoder` or `FeatureHasher` (for $10^4$+ streaming IDs) | Raw global mean target encoding causes severe overfitting/leakage |
| **Ordered Categorical** | `OrdinalEncoder(categories=[ordered_levels])` | `OrdinalEncoder(categories=[ordered_levels])` | `OrdinalEncoder` + scaling | Never use arbitrary alphabetical ordinal integers for nominal categories in linear/NN models |
| **Missing Values** | `SimpleImputer(strategy="median"/"most_frequent", add_indicator=True)` | Native NaN handling + explicit indicator only if missingness has structural meaning | `SimpleImputer(..., add_indicator=True)`; `KNNImputer`/`IterativeImputer` only on small datasets | `IterativeImputer` is $O(p^2 n)$ and fragile to drift; never impute with target |
| **Datetime** | UTC normalize + cyclical $\sin/\cos$ + elapsed duration + holiday/business-day flags | UTC normalize + integer components (`hour`, `dayofweek`, `day`) + elapsed duration | UTC normalize + cyclical $\sin/\cos$ + scaled elapsed duration | Cyclical $\sin/\cos$ needs 2 splits per axis in trees; naive local timestamps break at DST |
| **Short Free Text** | `TfidfVectorizer(ngram_range=(1,2), min_df=5)` (sparse) + length/token features | `TfidfVectorizer` + `TruncatedSVD(n_components=16..64)` + structural features | `TfidfVectorizer` + `TruncatedSVD` baseline before dense embeddings | Avoid heavy transformer embeddings until sparse lexical baseline is measured |
| **Interactions & Ratios** | Explicit domain ratios + selective `PolynomialFeatures(degree=2)` + L2/ElasticNet | Explicit domain ratios/differences (trees struggle with diagonal ratios like $a/b$) | Explicit ratios + regularization | Blind degree-2/3 polynomials cause $O(p^2)$ blowup and multicollinearity |

---

## Step-by-Step Workflow

Follow this ordered loop; stop adding features once CV gain falls within fold noise:

1. **Lock Split & Baseline First:** Establish the DGP-appropriate split (stratified, group, or chronological) and compute a minimal baseline model using raw/minimally imputed features. Record primary CV metric mean and spread.
2. **Audit Point-in-Time Availability:** Drop post-outcome columns, target proxies, and direct identifiers (`user_id`, `ssn`, `email`). Verify every candidate feature is observable at prediction time $t$.
3. **Engineer Stateless & Temporal/Group Features Safely:**
   - Compute deterministic row-wise domain features (ratios with safe denominator $\max(d, \epsilon)$, log flags, UTC datetime parts).
   - For entity rolling/expanding windows and point-in-time joins, enforce strict causal boundaries (`.shift(1)` or `closed="left"`, plus label maturity lag $\Delta_{\text{label}}$). Open [references/leak-free-temporal-and-group-features.md](references/leak-free-temporal-and-group-features.md) before writing grouped or time-window code.
4. **Assemble Model-Specific `ColumnTransformer`:** Route numerical, low-card categorical, high-card categorical, datetime, and text columns to separate branches inside a scikit-learn `Pipeline`. Fit only on `X_train, y_train`.
5. **Run CV-Scoped Feature Selection (If Needed):**
   - Step 5a (unsupervised, inside fold): `VarianceThreshold(0.0)` and pairwise correlation pruning ($|r| > 0.95$) for linear models.
   - Step 5b (supervised, strictly inside CV folds): L1/ElasticNet `SelectFromModel`, validation-fold `permutation_importance`, or `RFECV`. Never run feature selection on the full dataset before CV.
6. **Ablate Incrementally Against Baseline:** Add feature groups one block at a time (e.g., `+datetime`, `+high_card_TE`, `+lag_rolling`, `+text_svd`). Keep only blocks that improve CV mean beyond fold standard error and meet serving latency/complexity budgets.
7. **Stress-Test & Freeze:** Run edge-case checks (unseen categories, all-null columns, extreme values, future-perturbation test) before handing off to `model-validation-and-data-leakage-audit` and `scikit-learn-model-development`.

---

## Technical Implementation

### 1. Leak-Free Mixed-Type `ColumnTransformer` + `Pipeline`

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PowerTransformer,
    RobustScaler,
    TargetEncoder,
)

def extract_utc_cyclical(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df.iloc[:, 0], utc=True)
    hour = ts.dt.hour + ts.dt.minute / 60.0
    dow = ts.dt.dayofweek
    return pd.DataFrame(
        {
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "is_weekend": (dow >= 5).astype(np.float32),
        },
        index=df.index,
    )

num_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ("power", PowerTransformer(method="yeo-johnson", standardize=False)),
    ("scale", RobustScaler()),
])
low_cat_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=True)),
])
high_cat_pipe = Pipeline([
    ("target_enc", TargetEncoder(smooth="auto", cv=5, target_type="binary", random_state=42)),
    ("scale", RobustScaler()),
])
text_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2000, min_df=5, sublinear_tf=True)),
    ("svd", TruncatedSVD(n_components=16, random_state=42)),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_pipe, ["amount", "account_age_days"]),
        ("low_cat", low_cat_pipe, ["channel", "device_os"]),
        ("high_cat", high_cat_pipe, ["merchant_id"]),
        ("dt", FunctionTransformer(extract_utc_cyclical, validate=False), ["event_ts"]),
        ("text", text_pipe, "memo_text"),  # 1D column selector for TfidfVectorizer
    ],
    remainder="drop",
)
model_pipe = Pipeline([("prep", preprocessor), ("clf", LogisticRegression(max_iter=1000))])
```

*(Note: `TargetEncoder` performs internal cross-fitting during `fit_transform` on training data and applies full-train smoothed priors during `transform`. For a complete end-to-end executable script comparing Linear vs. `HistGradientBoostingClassifier` with custom `get_feature_names_out()`, see [examples/sklearn-feature-pipeline.md](examples/sklearn-feature-pipeline.md).)*

### 2. Strictly Lagged Rolling Entity Aggregations

```python
def add_lagged_spend_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["customer_id", "event_ts"]).copy()
    grp = out.groupby("customer_id", sort=False)["amount"]
    out["prev_3_mean_amt"] = grp.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    out["prev_3_cnt"] = grp.transform(lambda s: s.shift(1).rolling(3, min_periods=1).count()).fillna(0.0)
    out["amt_vs_prev_3_ratio"] = out["amount"] / (out["prev_3_mean_amt"].fillna(out["amount"]) + 1e-6)
    return out
```

*(For time-window `closed="left"` traps, simultaneous timestamps, `merge_asof`, and label-maturity delays, open [references/leak-free-temporal-and-group-features.md](references/leak-free-temporal-and-group-features.md).)*

---

## Validation & Quality Assurance

Run these automated checks before claiming a feature pipeline is valid:

1. **Train-Only Fit Invariance:** Fit `preprocessor` on `X_train, y_train`, transform `X_val` once, then replace `X_val` with shuffled/perturbed rows and re-transform the original `X_val`—outputs must be bitwise identical (proves no test-batch statistics leak).
2. **Future-Perturbation Check (Temporal Features):** Corrupt all feature values and targets for timestamps $t > t_0$ (e.g., set to `1e9` or invert labels), recompute temporal/group features, and assert all rows with $t \le t_0$ are identical to the uncorrupted run.
3. **Edge-Case & Drift Resilience:** Pass synthetic validation batches containing (a) unseen categories in every categorical column, (b) `NaN` in every numerical/categorical/text column, (c) negative/zero values in skewed numerics, and (d) empty strings in text—verify zero crashes and zero unexpected `NaN`/`inf` outputs.
4. **CV-Scoped Selection Check:** Verify feature selection runs inside `cross_validate` (nested inside `Pipeline`), never outside. Compare permutation importance on validation folds vs. training folds to spot overfit high-cardinality features.
5. **Ablation Proof:** Report exact CV score deltas (mean ± std across identical folds) for engineered features vs. the raw baseline.

---

## Failure Modes & Troubleshooting

| Symptom | Root Cause | Diagnostic & Fix |
|---|---|---|
| High CV score, sharp drop on holdout/production | Global scaling, imputation, target encoding, or feature selection fit before splitting | Inspect where `.fit()` / `.fit_transform()` is called; wrap all stateful transforms inside `Pipeline` + `ColumnTransformer`; use `TargetEncoder(cv=5)` |
| Near-perfect validation AUC on temporal data | Rolling/expanding aggregation or `merge_asof` includes current row or future label | Run Future-Perturbation Test; enforce `.shift(1)`, `closed="left"`, `allow_exact_matches=False`, and `outcome_known_ts <= prediction_ts` |
| MemoryError or 100x slowdown on `OneHotEncoder` | High-cardinality column passed to OHE without cap, or coerced to dense array | Inspect `nunique()`; route $>30$-level columns to `TargetEncoder`/`FeatureHasher` or set `min_frequency` / `max_categories` and keep `sparse_output=True` |
| `ValueError` or `-inf`/`NaN` after `log1p`/Box-Cox | Negative values ($x \le -1$ for `log1p`, $x \le 0$ for Box-Cox) in val/prod | Check `min()` and domain bounds; switch to `PowerTransformer("yeo-johnson")` or clip to domain lower bound inside pipeline |
| Unstable linear coefficients / huge weights | Unscaled features or collinear polynomials/ratios | Inspect VIF / correlation matrix; apply `RobustScaler` + L2/ElasticNet; prune redundant pairs ($|r|>0.95$) inside CV |
| Missingness indicator dominates importance suspiciously | Missingness caused by post-outcome logging artifact (e.g., `cancel_reason` null iff not canceled) | Audit data-generating pipeline; drop leaky column AND its indicator |
| Silent 1-hour shifts in hourly features | Timezone-naive timestamps spanning Daylight Saving Time transitions | Normalize to UTC (`pd.to_datetime(..., utc=True)`) before extracting parts or differences |

---

## Performance & Resource Optimization

- **Preserve Sparsity:** Keep `OneHotEncoder(sparse_output=True)` and `TfidfVectorizer` sparse; set `ColumnTransformer(sparse_threshold=0.3)` and use solvers supporting sparse CSR (`LogisticRegression(solver="lbfgs"/"saga")`, `Ridge`, `LinearSVC`, LightGBM).
- **Bound Cardinality & Memory:** Cap OHE with `min_frequency` / `max_categories`; use `FeatureHasher(n_features=2**10, input_type="string")` for streaming $10^5$+ IDs on constrained RAM; cast dense numeric outputs to `float32` (halves RAM vs. `float64`).
- **Push Heavy Aggregations Down:** For $>10^6$ rows, compute lagged group/window features in SQL (`ROWS BETWEEN ... PRECEDING AND 1 PRECEDING`) or Polars LazyFrame (`sort` + `shift(1)` + `rolling_*` / `join_asof`) rather than pandas `.groupby().apply()` Python loops.
- **Avoid Expensive Imputers at Scale:** Prefer `SimpleImputer(add_indicator=True)` or native GBDT NaN handling over `KNNImputer` ($O(n^2 p)$) or `IterativeImputer` on large or low-latency serving datasets.

---

## Security, Privacy & Responsible Engineering

- **Exclude Direct PII & Identifiers:** Strip names, emails, SSNs, IPs, and raw account numbers before encoding. Hashing PII (`FeatureHasher`) is **not** anonymization—dictionary/rainbow attacks recover low-entropy identifiers.
- **Rare-Category Re-Identification:** High-cardinality OHE or unregularized target encoding of singleton levels (e.g., exact zip+occupation) memorizes individual records. Enforce `min_frequency` grouping and empirical Bayes smoothing.
- **Proxy & Fairness Auditing:** Engineered geographic, temporal, or text features can act as proxies for protected attributes; log derived feature lineage so `model-error-analysis-and-interpretability` can audit subgroup disparities.
- **Safe Text Regex & Deserialization:** Avoid catastrophic backtracking (ReDoS) regexes on untrusted free text. Never load untrusted `pickle`/`joblib` pipeline artifacts—prefer versioned transform code + safe parameter formats (`skops.io`, ONNX, or JSON configs).

---

## Output Expectations

Every feature-engineering deliverable should provide:

1. **Feature Specification Table:** Column name, source inputs, transform rule, stateful vs. stateless, model-family target, and serving-time availability confirmation.
2. **Executable Leak-Free Pipeline:** Self-contained `ColumnTransformer`/`Pipeline` (plus causal SQL/pandas/Polars pre-aggregation code if temporal/grouped) with pinned random seeds.
3. **Ablation & Verification Summary:** CV metric mean ± std for baseline vs. each added feature block across identical folds, plus pass/fail output for unseen-category, null, and future-perturbation checks.
4. **Explicit Limitations & Assumptions:** Cold-start behavior for unseen entities, assumed label-maturity lag $\Delta_{\text{label}}$, drift-sensitive encodings, and serving latency/memory caveats.

---

## References

**Bundled Skill References (open on demand):**
- [references/encoding-and-transformation-matrix.md](references/encoding-and-transformation-matrix.md) — Open when selecting transforms across model families (Linear vs. GBDT vs. kNN/SVM vs. NN), tuning `TargetEncoder` smoothing/cross-fitting, sizing `FeatureHasher`, or configuring CV-scoped feature selection.
- [references/leak-free-temporal-and-group-features.md](references/leak-free-temporal-and-group-features.md) — Open when building point-in-time joins (`merge_asof`/SQL `LATERAL`), lagged rolling/expanding windows, simultaneous-timestamp guards, or target-conditioned entity history with label maturity delays.
- [examples/sklearn-feature-pipeline.md](examples/sklearn-feature-pipeline.md) — Open for a complete executable scikit-learn `ColumnTransformer` + `Pipeline` worked example comparing Linear vs. `HistGradientBoostingClassifier` with cyclical datetimes, `TargetEncoder`, missing indicators, TF-IDF + SVD, lagged spend features, and leakage tests.

**Verified Official Documentation:**
- scikit-learn Preprocessing, Imputation & Composition: https://scikit-learn.org/stable/modules/preprocessing.html
- scikit-learn `TargetEncoder` User Guide: https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder
- scikit-learn Feature Selection & Common Pitfalls (Leakage): https://scikit-learn.org/stable/common_pitfalls.html
- pandas Time Series / Windowing & `merge_asof`: https://pandas.pydata.org/docs/user_guide/window.html
- Polars Expressions & Window Functions: https://docs.pola.rs/user-guide/expressions/window-functions/
