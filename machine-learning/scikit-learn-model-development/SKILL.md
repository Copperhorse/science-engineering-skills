---
name: scikit-learn-model-development
description: Develops leak-free, reproducible tabular ML workflows in scikit-learn (1.5–1.7+). Covers Estimator/Transformer APIs (BaseEstimator, TransformerMixin, check_is_fitted, __sklearn_tags__, set_output), Pipeline/ColumnTransformer/TransformedTargetRegressor, tabular model selection (Linear/Ridge/Lasso/LogisticRegression, HistGradientBoosting, RandomForest/ExtraTrees, SGD partial_fit, SVM/kNN), CV and tuning (cross_validate, RandomizedSearchCV, HalvingRandomSearchCV, groups=, avoiding nested n_jobs oversubscription), Voting/Stacking ensembles, and safe persistence (skops.io vs joblib, version pinning). Activate when building, tuning, ensembling, or persisting scikit-learn models; hand off leakage audits to model-validation-and-data-leakage-audit, calibration/thresholds to model-evaluation-and-threshold-optimization, and deep learning to pytorch-model-development.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: machine-learning
---

# Scikit-Learn Model Development

## Purpose & Scope

Build minimal, leak-free, reproducible tabular machine learning models using scikit-learn's Estimator, Transformer, and Pipeline APIs. Every preprocessing step, target transformation, hyperparameter search, ensemble, and serialized artifact must obey strict train/validation separation, explicit resource limits, and versioned persistence.

**Scope Boundaries & Handoffs:**
- **Upstream:** Use `data-profiling-and-eda` and `data-quality-and-validation` to inspect and lock schemas; `ml-problem-framing-and-baselines` to define the objective and non-ML baseline; `feature-engineering` to design domain features and encodings; `model-validation-and-data-leakage-audit` to choose split strategies (stratified, group, temporal) and audit for leakage.
- **Downstream / Adjacent:** Hand off metric selection, probability calibration (`CalibratedClassifierCV`), and threshold optimization (`TunedThresholdClassifierCV`) to `model-evaluation-and-threshold-optimization`; residual/SHAP/subgroup diagnostics to `model-error-analysis-and-interpretability`; neural architectures to `pytorch-model-development`; experiment registries to `experiment-tracking-and-reproducibility`; FastAPI/Docker deployment and drift monitoring to `model-serving-and-monitoring`.

---

## When to Activate

- Composing mixed-type tabular preprocessing and modeling inside `Pipeline`, `ColumnTransformer`, and `TransformedTargetRegressor`.
- Writing custom scikit-learn transformers or estimators (`BaseEstimator`, `TransformerMixin`, `check_is_fitted`, `__sklearn_tags__`).
- Selecting among linear/GLM models, `HistGradientBoosting`, `RandomForest`/`ExtraTrees`, `SGD` (`partial_fit`), SVM, or kNN for a tabular task.
- Running multi-metric `cross_validate` and tuning hyperparameters with `RandomizedSearchCV`, `HalvingRandomSearchCV`, or `GridSearchCV` (including `groups=` routing).
- Evaluating whether `VotingClassifier/Regressor` or `StackingClassifier/Regressor` improves over the best single tuned model.
- Persisting scikit-learn pipelines safely (`skops.io` vs. pinned `joblib`/ONNX) and validating round-trip inference fidelity.

---

## Prerequisites & Initial Inspection

Before choosing estimators or concurrency settings, inspect the runtime environment, hardware limits, and dataset profile:

```python
import os, platform, sklearn, numpy as np, scipy, pandas as pd
print(f"python={platform.python_version()}, cpus={os.cpu_count()}")
print(f"sklearn={sklearn.__version__}, numpy={np.__version__}, scipy={scipy.__version__}, pandas={pd.__version__}")
```

Check these five facts before writing modeling code:
1. **Installed Version & API Era:** Verify `sklearn.__version__` (baseline assumes `1.5`–`1.7+`). Custom tag hooks use `__sklearn_tags__` and `validate_data` in `1.6+`; `multi_class` in `LogisticRegression` is deprecated/removed.
2. **Dataset Shape & Sparsity:** Row count $n$, feature width $p$, dense memory footprint ($\approx 8 n p$ bytes in `float64`), missingness, and categorical cardinality.
3. **Split Structure:** Identify entity groups (`groups=`), temporal order, or class imbalance (confirm with `model-validation-and-data-leakage-audit`).
4. **Hardware Budget:** Physical CPU cores vs. available RAM (prevent `n_jobs` + OpenMP/BLAS oversubscription and OOM during CV forks).
5. **Serving Constraints:** Latency SLA, serialized artifact size, and whether downstream inference runs in Python (`skops.io`/`joblib`) or a language-agnostic runtime (`skl2onnx`/ONNX Runtime).

---

## Decision-Making Framework

Start with the simplest viable baseline (`Dummy*` + regularized linear model) before escalating to GBDTs or ensembles. For full hyperparameter tables, memory math, sklearn 1.6+ custom estimator rules, and serialization tradeoffs, open [references/estimator-selection-and-api.md](references/estimator-selection-and-api.md).

### Tabular Estimator Selection Matrix

| Estimator Family | Best Fit Conditions | Preprocessing Requirements | Unsuitable / Watch-Outs |
|---|---|---|---|
| **Linear / Ridge / Lasso / ElasticNet / `LogisticRegression`** | Baseline for every task; sparse high-dimensional data (OHE/TF-IDF); calibrated linear effects; strict latency/interpretability SLAs. | Imputation + scaling (`StandardScaler`/`RobustScaler`) + OHE/`TargetEncoder`. | Misses non-linear interactions without explicit engineering; `l1`/`elasticnet` requires `solver="saga"` (or `liblinear` for binary `l1`). |
| **`HistGradientBoostingClassifier` / `Regressor`** | Default strong non-linear tabular model for $n \ge 10\text{k}$ rows; mixed numeric/categorical data with missing values. | **Native NaNs** & native categoricals (`categorical_features="from_dtype"`, $\le 255$ bins); no scaling needed. | Can overfit very small datasets ($n < 500$); high-cardinality categoricals ($> 255$ levels) need `TargetEncoder` or frequency encoding. |
| **`RandomForest` / `ExtraTrees`** | Small-to-medium tabular data ($n < 50\text{k}$); low-tuning variance reduction; OOB sanity checks. | Imputation required in older sklearn (1.3+ supports NaNs only in some splitters—check version); no scaling needed. | Deep unpruned trees consume huge RAM/disk and predict slowly; usually slower and less accurate than tuned HGBDT on $n \ge 10\text{k}$. |
| **`SGDClassifier` / `SGDRegressor`** | Out-of-core / streaming training ($n > 10^6$ rows) exceeding RAM via `partial_fit` mini-batches; large sparse text/click logs. | **Strict scaling mandatory**; pass `classes=` on first `partial_fit` call; shuffle chunks. | Sensitive to learning rate and unscaled features; poorly calibrated with `loss="hinge"` (use `loss="log_loss"` for probabilities). |
| **`SVC` / `SVR` / `KNeighbors`** | Small-to-medium ($n < 20\text{k}$), clean, dense, low-to-moderate $p$ numeric datasets with smooth boundaries. | Imputation + strict scaling mandatory; prune noisy dimensions for kNN. | Kernel SVM scales $O(n^2)$–$O(n^3)$ and `SVC(probability=True)` adds slow internal CV; kNN stores all training rows in RAM and degrades in high $p$. |

### Tuning & Ensembling Rules

- **Hyperparameter Search:** Use `RandomizedSearchCV` (`n_iter=30..60`) with continuous `scipy.stats` priors (`loguniform`, `randint`) whenever tuning $> 3$ hyperparameters; `GridSearchCV` explodes exponentially and wastes budget on insensitive parameters. Use `HalvingRandomSearchCV` on large datasets ($n \ge 50\text{k}$) to discard weak configurations on small subsamples early.
- **Ensembles (`Voting` / `Stacking`):** Only consider `VotingClassifier/Regressor` or `StackingClassifier/Regressor` *after* tuning diverse individual families (e.g., Linear + HGBDT + ExtraTrees). `Stacking` automatically generates out-of-fold meta-features via internal `cv`, preventing meta-learner leakage—keep it **only** if CV beats the best single tuned model by more than fold standard error and justifies the added latency.

---

## Step-by-Step Workflow

1. **Lock Holdout Split & Baselines:** Hold out an untouched test set matching the DGP (stratified, group, or chronological). Establish a `DummyClassifier`/`DummyRegressor` floor and a regularized linear baseline (`LogisticRegression` or `Ridge`).
2. **Compose Leak-Free `Pipeline` & `ColumnTransformer`:** Place every stateful step (imputers, scalers, encoders, custom transformers, feature selectors) inside `ColumnTransformer` + `Pipeline`. For heavily right-skewed regression targets, wrap the full pipeline in `TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)`.
3. **Run Multi-Metric `cross_validate`:** Evaluate candidate families on identical CV splits using `cross_validate(..., scoring=..., return_train_score=True, n_jobs=-1)`. Always pass `groups=` when using `GroupKFold`/`StratifiedGroupKFold`. Inspect the train-vs-validation gap to diagnose underfitting vs. overfitting before tuning.
4. **Tune Promising Candidates Carefully:** Run `RandomizedSearchCV` (or `HalvingRandomSearchCV`) with `refit="<primary_metric>"`, single-level parallelism (outer CV parallel, inner estimator single-threaded), and bounded search budgets. Keep the test set untouched.
5. **Test Ensembling Only If Justified:** Compare a `Voting` or `Stacking` ensemble of diverse tuned models on the exact same CV folds. Reject the ensemble if gains fall within fold noise.
6. **Refit, Verify & Persist Safely:** Refit the winning pipeline on full training data, verify edge-case inputs and custom estimator compliance (`check_estimator`), save with `skops.io` (or pinned `joblib` inside a trusted environment) alongside a dependency + SHA-256 manifest, and execute a round-trip load-and-predict test before final test-set evaluation.

---

## Technical Implementation

### 1. Leak-Free Pipeline, Group-Aware `RandomizedSearchCV`, and Safe Persistence

For the full executable end-to-end script (synthetic grouped data, Linear vs. HGBDT comparison, `RandomizedSearchCV`, `skops.io` inspection, and round-trip assertions), open [examples/tabular-pipeline-and-tuning.md](examples/tabular-pipeline-and-tuning.md).

```python
import numpy as np
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler

# Model-family-specific pipelines (fitted strictly inside CV folds)
linear_pipe = Pipeline([
    ("prep", ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", RobustScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.02, sparse_output=True))]), cat_cols),
    ], remainder="drop")),
    ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)),
])

hgb_pipe = Pipeline([
    ("prep", ColumnTransformer([
        ("num", "passthrough", num_cols),  # HGBDT handles NaNs natively; no scaling needed
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2), cat_cols),
    ], remainder="drop")),
    ("clf", HistGradientBoostingClassifier(
        categorical_features=list(range(len(num_cols), len(num_cols) + len(cat_cols))),
        early_stopping=True, random_state=42,
    )),
])

cv = StratifiedGroupKFold(n_splits=5)
scores = cross_validate(
    linear_pipe, X_train, y_train, cv=cv, groups=groups_train,
    scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "log_loss": "neg_log_loss"},
    return_train_score=True, n_jobs=1,  # Set OMP/BLAS threads=1 before parallelizing CV
)

search = RandomizedSearchCV(
    estimator=hgb_pipe,
    param_distributions={
        "clf__learning_rate": loguniform(1e-2, 2e-1),
        "clf__max_leaf_nodes": randint(15, 63),
        "clf__min_samples_leaf": randint(10, 100),
        "clf__l2_regularization": loguniform(1e-3, 10.0),
    },
    n_iter=25, cv=cv, scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
    refit="pr_auc", return_train_score=True, random_state=42, n_jobs=-1,
)
search.fit(X_train, y_train, groups=groups_train)  # Always forward groups=
```

### 2. Compliant Custom Stateful Transformer (scikit-learn 1.6+) & Target Transform

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.utils.validation import check_is_fitted, validate_data

class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features to train-fitted quantiles without leakage."""
    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99):
        self.lower_q = lower_q  # Never mutate or validate __init__ params here
        self.upper_q = upper_q

    def __sklearn_tags__(self):  # scikit-learn 1.6+ tag API
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def fit(self, X, y=None):
        X = validate_data(self, X, ensure_all_finite="allow-nan", dtype="numeric")
        self.lower_bounds_ = np.nanquantile(X, self.lower_q, axis=0)
        self.upper_bounds_ = np.nanquantile(X, self.upper_q, axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self, attributes=["lower_bounds_", "upper_bounds_"])
        X = validate_data(self, X, reset=False, ensure_all_finite="allow-nan", dtype="numeric")
        return np.clip(X, self.lower_bounds_, self.upper_bounds_)

# Safe target log-scaling (automatically inverse-transforms predictions)
reg_model = TransformedTargetRegressor(
    regressor=linear_reg_pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=True
)
```

---

## Validation & Quality Assurance

Run these automated checks before accepting any scikit-learn pipeline:

1. **Custom Estimator Compliance:** Run `check_estimator(QuantileClipper())` (or `@parametrize_with_checks` in pytest) to verify `clone()`, `set_params()`, `check_is_fitted`, determinism, and input validation.
2. **Leakage & Train/Val Gap Audit:** Inspect `cv_results_["mean_train_<metric>"]` vs. `mean_test_<metric>`. A massive gap flags overfitting; suspiciously identical or inflated validation scores require checking that zero transforms were fit outside the `Pipeline`.
3. **Group & Routing Integrity:** Assert zero group overlap across folds when using `StratifiedGroupKFold` and confirm `groups=` was passed to `cross_validate` and `search.fit` (and propagated if using `StackingClassifier` on grouped data).
4. **Edge-Case Inference Resilience:** Test `predict` / `predict_proba` on (a) a single-row DataFrame, (b) unseen categorical values, (c) all-`NaN` optional columns, and (d) extreme numeric outliers.
5. **Serialization Round-Trip Equivalence:** Save the fitted pipeline, reload it in a clean object, and assert `np.allclose(orig_preds, reloaded_preds, rtol=1e-6, atol=1e-8)` on a holdout batch.

---

## Failure Modes & Troubleshooting

| Symptom | Root Cause | Diagnostic & Fix |
|---|---|---|
| Inflated CV score, sharp drop on holdout | `ColumnTransformer`, scaler, or encoder fit before `cross_validate` / `RandomizedSearchCV` | Move every stateful transformer inside `Pipeline`; verify `.fit()` is never called on full data |
| CPU spikes to 100% × cores, run slows down or OOMs | Nested `n_jobs=-1` (outer CV + inner RF/Stacking) or OpenMP/BLAS thread oversubscription | Parallelize at **one level only**: set `n_jobs=-1` on CV/search, `n_jobs=1` on inner estimators, and `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` (or `threadpoolctl`) |
| `RuntimeError` or ignored params during `clone()` / CV | Custom estimator mutated `__init__` args, used `*args/**kwargs`, or stored state in `__init__` | Assign `__init__` arguments verbatim to attributes of identical names; compute derived state only in `fit()` with trailing `_` |
| `ValueError: Pandas output does not support sparse data` | `set_output(transform="pandas")` used with sparse `OneHotEncoder` / `TfidfVectorizer` | Only enable pandas output when dense matrices fit in RAM (`sparse_output=False`, `sparse_threshold=0.0`), or keep NumPy/SciPy sparse arrays |
| `ValueError` or silent corruption loading `.pkl`/`.joblib` | Artifact unpickled under a different `scikit-learn`/`numpy`/`scipy` version | Never trust cross-version pickle/joblib; pin exact versions in lockfile/manifest, or export to `skops.io` / ONNX |
| `StackingClassifier` leaks across entity groups | Default `cv=5` inside `StackingClassifier` uses `StratifiedKFold`, ignoring `groups` | Pass explicit group-aware CV splits or enable `sklearn.set_config(enable_metadata_routing=True)` with `set_fit_request(groups=True)` |
| `HistGradientBoosting` fails or degrades on high-card strings | Native categoricals require $\le 255$ distinct categories (`max_bins`) | Route $> 255$-level columns to `TargetEncoder(cv=5)` or frequency encoding inside `ColumnTransformer` |

---

## Performance & Resource Optimization

- **Prevent Thread & Fork Oversubscription:** On an $N$-core machine, outer `n_jobs=-1` spawns $N$ processes. If each worker runs OpenMP (`HistGradientBoosting`) or OpenBLAS (`LogisticRegression`/`Ridge`) across $N$ threads, $N^2$ threads thrash CPU caches and multiply RAM. Wrap search execution in `threadpoolctl.threadpool_limits(limits=1)` (or export `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) and set inner estimator `n_jobs=1`.
- **Cache Expensive Preprocessing in Search:** When tuning only the final estimator over repeated preprocessing, pass `Pipeline(..., memory=joblib.Memory(location=tmp_cache_dir, verbose=0))`—clear the cache directory after search.
- **Scale Beyond RAM:** Downcast dense inputs to `float32`, keep sparse matrices CSR (`sparse_threshold=0.3`), switch `RandomForest` to `HistGradientBoosting` for $n \ge 10\text{k}$, or stream mini-batches with `SGDClassifier`/`SGDRegressor.partial_fit` + `HashingVectorizer`/`FeatureHasher` for $n > 10^6$.
- **Cut Search Compute with Successive Halving:** Use `HalvingRandomSearchCV` (`factor=3`, `resource="n_samples"`) when fitting full-data candidates is slow.

---

## Security, Privacy & Responsible Engineering

- **Never Unpickle Untrusted Artifacts:** Raw `pickle` and `joblib.load` execute arbitrary Python bytecode on deserialization (remote code execution risk). Prefer `skops.io.dump` / `skops.io.load`—call `skops.io.get_untrusted_types(file=...)` first, review every type against an explicit allowlist, and **never** blindly pass `trusted=get_untrusted_types(...)`.
- **Pin Runtime Versions & Verify Integrity:** `joblib`/pickle artifacts are **not** portable across scikit-learn minor/major versions (internal Cython/tree structs change). Always store a companion JSON manifest pinning exact `python`, `scikit-learn`, `numpy`, `scipy`, `skops` versions plus the artifact's SHA-256 digest; use ONNX (`skl2onnx`) when decoupled cross-runtime inference is required.
- **Privacy & Memorization Risks:** `KNeighbors*` and unpruned decision trees/forests retain training records or exact leaf partitions inside the serialized artifact. Exclude direct PII before fitting, cap tree depth/`min_samples_leaf`, and audit subgroup calibration/errors via `model-error-analysis-and-interpretability`.
- **Class Weighting vs. Probability Calibration:** Setting `class_weight="balanced"` shifts predicted probabilities away from true base rates. Prefer modeling calibrated probabilities and tuning decision thresholds downstream (`model-evaluation-and-threshold-optimization`).

---

## Output Expectations

Every `scikit-learn-model-development` deliverable should include:
1. **Environment & Data Summary:** Exact `python`/`scikit-learn`/`numpy`/`scipy` versions, CPU/RAM budget, dataset shape, and split strategy confirmation.
2. **Model Comparison Table:** Baseline (`Dummy*` + Linear) vs. candidate tuned models (and ensemble, if tested) reporting CV mean ± std for both train and validation splits across primary and secondary metrics.
3. **Executable Leak-Free Pipeline:** Clean `ColumnTransformer` + `Pipeline` (plus `TransformedTargetRegressor` or compliant custom transformers if needed) with pinned seeds and single-level parallelism.
4. **Persistence & Verification Proof:** Safe serialization (`skops.io` allowlist or pinned `joblib` + version/SHA-256 manifest), edge-case inference checks, and round-trip prediction equivalence confirmation.

---

## References

**Bundled Skill References (open on demand):**
- [references/estimator-selection-and-api.md](references/estimator-selection-and-api.md) — Open when selecting tabular estimators, checking sklearn 1.5–1.7+ API changes (`__sklearn_tags__`, `validate_data`, `set_output`, metadata routing), configuring `RandomizedSearchCV`/`HalvingRandomSearchCV` and `n_jobs` limits, or deciding between `skops.io`, `joblib`, and ONNX persistence.
- [examples/tabular-pipeline-and-tuning.md](examples/tabular-pipeline-and-tuning.md) — Open for a complete executable tabular pipeline comparing `LogisticRegression` vs. `HistGradientBoostingClassifier` with `ColumnTransformer`, `StratifiedGroupKFold`, `RandomizedSearchCV`, `skops.io` persistence + round-trip verification, and a compliant custom sklearn 1.6+ transformer with `TransformedTargetRegressor`.

**Verified Official Documentation:**
- scikit-learn User Guide & API Reference (1.5–1.7+): https://scikit-learn.org/stable/user_guide.html
- Developing scikit-learn Estimators (`__sklearn_tags__`, `validate_data`, `check_estimator`): https://scikit-learn.org/stable/developers/develop.html
- scikit-learn Model Persistence & Security: https://scikit-learn.org/stable/model_persistence.html
- scikit-learn Common Pitfalls & Parallelism: https://scikit-learn.org/stable/common_pitfalls.html
- `skops.io` Safe Persistence Documentation: https://skops.readthedocs.io/en/stable/persistence.html
