# Scikit-Learn Estimator Selection, 1.5–1.7+ API Rules & Persistence Tradeoffs

Deep reference for `scikit-learn-model-development`. Consult this file when choosing tabular estimators, writing custom transformers/estimators, preventing CPU/memory oversubscription during CV search, or choosing a model serialization strategy.

---

## 1. Comprehensive Tabular Estimator Selection Matrix

| Estimator | Task | Typical Scale ($n$, $p$) | Native NaNs | Native Categoricals | Scaling Required | Sparse Input | Key Hyperparameters to Tune | When NOT to Use |
|---|---|---|---|---|---|---|---|---|
| `LogisticRegression` | Classification | Any $n$, sparse $p$ up to $10^6$ | No | No | Yes | Yes (`lbfgs`, `saga`, `liblinear`) | `C` ($10^{-4}$–$10^2$), `penalty` (`l2`/`l1`/`elasticnet`), `l1_ratio`, `class_weight` | Strong non-linear interactions without feature engineering; `l1` with `lbfgs` (unsupported) |
| `Ridge` / `Lasso` / `ElasticNet` | Regression | Any $n$, large $p$ | No | No | Yes | Yes (`lsqr`/`sag`/`saga` for Ridge) | `alpha` (log-scale), `l1_ratio` (ElasticNet) | Skewed positive targets without `TransformedTargetRegressor` or GLM (`PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`) |
| `HistGradientBoostingClassifier` / `Regressor` | Classif. / Regr. | $n \ge 5\text{k}$–$10^6+$, dense $p \le 2\text{k}$ | **Yes** | **Yes** ($\le 255$ bins via `from_dtype` or index list) | No | No (requires dense input) | `learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`, `max_depth`, `max_bins` | Ultra-high-dimensional sparse matrices (TF-IDF/wide OHE); tiny datasets ($n < 500$) without heavy regularization |
| `RandomForestClassifier` / `Regressor` | Classif. / Regr. | $n \le 50\text{k}$, $p \le 1\text{k}$ | Partial (1.3+ CART only for some criteria; avoid relying blindly) | No | No | Yes (CSR/CSC) | `n_estimators`, `max_features`, `min_samples_leaf`, `max_depth`, `max_samples` | Large $n > 100\text{k}$ (high RAM & slow inference); deep unpruned trees inflate artifact sizes to hundreds of MB |
| `ExtraTreesClassifier` / `Regressor` | Classif. / Regr. | $n \le 100\text{k}$, noisy $p$ | Partial | No | No | Yes | `n_estimators`, `max_features`, `min_samples_leaf`, `max_depth` | Extrapolation tasks; strict small-artifact memory budgets |
| `SGDClassifier` / `SGDRegressor` | Classif. / Regr. (out-of-core) | $n > 10^6$ streaming batches, huge sparse $p$ | No | No | **Mandatory** | Yes | `loss` (`log_loss`, `hinge`, `huber`), `alpha`, `penalty`, `learning_rate`, `eta0` | Small in-memory datasets where exact solvers (`LogisticRegression`/`Ridge`) converge more reliably |
| `LinearSVC` / `LinearSVR` | Classif. / Regr. | Large $n$, high sparse $p$ | No | No | Yes | Yes | `C`, `dual="auto"`, `loss` | When calibrated probabilities are needed directly (wrap in `CalibratedClassifierCV` or use `LogisticRegression`) |
| `SVC` / `SVR` (RBF/poly kernel) | Classif. / Regr. | Small $n < 20\text{k}$, dense moderate $p$ | No | No | **Mandatory** | Yes (slower) | `C` (log-scale), `gamma` (log-scale), `epsilon` (SVR) | $n > 30\text{k}$ ($O(n^2)$–$O(n^3)$ training); avoid `SVC(probability=True)` unless Platt scaling CV cost is acceptable |
| `KNeighborsClassifier` / `Regressor` | Classif. / Regr. | Small $n < 50\text{k}$, low $p < 30$ | No | No | **Mandatory** | Yes (brute/cosine) | `n_neighbors`, `weights` (`uniform`/`distance`), `metric` | High-dimensional data (curse of dimensionality), strict inference latency, or privacy-sensitive datasets (stores raw training points) |

### Practical Escalation Ladder (Ponytail Minimalism)
1. **Sanity Floor:** `DummyClassifier(strategy="prior")` or `DummyRegressor(strategy="median")`.
2. **Fast Linear Baseline:** `LogisticRegression(max_iter=1000)` or `Ridge` inside `ColumnTransformer` + `Pipeline`.
3. **Strong Tabular Non-Linear Model:** `HistGradientBoostingClassifier` / `Regressor` (with `early_stopping=True` when $n \ge 10\text{k}$). For specialized regression losses (counts, positive right-skewed costs, zero-inflated), test `loss="poisson"` or `loss="gamma"` vs. `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`.
4. **Ensemble Check (Optional):** `VotingClassifier(voting="soft")` or `StackingClassifier` combining **diverse** families (e.g., Linear + HGBDT + ExtraTrees). Keep only when CV gain exceeds 1 fold standard error and serving budget allows.

---

## 2. Scikit-Learn 1.5–1.7+ Estimator, Transformer & Composition API Rules

### Custom Estimator / Transformer Contract (`BaseEstimator`, `TransformerMixin`)
To pass `sklearn.utils.estimator_checks.check_estimator` and work cleanly with `clone()`, `Pipeline`, `GridSearchCV`, and `RandomizedSearchCV`:

1. **`__init__` Must Be Pure Assignment:**
   - Every parameter must be a named keyword argument with a default value (no `*args` or `**kwargs`).
   - Assign each parameter verbatim: `self.param = param`. **Never** validate, copy, coerce types, or compute derived attributes inside `__init__`.
   - Never modify input containers (`list`/`dict`) passed to `__init__` during `fit()`.
2. **Fitted Attributes End With a Trailing Underscore (`_`):**
   - E.g., `self.n_features_in_`, `self.feature_names_in_`, `self.lower_bounds_`, `self.classes_`.
   - Call `check_is_fitted(self)` at the start of `transform()`, `predict()`, or `predict_proba()`.
3. **`fit(self, X, y=None)` Must Return `self`:**
   - Calling `fit()` a second time must completely overwrite previous fitted state (except `partial_fit()` or `warm_start=True`).
4. **Input Validation (`validate_data` in 1.6+):**
   - In scikit-learn 1.6+, import `from sklearn.utils.validation import validate_data` instead of the deprecated `self._validate_data`.
   - In `fit`: `X = validate_data(self, X, dtype="numeric", ensure_all_finite="allow-nan")` (note: `ensure_all_finite` replaced deprecated `force_all_finite` in 1.6).
   - In `transform`/`predict`: pass `reset=False` so scikit-learn verifies `n_features_in_` and feature-name consistency against `fit()`.
   - If supporting sklearn 1.5 alongside 1.6+, check `sklearn.__version__` or use a tiny compatibility shim around `validate_data` vs. `self._validate_data`.
5. **Estimator Tags (`__sklearn_tags__` in 1.6+):**
   - Scikit-learn 1.6 replaced `_more_tags()` with `__sklearn_tags__(self)` returning a `Tags` dataclass:
     ```python
     def __sklearn_tags__(self):
         tags = super().__sklearn_tags__()
         tags.input_tags.allow_nan = True
         tags.input_tags.sparse = False
         return tags
     ```
6. **Feature Name Tracking (`get_feature_names_out`):**
   - Inheriting `OneToOneFeatureMixin` automatically provides `get_feature_names_out` for shape-preserving transformers.
   - Shape-changing transformers should implement `get_feature_names_out(self, input_features=None)` returning a 1D `np.ndarray` of strings so `ColumnTransformer.get_feature_names_out()` works end-to-end.

### `set_output(transform="pandas")` & Sparsity Traps
- Enabling pandas output (`pipe.set_output(transform="pandas")` or `sklearn.set_config(transform_output="pandas")`) preserves column names and dtypes across `ColumnTransformer` steps, which makes pandas `category` dtypes flow cleanly into `HistGradientBoosting*(categorical_features="from_dtype")` and simplifies inspection.
- **Critical Memory & Compatibility Trap:** Pandas output does **not** support SciPy sparse matrices. Calling `set_output(transform="pandas")` when `OneHotEncoder(sparse_output=True)` or `TfidfVectorizer` is inside the pipeline raises `ValueError: Pandas output does not support sparse data`.
  - **Safe rule:** Use `set_output(transform="pandas")` only when all branches produce compact dense arrays (`OneHotEncoder(sparse_output=False)` on low-cardinality columns, `ColumnTransformer(sparse_threshold=0.0)`). For high-cardinality OHE or TF-IDF, keep default NumPy/SciPy sparse output!

### `TransformedTargetRegressor` Guidelines
- Use `TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=True)` when the regression target $y \ge 0$ spans orders of magnitude (e.g., prices, claim amounts, session durations) and you want to optimize multiplicative/relative error while predicting in original target units.
- **Pitfalls:**
  - `np.expm1(y_hat)` predicts the conditional **median** under symmetric log-normal residuals, not the conditional **mean** (which is $\exp(\mu + \sigma^2/2) - 1$). If business decisions require unbiased expected sums (e.g., total revenue), compare against `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`, or `HistGradientBoostingRegressor(loss="poisson")`.
  - Extreme extrapolations in linear models can cause `np.expm1` overflow (`inf`); clip extreme inputs inside the inner pipeline or use tree/regularized models.
  - Because `TransformedTargetRegressor` wraps the estimator, hyperparameters inside `pipe` are addressed as `regressor__clf__alpha` (note the `regressor__` prefix!).

### Metadata Routing (`groups=`, `sample_weight=`)
- Standard CV calls (`cross_validate(est, X, y, cv=sgkf, groups=groups)` and `search.fit(X, y, groups=groups)`) forward `groups` to the outer CV splitter automatically.
- **Hidden Trap:** Nested CV meta-estimators—such as `StackingClassifier(cv=...)`, `CalibratedClassifierCV(cv=...)`, or `TunedThresholdClassifierCV(cv=...)` inside a `Pipeline`—do **not** receive `groups` or `sample_weight` automatically unless you either:
  1. Enable metadata routing (`sklearn.set_config(enable_metadata_routing=True)`) and declare routing explicitly (e.g., `clf.set_fit_request(sample_weight=True)` / custom router), **or**
  2. Pass explicit fold indices or run group-aware out-of-fold construction explicitly.

---

## 3. Hyperparameter Search, Parallelism & Oversubscription Math

### Choosing the Search Strategy

| Strategy | Complexity | Best Use Case | Trade-Offs |
|---|---|---|---|
| `RandomizedSearchCV` | $O(K \cdot \text{n\_iter})$ fits | **Default** for $> 3$ hyperparameters or continuous log-scale parameters (`C`, `learning_rate`, `l2_regularization`) | Explores $10\times$ more unique values per parameter than a grid of the same budget; reproducible via `random_state` |
| `HalvingRandomSearchCV` | $O(K \cdot n_{\text{candidates}} \cdot \text{small frac})$ | Large datasets ($n \ge 50\text{k}$) or expensive models where bad configs fail fast | Requires `from sklearn.experimental import enable_halving_search_cv`; noisy if `min_resources` is too small for rare classes or grouped splits |
| `GridSearchCV` | $O(K \cdot \prod_j |P_j|)$ | $\le 3$ discrete/low-cardinality parameters or final narrow refinement around a known good region | Exponential blowup; wastes trials varying an unimportant parameter while holding key parameters fixed |

### Avoiding Nested `n_jobs` & Thread Oversubscription

Parallelism in scikit-learn comes from **two layers**:
1. **Process/Worker Layer (`joblib` `n_jobs`):** Used by `cross_validate`, `RandomizedSearchCV`, `GridSearchCV`, `HalvingRandomSearchCV`, `RandomForest*`, `ExtraTrees*`, `KNeighbors*`, `Voting*`, `Stacking*`, `ColumnTransformer`.
2. **Native Thread Layer (OpenMP / BLAS):** Used implicitly by `HistGradientBoosting*` (OpenMP — note it has **no** `n_jobs` parameter), `LogisticRegression`/`Ridge`/`SVD` (OpenBLAS/MKL), and NumPy/SciPy linear algebra.

**Oversubscription Formula:**
$$\text{Active Threads} = n_{\text{outer\_jobs}} \times n_{\text{inner\_jobs}} \times n_{\text{OMP/BLAS\_threads}}$$
On an 8-core machine, `RandomizedSearchCV(n_jobs=-1)` + `HistGradientBoostingClassifier()` (8 OpenMP threads) launches $8 \times 8 = 64$ competing threads, causing severe L3 cache thrashing, context-switching slowdown, and $8\times$ memory duplication.

**Golden Rule — Parallelize at One Level Only:**
- Prefer outer parallelism (`cross_validate` / `RandomizedSearchCV` with `n_jobs=-1` or `n_jobs=min(cv_folds, physical_cores)`).
- Set every inner estimator's `n_jobs=1` (`RandomForest*(n_jobs=1)`, `ColumnTransformer(n_jobs=1)`, `Stacking*(n_jobs=1)`).
- Cap BLAS/OpenMP threads to `1` per worker via environment variables before launching Python (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`) or around the search call with `threadpoolctl`:
  ```python
  from threadpoolctl import threadpool_limits
  with threadpool_limits(limits=1):
      search.fit(X_train, y_train, groups=groups_train)
  ```
- Exception: When fitting a single huge dataset where memory cannot hold $N$ process copies, set outer CV `n_jobs=1` (or `2`) and allow the inner estimator (`HistGradientBoosting` OpenMP or `RandomForest(n_jobs=-1)`) to parallelize across threads/workers instead.

### Ensemble Decision Checklist (`Voting` vs. `Stacking`)
- **Require True Model Diversity:** Ensembling three nearly identical HGBDT configs rarely helps; combine distinct inductive biases (e.g., `LogisticRegression` + `HistGradientBoostingClassifier` + `ExtraTreesClassifier`).
- **`VotingClassifier(voting="soft")`:** Simple weighted probability average; low overfitting risk; check that component probabilities are reasonably calibrated first.
- **`StackingClassifier(final_estimator=LogisticRegression(), cv=5)`:** Uses internal out-of-fold predictions to fit `final_estimator` without in-sample target leakage. Keep `final_estimator` simple and regularized (`Ridge`/`LogisticRegression`) and `passthrough=False` unless verified by CV.
- **Retention Gate:** Keep the ensemble only if $\text{CV}_{\text{ensemble}} - \text{CV}_{\text{best\_single}} > \text{SE}_{\text{fold}}$ *and* inference latency/artifact size remain within SLA.

---

## 4. Model Persistence & Serialization Tradeoffs

| Format | Security (Untrusted Files) | Cross-Version Portability | Custom Python Transformers | Typical Use Case |
|---|---|---|---|---|
| **`skops.io`** (`.skops`) | **High** — inspects types via `get_untrusted_types()` before loading; blocks arbitrary code execution unless explicitly allowlisted | Low–Medium (safer schema inspection, still depends on sklearn estimator internals across major versions) | Supported when class is explicitly trusted and importable | **Recommended default** for Python scikit-learn pipelines shared across teams or model registries |
| **`joblib` / `pickle`** (`.joblib`, `.pkl`) | **Unsafe** — arbitrary code execution (RCE) on load; **never** load untrusted files | **None** — unpickling across different `scikit-learn`/`numpy`/`scipy` versions frequently crashes or silently produces wrong predictions | Supported (same module path & version required) | Trusted, ephemeral, or container-pinned internal Python services with locked dependencies |
| **ONNX (`skl2onnx` + `onnxruntime`)** | **High** — static computational graph, no Python bytecode execution | **High** — decoupled from `scikit-learn` / Python runtime versions | Limited — custom Python logic requires custom ONNX ops or preprocessing outside the graph | Low-latency production serving, C++/Java/Rust/edge runtimes, long-lived cross-version stability |

### Safe Persistence Pattern (`skops.io` + Environment Manifest)
Always ship a companion `<model>.manifest.json` alongside every `.skops` or `.joblib` artifact recording:
1. Exact versions: `python`, `scikit-learn`, `numpy`, `scipy`, `pandas`, `skops` (or `joblib`).
2. Artifact `sha256` checksum (verified before calling `load`).
3. Expected input schema (column names, dtypes, target classes) and primary validation metrics.
4. For `skops.io`, validate `set(sio.get_untrusted_types(file=path)) <= ALLOWED_TYPES` against a hardcoded, code-reviewed allowlist—**never** pass `trusted=sio.get_untrusted_types(file=path)` blindly, which defeats the security boundary!
