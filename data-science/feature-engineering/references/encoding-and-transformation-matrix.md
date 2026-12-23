# Encoding & Transformation Reference Matrix

Use this reference when choosing transformations by model family, implementing high-cardinality encodings, tuning `TargetEncoder` regularization, or selecting features inside cross-validation folds.

---

## 1. Model-Family Transformation Matrix

| Dimension | Linear / GLM / Ridge / Logistic | GBDT (`HistGradientBoosting`, LightGBM, XGBoost) | kNN / Kernel SVM / k-Means | Tabular Neural Networks (MLP / ResNet) |
|---|---|---|---|---|
| **Monotonic Skew (Heavy Right Tail)** | Strongly helps (`log1p`, Yeo-Johnson) because residuals and linear slopes are leverage-sensitive | Minimal impact on split locations; optional clipping/log only if MSE regression is dominated by extreme target/feature outliers | Strongly helps (prevents single heavy-tailed axis dominating $L_2$ distances) | Strongly helps (stabilizes gradients and activations) |
| **Scaling / Centering** | **Required** when regularized ($L_1$/$L_2$); `RobustScaler` if outliers persist, else `StandardScaler` | **Not needed** (axis-aligned threshold splits are invariant to strictly monotonic transforms) | **Required** (`StandardScaler`, `RobustScaler`, or `QuantileTransformer`) | **Required** (`StandardScaler` after clipping/power transform, or `QuantileTransformer("normal")`) |
| **Non-Linearity Expansion** | `SplineTransformer(n_knots=5, degree=3)` or domain interactions/ratios | Native via tree depth; add **ratios/differences** ($a/b$, $a-b$) that require deep staircase splits | Kernel handles smoothness (RBF SVM); kNN struggles in high $p$ | Learned across layers; smooth periodic/ratio features still accelerate convergence |
| **Low-Cardinality Categoricals ($\le 30$)** | `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=...)` | Native categorical split support (`categorical_features="from_dtype"` in `HistGradientBoosting`) or OHE | `OneHotEncoder` (watch distance dilution if too many binary columns) | `OneHotEncoder` or learned `nn.Embedding` |
| **High-Cardinality Categoricals ($> 30$)** | Out-of-fold `TargetEncoder` + log-count frequency | Out-of-fold `TargetEncoder` or frequency encoding (avoid deep OHE) | Out-of-fold `TargetEncoder` or `FeatureHasher` | Learned `nn.Embedding` (with OOV bucket) or out-of-fold `TargetEncoder` |
| **Missing Values** | `SimpleImputer` + `add_indicator=True` | Native NaN branch routing (fastest); add indicator only if missingness has domain semantics | `SimpleImputer` + `add_indicator=True` | `SimpleImputer` + `add_indicator=True` (scaled) |
| **Datetime Features** | Cyclical $\sin/\cos$ + scaled elapsed duration + weekend/holiday flags | Integer components (`hour`, `dayofweek`, `day`, `month`) + elapsed duration | Cyclical $\sin/\cos$ + scaled elapsed duration | Cyclical $\sin/\cos$ + scaled elapsed duration |
| **Short Text Columns** | Sparse `TfidfVectorizer` directly into regularized linear solver | `TfidfVectorizer` + `TruncatedSVD(16..64)` + structural counts | `TfidfVectorizer` + `TruncatedSVD` (cosine distance) | `TfidfVectorizer` + `TruncatedSVD` baseline before fine-tuned/pretrained embeddings |

---

## 2. Numerical Transformations & Formulas

All parameters ($\lambda$, quantiles, clip bounds, bin edges, knot positions) **must be fit strictly on training folds**.

### 2.1 Log & Power Transforms
- **`log1p(x)`:** $\ln(1 + x)$. Domain: $x \ge 0$ (strictly $x > -1$). Fast, stateless, interpretable for right-skewed counts/monetary amounts. Guard against negative drift by clipping $x \ge 0$ when domain guarantees non-negativity, or use Yeo-Johnson otherwise.
- **Box-Cox (`PowerTransformer(method="box-cox")`):** Strictly requires $x > 0$:
  $$x^{(\lambda)} = \begin{cases} \dfrac{x^{\lambda} - 1}{\lambda} & \lambda \neq 0 \\ \ln(x) & \lambda = 0 \end{cases}$$
- **Yeo-Johnson (`PowerTransformer(method="yeo-johnson")`):** Valid for all $x \in \mathbb{R}$ (zeros and negatives):
  $$x^{(\lambda)} = \begin{cases} \dfrac{(x + 1)^{\lambda} - 1}{\lambda} & \lambda \neq 0,\ x \ge 0 \\ \ln(x + 1) & \lambda = 0,\ x \ge 0 \\ -\dfrac{(-x + 1)^{2 - \lambda} - 1}{2 - \lambda} & \lambda \neq 2,\ x < 0 \\ -\ln(-x + 1) & \lambda = 2,\ x < 0 \end{cases}$$
  *Tip:* Prefer Yeo-Johnson over Box-Cox in automated pipelines unless positivity is guaranteed by a hard schema contract.

### 2.2 Quantile / Rank & Winsorization
- **`QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=42)`:** Maps empirical CDF ranks to $\Phi^{-1}(u)$. Eliminates arbitrary skew and outliers, but collapses relative spacing between extreme values (which may discard signal in fraud/anomaly tasks).
- **Winsorization / Clipping:** Cap values to training quantiles $[q_{\alpha}, q_{1-\alpha}]$ (e.g., $\alpha = 0.005$ or $0.01$) via a stateful custom transformer fit on `X_train`. Prefer winsorization over row dropping when extreme values will also arrive at inference time.

### 2.3 Splines vs. Binning
- **`SplineTransformer(n_knots=5, degree=3, include_bias=False)`:** Produces smooth piecewise-polynomial basis functions for linear/GLM models without discontinuous step jumps. Prefer splines over `KBinsDiscretizer` for continuous monotonic/curved effects in linear models.
- **`KBinsDiscretizer(n_bins=5, encode="onehot", strategy="quantile")`:** Useful only for interpretable risk-tier scorecards or capturing sharp threshold discontinuities in linear models; discards within-bin resolution and hurts GBDTs.

### 2.4 Scaling Choices
- **`StandardScaler`:** $(x - \mu) / \sigma$. Best for roughly symmetric, outlier-free features.
- **`RobustScaler(quantile_range=(25.0, 75.0))`:** $(x - \text{median}) / \text{IQR}$. Preferred when outliers remain; beware zero IQR on sparse/mostly-constant features (scikit-learn skips dividing by zero scale).
- **`MinMaxScaler`:** $(x - x_{\min}) / (x_{\max} - x_{\min})$. Sensitive to a single outlier; use only when bounded $[0, 1]$ inputs are required (e.g., non-negative matrix factorization, bounded NN layers). Note that unseen test values can fall outside $[0, 1]$ unless `clip=True`.

---

## 3. Categorical & High-Cardinality Encoding

### 3.1 Rare-Category Grouping & Unknown Handling
In `OneHotEncoder` (scikit-learn 1.1+):
- Set `min_frequency=0.01` (fraction) or an integer count (e.g., `min_frequency=20`), or `max_categories=25`, to collapse long-tail levels into a single `infrequent_sklearn` bucket.
- `handle_unknown="infrequent_if_exist"`: routes unseen production categories into the infrequent bucket (requires `min_frequency` or `max_categories`).
- `handle_unknown="ignore"`: encodes unseen categories as an all-zero vector (safe default when no infrequent bucket exists).

### 3.2 Frequency & Count Encoding
Replace category $c$ with training count $n_c$ or log-frequency $\ln(1 + n_c)$, mapping unseen categories to `0`.
- **Pros:** Target-free (lower leakage risk), captures popularity/entity-activity signal, 1 column per feature.
- **Cons:** Distinct categories with equal counts collide; raw counts drift if dataset volume grows over time (prefer relative frequency $n_c / N_{\text{train}}$ for stable scale).

### 3.3 Regularized Out-of-Fold Target Encoding
Raw target encoding ($\bar{y}_c$) memorizes rare categories and leaks the row's own label into its feature. Always combine **shrinkage regularization** with **out-of-fold estimation**.

**Empirical Bayes / m-Estimate Shrinkage:**
$$\hat{\mu}_c = \lambda(n_c)\,\bar{y}_c + \bigl(1 - \lambda(n_c)\bigr)\,\bar{y}_{\text{global}}, \qquad \lambda(n_c) = \frac{n_c}{n_c + m}$$

- $n_c$: training count of category $c$ (in the out-of-fold partition).
- $\bar{y}_c$: mean target for category $c$ (or class probability vector for multiclass).
- $\bar{y}_{\text{global}}$: global training target mean (prior).
- $m \ge 0$: smoothing strength. In scikit-learn's `TargetEncoder(smooth="auto", cv=5, target_type="auto", random_state=42)`:
  $$m = \frac{\hat{\sigma}^2_{\text{within}}}{\hat{\sigma}^2_{\text{between}}}$$
  High within-category noise relative to between-category signal increases $m$, shrinking noisy rare levels strongly toward $\bar{y}_{\text{global}}$.

**Critical scikit-learn `TargetEncoder` Mechanics:**
1. **`fit_transform(X_train, y_train)`:** Splits `X_train` internally into `cv` folds (`StratifiedKFold` for classification, `KFold` for regression). Each training row receives encodings computed **strictly from the other `cv - 1` folds**, preventing target leakage into the downstream estimator.
2. **`transform(X_val)`:** Uses encodings computed on the **entire** `X_train` passed to `fit`. Unseen categories receive $\bar{y}_{\text{global}}$.
3. **Temporal / Grouped Data Caution:** Internal `TargetEncoder` `cv` uses random/stratified splits, NOT time-ordered or entity-grouped splits. For temporal data with drifting category rates or grouped entities, either pass `TargetEncoder` inside an outer `GroupKFold`/`TimeSeriesSplit` (still checking for within-train temporal leakage) OR compute strictly lagged historical target rates (see `leak-free-temporal-and-group-features.md`).

### 3.4 Feature Hashing (`FeatureHasher`)
For extreme cardinality ($10^5+$ streaming IDs, URLs, tokens) under fixed RAM:
- Hashes string tokens into $d = 2^k$ signed buckets (`alternate_sign=True` keeps dot products unbiased in expectation).
- **Input format gotcha:** `FeatureHasher(n_features=1024, input_type="string")` expects a list of iterables of strings (e.g., `[[str(v)] for v in col]`), NOT a flat list of strings (which would hash individual characters!).
- **Trade-off:** Stateless (no vocabulary dictionary in RAM, handles unseen IDs natively), but collisions degrade interpretability and hurt tree splits more than regularized linear models.

---

## 4. Missing-Value Imputation Strategies

Classify the missingness mechanism before imputing:
- **MCAR (Missing Completely at Random):** Imputation without indicator is unbiased; variance shrinks slightly with mean/median fill.
- **MAR / MNAR (Missingness depends on observed features or unobserved value itself):** Missingness itself carries predictive signal—pair imputation with a binary indicator (`SimpleImputer(..., add_indicator=True)`).

| Strategy | Complexity | Best For | Pitfalls |
|---|---|---|---|
| `SimpleImputer(strategy="median"/"most_frequent", add_indicator=True)` | $O(np)$ | Default baseline for linear, SVM, kNN, NN | Underestimates feature variance; indicator can leak if nullity is a post-outcome logging artifact |
| Native NaN handling (`HistGradientBoosting`, LightGBM, XGBoost) | $O(1)$ extra | GBDT models | Learned missing-value direction defaults to majority branch if a column had 0 nulls during training |
| `KNNImputer(n_neighbors=5)` | $O(n^2 p)$ | Small tabular sets ($n < 10^4$) with correlated continuous features | Requires prior scaling; slow and memory-heavy at inference |
| `IterativeImputer` (MICE-like) | $O(k p^2 n)$ | Small/medium datasets with strong multivariate MAR structure | Requires `from sklearn.experimental import enable_iterative_imputer`; slow, sensitive to covariate drift |

---

## 5. Datetime & Text Feature Baselines

### 5.1 Datetime Representations
- Always normalize timestamps to UTC first (`pd.to_datetime(col, utc=True)`). If local human behavior matters (e.g., store opening hours), convert to the event's explicit IANA timezone **after** storing UTC, and never compare timezone-naive strings across DST boundaries.
- **Cyclical encoding (Linear / NN / kNN):** Encode period $P$ (e.g., $P=24$ hours, $P=7$ days, $P=365.25$ days) as both $\sin(2\pi t / P)$ and $\cos(2\pi t / P)$ so boundary wrap-around ($23:59 \to 00:00$) is continuous. Always emit **both** sine and cosine (either alone is 2-to-1 ambiguous).
- **Tree-friendly encoding (GBDT):** Emit raw integer components (`hour`, `dayofweek`, `day`, `month`, `is_weekend`) plus elapsed durations (`days_since_signup`, `seconds_since_last_event`).
- **Business/Holiday flags:** Join deterministic calendar lookup tables (country-specific holidays, paydays, quarter-end) rather than hardcoding dates.

### 5.2 Text Feature Baselines (Before Embeddings)
Before introducing dense LLM/transformer embeddings, benchmark a fast lexical baseline:
1. **Structural features (cheap, interpretable):** Character length, word count, uppercase ratio, digit count, punctuation count, domain keyword flags (use linear-time regexes without nested quantifiers).
2. **Sparse TF-IDF:** `TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.95, max_features=5000, sublinear_tf=True)`.
3. **Dense Compression for Trees:** Pipe `TfidfVectorizer` into `TruncatedSVD(n_components=16..64, random_state=42)` (LSA). Keep `TruncatedSVD` inside the `Pipeline` so vocabulary and singular vectors are fit strictly on `X_train`.

---

## 6. Feature Interactions & CV-Scoped Feature Selection

### 6.1 Interactions & Polynomials
- **Domain ratios/differences first:** Ratios ($x_1 / (x_2 + \epsilon)$), differences ($x_1 - x_2$), and log-ratios ($\ln(1+x_1) - \ln(1+x_2)$) frequently outperform blind polynomial expansion for both linear and tree models.
- **`PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)`:** Apply only to a pre-selected subset of $k \le 15$ numerical columns ($O(k^2)$ outputs). Pair with `StandardScaler` + Ridge/ElasticNet to control multicollinearity.

### 6.2 Feature Selection Rules (Strictly Inside CV)
Running any target-informed feature selector on the full dataset before splitting leaks validation targets into feature choice and inflates CV scores.

1. **Variance & Collinearity Filter (Unsupervised, inside fold):** Drop constant columns (`VarianceThreshold(0.0)`) and, for linear/interpretability tasks, prune one member of pairs with $|r| > 0.95$ (keeping the feature with lower missingness or clearer domain meaning).
2. **Embedded $L_1$ / ElasticNet Selection:** `SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=0.5))` or `SelectFromModel(LassoCV(cv=5))` inside the `Pipeline`. Fast, handles correlated groups better with ElasticNet than pure $L_1$.
3. **Validation-Fold Permutation Importance:** Compute `sklearn.inspection.permutation_importance(fitted_pipe, X_val, y_val, n_repeats=10, scoring=..., random_state=42)`. Note that correlated features split permutation importance—group correlated features or prune collinearity first before interpreting zero importance as uselessness.
4. **Recursive Feature Elimination (`RFECV`):** High compute cost and prone to overfitting when $n$ is small; always wrap inside an outer CV loop to measure unbiased generalization.
