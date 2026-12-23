---
name: model-validation-and-data-leakage-audit
description: Design leak-free model validation schemes and audit ML pipelines for data leakage across tabular, grouped, longitudinal, and time-series datasets. Use when choosing train/validation/test splits (StratifiedKFold, GroupKFold, StratifiedGroupKFold, TimeSeriesSplit, purged/embargoed CV, 2D time+group holdouts), deciding between nested CV and 3-way splits, scoping preprocessing or SMOTE inside Pipelines, auditing splits for target, temporal, entity, duplicate, preprocessing, or test-set leakage, or investigating inflated validation metrics vs. production drops. Hands off metric/threshold selection to model-evaluation-and-threshold-optimization and estimator tuning to scikit-learn-model-development.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-science
---

# Model Validation and Data Leakage Audit

## 1. Purpose & Scope

This skill establishes unbiased generalization estimation through **data-generating-process (DGP) aligned splitting**, **strict test-set lockbox discipline**, **fold-scoped preprocessing**, and **systematic six-class leakage auditing**.

**Scope boundaries & handoffs:**
- **Upstream:** Expect schema/distribution profiling from `data-profiling-and-eda`, integrity contracts from `data-quality-and-validation`, and candidate feature specs from `feature-engineering`.
- **Downstream:** Hand off verified split indices and leak-free preprocessing skeletons to `scikit-learn-model-development` (estimator training/tuning), `time-series-analysis-and-forecasting` (forecasting models), `model-evaluation-and-threshold-optimization` (metrics, calibration, thresholds), and `model-error-analysis-and-interpretability` (residual/subgroup diagnostics).
- **Review gate:** Before final model promotion or benchmark claims, hand off to `scientific-methodology-reviewer`.

## 2. When to Activate

Activate this skill whenever you:
- Partition any dataset into train, validation, and test sets prior to modeling or target-informed EDA.
- Encounter repeated entities (patients, users, devices, stores, documents), time-ordered records, or overlapping forward-horizon labels.
- Suspect data leakage (near-perfect CV score, single feature dominating importance, large offline-to-production drop, or near-zero train/validation gap).
- Audit an existing notebook, training script, or PR for preprocessing leakage (global scaling, imputation, target encoding, TF-IDF, PCA, feature selection, or SMOTE run before splitting).
- Decide whether nested cross-validation is required versus a 3-way holdout split.

## 3. Prerequisites & Initial Inspection

Before selecting a splitter or running any model, inspect five properties of the dataset and runtime:

1. **Prediction-time contract:** Record the exact timestamp `t_predict` at which inference occurs in production and the label resolution timestamp `t_label_end = t_predict + horizon`. Every feature must be knowable at or before `t_predict`.
2. **Entity grain & hierarchy:** Identify primary row grain and all parent/cluster keys (`patient_id`, `clinic_id`, `user_id`, `account_id`, `document_id`, `source_image_id`). Check cardinality and rows-per-entity distribution.
3. **Temporal structure:** Inspect timestamp columns for monotonicity, timezone consistency, backfill/update timestamps (`updated_at` vs. `created_at`), and label horizon overlap.
4. **Duplicate & augmentation lineage:** Check exact duplicates, near-duplicates, and whether synthetic oversampling or image/text augmentation was applied upstream.
5. **Runtime & library versions:** Verify installed versions (`python -c "import sklearn, numpy, pandas; print(sklearn.__version__, numpy.__version__, pandas.__version__)"`) and available CPU cores/RAM before sizing CV loops.

## 4. Decision-Making Framework

### 4.1 Split Strategy by Data-Generating Process (DGP)

| Data-Generating Process | Recommended Splitter | When Unsuitable | Alternatives & Trade-Offs |
|---|---|---|---|
| **IID tabular classification** | `StratifiedKFold` | Repeated entities, temporal drift, or tiny rare strata | `RepeatedStratifiedKFold` for small $N < 2{,}000$; increases compute $R\times$ |
| **IID tabular regression** | `KFold` (shuffled) | Skewed continuous target with small $N$, groups, or time order | Quantile-binned stratified splitting for heavy-tailed targets |
| **Repeated entities / clusters** | `StratifiedGroupKFold` (cls) / `GroupKFold` (reg) | Strong temporal non-stationarity across groups | `GroupShuffleSplit` for single large holdout; watch fold size imbalance |
| **Time-ordered, non-overlapping labels** | Chronological holdout + `TimeSeriesSplit` | Labels span future horizon $H > \Delta t$ (e.g., 30-day forward return on daily rows) | Rolling fixed-window CV if older regimes decay; expanding window if stationary |
| **Time-ordered, overlapping horizon labels** | **Purged & Embargoed Rolling-Origin CV** | Strictly IID non-temporal data | Dropping overlapping rows reduces train $N$ near boundaries—required to stop lookahead |
| **Future time + unseen entities (cold-start)** | **2D Time + Group Holdout** (train: $t < T_0, g \in G_{\text{tr}}$; eval: $t \ge T_0, g \in G_{\text{ev}}$) | Production only predicts on existing entities (`warm-start`) | Warm-start future-time split if production always has entity history |

### 4.2 Nested CV vs. 3-Way Holdout

- **Use Nested CV** (outer loop estimates generalization; inner loop tunes hyperparameters/features) when $N < 10{,}000$, when comparing model families with different hyperparameter capacities, or when fold variance is high. Cost scales as $K_{\text{out}} \times K_{\text{in}} \times |\Theta|$.
- **Use a 3-Way Lockbox Split** (`train` / `val` or inner CV / locked `test`) when $N$ is large enough that a single held-out test set has narrow confidence intervals (e.g., $\ge 1{,}000$ minority-class events or $\ge 5{,}000$ regression rows) or when time order mandates a single latest-period test block.
- For full decision rules, purge/embargo geometry, and the 6-class leakage taxonomy, read [references/leakage-taxonomy-and-audit-checklist.md](references/leakage-taxonomy-and-audit-checklist.md) before designing complex temporal or hierarchical splits.

## 5. Step-by-Step Workflow

1. **Freeze the Test Lockbox First:** Carve out the held-out test set according to the DGP *before* EDA on target relationships, imputation, or feature selection. Store test row IDs in an immutable split manifest (JSON/Parquet) and **touch the test set exactly once** for final unbiased reporting.
2. **Audit Features Against Prediction Time:** Inspect every feature column against `t_predict`. Drop or recompute any post-outcome attribute (`days_since_cancellation`, `chargeback_flag`, `discharge_disposition`, `updated_at > t_predict`) and any unshifted rolling window that includes the current/future target.
3. **Construct DGP-Aligned CV Splits:** Instantiate the splitter from Section 4.1 on the development (`train_dev`) partition only. For overlapping horizons, enforce purge (`train_end_time <= val_start_time`) and embargo (`val_end_time + embargo <= next_train_start_time`).
4. **Encapsulate All Learned Transforms in a Pipeline:** Place imputers, scalers, encoders (`TargetEncoder`, `OneHotEncoder`), `TfidfVectorizer`, PCA, feature selectors, and resamplers (`SMOTE` via `imblearn.pipeline.Pipeline`) inside the CV pipeline so `.fit()` runs strictly on each training fold.
5. **Run Automated Split & Overlap Audits:** Execute [scripts/audit_splits.py](scripts/audit_splits.py) on exported train/val/test CSVs to verify zero exact-row overlap, zero unintended entity overlap, valid temporal boundaries (including label horizon purge), and acceptable target-rate drift.
6. **Run Behavioral Leakage Probes:** Check single-feature univariate ROC-AUC/$R^2$, adversarial validation (classifier predicting `is_test`), and shuffled-target permutation sanity checks.
7. **Inspect Diagnostic Red Flags & Remediate:** If any audit fails, remediate the root cause, regenerate splits/pipelines, and re-run steps 5–6. See [examples/leakage-audit-walkthrough.md](examples/leakage-audit-walkthrough.md) for a complete end-to-end remediation walkthrough.
8. **Evaluate Once on the Lockbox Test Set:** After freezing model family, features, hyperparameters, and decision threshold on CV/validation, score the locked test set once and report point estimates with uncertainty intervals.

## 6. Technical Implementation

### 6.1 Leak-Free Grouped CV + Pipeline (scikit-learn 1.5+)

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

num_cols = ["age", "prior_30d_visits", "lab_creatinine_lag1"]
low_card_cats = ["admission_type"]
high_card_cats = ["primary_dx_code"]

preprocess = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat_ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False), low_card_cats),
        ("cat_te", TargetEncoder(cv=5, smooth="auto", random_state=42), high_card_cats),
    ],
    remainder="drop",
)

pipe = Pipeline([
    ("prep", preprocess),
    ("clf", HistGradientBoostingClassifier(max_depth=5, random_state=42)),
])

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(
    pipe, X_dev, y_dev, groups=groups_dev, cv=cv,
    scoring=["roc_auc", "average_precision"], return_train_score=True,
)
print(f"Val ROC-AUC: {scores['test_roc_auc'].mean():.3f} +/- {scores['test_roc_auc'].std():.3f}")
```

### 6.2 Fold-Scoped Resampling (SMOTE Inside `imblearn` Pipeline)

Never run `SMOTE().fit_resample(X, y)` before splitting—synthetic minority samples interpolate across train and validation, severely inflating metrics. Always scope resampling inside each fold:

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression

imb_pipe = ImbPipeline([
    ("prep", preprocess),
    ("smote", SMOTE(random_state=42)),  # Applied ONLY to training folds during .fit()
    ("clf", LogisticRegression(max_iter=1000)),
])
```

### 6.3 Purged & Embargoed Temporal Split Generator

```python
def purged_embargoed_splits(
    times: pd.Series, label_end_times: pd.Series, n_splits: int = 4, embargo_days: int = 5
):
    """Yield date-aligned (train_idx, val_idx) with label-horizon purge and embargo."""
    unique_dates = np.sort(times.unique())
    date_blocks = np.array_split(unique_dates, n_splits + 1)
    embargo = pd.Timedelta(days=embargo_days)
    for k in range(1, n_splits + 1):
        val_dates = date_blocks[k]
        val_start, val_end = val_dates[0], val_dates[-1]
        val_mask = (times >= val_start) & (times <= val_end)
        # Purge: keep earlier rows whose label resolved before val_start (plus embargo buffer)
        train_mask = (times < val_start) & (label_end_times + embargo < val_start)
        train_idx, val_idx = np.flatnonzero(train_mask), np.flatnonzero(val_mask)
        if len(train_idx) > 0 and len(val_idx) > 0:
            yield train_idx, val_idx
```

### 6.4 Automated CLI Split Audit

Run [scripts/audit_splits.py](scripts/audit_splits.py) whenever materialized splits exist on disk:

```bash
python scripts/audit_splits.py \
  --train data/train.csv --eval data/val.csv \
  --entity-col patient_id --time-col visit_date \
  --target-col readmitted_30d --label-horizon-days 30 \
  --format json --strict
```

## 7. Validation & Quality Assurance

A pipeline is not verified simply because `cross_validate` exits `0`. Run these five mandatory checks:

1. **Split Invariant Assertions:** `set(train_entities).isdisjoint(val_entities)` (for group splits), `train_label_end.max() < val_time.min()` (for temporal splits), and `0` exact row overlaps via [scripts/audit_splits.py](scripts/audit_splits.py).
2. **Label-Permutation Sanity Test:** Shuffle `y_dev` randomly and re-run the exact CV pipeline. Expected ROC-AUC must collapse to ~0.50 ($\pm 0.03$) and $R^2 \le 0$. Any score significantly above chance proves target or pipeline leakage.
3. **Single-Feature Univariate Scan:** Score each feature independently against `y_dev`. Any single feature achieving near-ceiling AUC (>0.92 in noisy human/business domains) requires immediate lineage audit for target proxy leakage.
4. **Adversarial Validation:** Train a shallow tree classifier to distinguish `train` (`0`) vs. `val/test` (`1`) excluding raw timestamps/IDs. ROC-AUC near `0.50` indicates covariate parity; AUC `> 0.70` flags temporal drift, sampling bias, or split-specific encoding artifacts.
5. **Fold-to-Fold Variance & Train–Val Gap Inspection:** Report mean **and** std across folds alongside training scores. Inspect any fold whose metric deviates by $> 2\sigma$ from the mean (often caused by a single dominant group or regime break).

## 8. Failure Modes & Troubleshooting

| Symptom | Likely Root Cause | Diagnostic Check & Fix |
|---|---|---|
| **CV ROC-AUC 0.96–0.99 on noisy domain; production ~0.70** | Target leakage (post-outcome column), duplicate/SMOTE leakage before split, or entity leakage | Run univariate AUC scan + `audit_splits.py`; move SMOTE/scalers inside fold `Pipeline`; drop post-outcome columns |
| **Single feature holds >60% permutation importance** | Proxy for label (e.g., `days_since_cancellation`, `refund_amount`, nullness pattern set after event) | Trace ETL SQL/code for column creation timestamp vs. `t_predict`; remove or lag column |
| **Time-series CV beats production badly on multi-day horizons** | Standard `TimeSeriesSplit` leaks overlapping label windows across train/val boundary | Replace with purged + embargoed rolling-origin CV; verify `label_end_time < val_start_time` |
| **Test score drops every release despite "better" CV** | Test-set contamination (adaptive overfitting from repeated peeking/tuning on test) | Enforce lockbox protocol; mint a fresh out-of-time test holdout; track test access count |
| **Wide fold variance in `GroupKFold`** | One huge entity (e.g., top clinic/enterprise) dominates a single fold | Inspect group size distribution; use `StratifiedGroupKFold` and report macro-group + micro-row metrics |

## 9. Performance & Resource Optimization

- **Nested CV compute budget:** Running $5 \times 5$ nested CV with 50 grid/random search candidates trains $1{,}250$ pipelines. On constrained CPUs, prefer `RandomizedSearchCV` (20–30 draws), `HalvingRandomSearchCV`, or a 3-way lockbox split when $N$ is large.
- **Memory amplification with parallelism:** `cross_validate(..., n_jobs=-1)` duplicates memory across worker processes if inputs are copied. Cap `n_jobs` to `min(n_splits, physical_cores // 2)` and avoid oversubscribing OpenMP threads (`OMP_NUM_THREADS=1` when outer CV is parallelized).
- **Large-dataset auditing:** Never load 20 GB CSVs into pandas purely to check overlap. Stream hashes row-by-row (as implemented in [scripts/audit_splits.py](scripts/audit_splits.py)) or push deduplication/overlap queries into DuckDB/SQL/Polars lazy scans with column projection.
- **Adversarial validation subsampling:** When $N > 500{,}000$, run adversarial validation on a stratified random subsample of 50,000 rows per split—sufficient to detect covariate shift in seconds on CPU.

## 10. Security, Privacy & Responsible Engineering

- **PII protection in split manifests & audit logs:** Never write raw emails, SSNs, patient names, or raw medical record numbers into split logs or reports. Hash entity identifiers with a salted cryptographic digest (or use opaque surrogate keys) before logging overlap diagnostics.
- **Safe persistence of splits & pipelines:** Save split manifests as plain JSON, CSV, or Parquet (row IDs + fold integers)—never exchange untrusted `pickle` files for split definitions.
- **Fairness & external validity:** Grouping only by `patient_id` while sharing `clinic_id` across train and test measures within-clinic generalization, not cross-clinic transportability. Explicitly evaluate leave-one-site-out or subgroup-stratified validation when deploying models affecting people to expose demographic or site-level performance gaps.

## 11. Output Expectations

Every validation design or leakage audit deliverable MUST include:
1. **Split Design Specification:** Chosen DGP rationale, exact splitter parameters, purge/embargo widths, group keys, and lockbox test policy.
2. **Leakage Audit Report:** Pass/fail status across all 6 leakage classes with exact command outputs from [scripts/audit_splits.py](scripts/audit_splits.py) and behavioral probes (permutation test, univariate scan, adversarial validation).
3. **Verified Leak-Free Pipeline Code:** Runnable `Pipeline`/`ColumnTransformer` (or `imblearn` `Pipeline`) code with pinned random seeds and zero pre-split fitting.
4. **Uncertainty & Limitations Disclosure:** Cross-fold mean $\pm$ std, sample/group counts per fold, any unverified feature lineage assumptions (e.g., missing ETL timestamps), and known cold-start or regime-shift boundaries.

## 12. References

**Bundled references (open on demand):**
- [references/leakage-taxonomy-and-audit-checklist.md](references/leakage-taxonomy-and-audit-checklist.md) — Open when classifying leakage root causes, designing purged/embargoed temporal CV or 2D time+group splits, or deciding between nested CV and 3-way holdouts.
- [examples/leakage-audit-walkthrough.md](examples/leakage-audit-walkthrough.md) — Open when you need a concrete, runnable Python template demonstrating how to diagnose and remediate combined entity, temporal, target-proxy, and preprocessing leakage.
- [scripts/audit_splits.py](scripts/audit_splits.py) — Run via CLI to audit materialized train/val/test CSVs for row overlap, entity leakage, temporal/horizon boundary violations, duplicate rates, and target drift.

**Authoritative external documentation:**
- scikit-learn Cross-Validation Guide: https://scikit-learn.org/stable/modules/cross_validation.html
- scikit-learn Common Pitfalls & Data Leakage: https://scikit-learn.org/stable/common_pitfalls.html
- scikit-learn Pipelines & Composite Estimators: https://scikit-learn.org/stable/modules/compose.html
- imbalanced-learn Documentation (Fold-Scoped Resampling): https://imbalanced-learn.org/stable/
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (Ch. 7 Model Assessment & Selection): https://hastie.su.domains/ElemStatLearn/
- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice (3rd ed.)* (Time-Series CV): https://otexts.com/fpp3/
