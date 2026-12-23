# Worked Examples: Leak-Free Tabular Pipeline, Tuning, Custom Transformer & Safe Persistence

This file contains two self-contained, executable scikit-learn (1.5–1.7+) worked examples:
1. **End-to-End Grouped Tabular Classification:** `ColumnTransformer` + `Pipeline` comparing `LogisticRegression` vs. `HistGradientBoostingClassifier`, `StratifiedGroupKFold` multi-metric `cross_validate`, `RandomizedSearchCV` with single-level parallelism, `skops.io` allowlisted persistence + SHA-256 manifest, and round-trip/edge-case verification.
2. **Custom Stateful Transformer (scikit-learn 1.6+) + `TransformedTargetRegressor`:** Compliant `BaseEstimator`/`TransformerMixin` using `__sklearn_tags__`, `validate_data`, `check_is_fitted`, and `check_estimator`.

---

## Example 1: Grouped Tabular Classification Pipeline, Tuning & Safe Persistence

**Scenario:** Predict account default (`y` $\in \{0, 1\}$, ~15% positive rate) across 6,000 invoices belonging to 1,200 distinct business accounts (`account_id`). Because the same account appears in multiple invoices, all splits and cross-validation folds **must** keep each `account_id` strictly in one partition (`StratifiedGroupKFold`). Features include skewed numerics with missing values, low-cardinality categoricals, and a medium-cardinality `industry_code`.

```python
"""Executable scikit-learn 1.5-1.7+ grouped tabular ML pipeline and tuning workflow.

Dependencies: numpy, pandas, scipy, scikit-learn>=1.5, threadpoolctl
Optional (recommended for safe persistence): skops>=0.10
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, TargetEncoder
from threadpoolctl import threadpool_limits

try:
    import skops.io as sio

    HAS_SKOPS = True
except ImportError:
    HAS_SKOPS = False


def make_synthetic_grouped_dataset(n_rows: int = 6000, n_groups: int = 1200, seed: int = 42):
    """Generate a realistic grouped tabular dataset with NaNs, skew, and non-linear signal."""
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, n_groups, size=n_rows)
    group_risk = rng.normal(0.0, 0.7, size=n_groups)[groups]

    invoice_amt = np.exp(rng.normal(6.0, 1.1, size=n_rows))
    days_overdue = np.maximum(0.0, rng.normal(12.0, 15.0, size=n_rows))
    utilization = rng.beta(2.0, 5.0, size=n_rows)
    region = rng.choice(["NA", "EU", "APAC", "LATAM"], size=n_rows, p=[0.45, 0.30, 0.15, 0.10])
    plan = rng.choice(["starter", "growth", "enterprise"], size=n_rows, p=[0.5, 0.35, 0.15])
    industry = rng.choice([f"IND_{i:02d}" for i in range(45)], size=n_rows)

    # Inject realistic missingness
    days_overdue[rng.random(n_rows) < 0.10] = np.nan
    utilization[rng.random(n_rows) < 0.08] = np.nan
    region = pd.Series(region, dtype="object")
    region[rng.random(n_rows) < 0.03] = np.nan

    # Non-linear data-generating logit (interaction + group effect)
    overdue_filled = np.nan_to_num(days_overdue, nan=20.0)
    util_filled = np.nan_to_num(utilization, nan=0.45)
    ind_effect = np.isin(industry, ["IND_03", "IND_11", "IND_27"]).astype(float) * 1.1
    logits = (
        -2.6
        + 0.35 * np.log1p(invoice_amt / 100.0)
        + 0.045 * overdue_filled
        + 2.2 * util_filled * (overdue_filled > 15.0)
        + ind_effect
        + group_risk
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, probs)

    X = pd.DataFrame(
        {
            "invoice_amt": invoice_amt,
            "days_overdue": days_overdue,
            "utilization": utilization,
            "region": region,
            "plan": plan,
            "industry": industry,
        }
    )
    return X, y, pd.Series(groups, name="account_id")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    print(
        f"Runtime: python={platform.python_version()}, cpus={os.cpu_count()}, "
        f"sklearn={sklearn.__version__}, numpy={np.__version__}, "
        f"scipy={scipy.__version__}, pandas={pd.__version__}"
    )

    X, y, groups = make_synthetic_grouped_dataset()
    num_cols = ["invoice_amt", "days_overdue", "utilization"]
    low_cat_cols = ["region", "plan"]
    high_cat_cols = ["industry"]

    # 1. Lock a group-disjoint holdout test split (20% of groups) BEFORE any modeling
    outer_split = StratifiedGroupKFold(n_splits=5)
    train_idx, test_idx = next(outer_split.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y[train_idx], y[test_idx]
    g_train, g_test = groups.iloc[train_idx], groups.iloc[test_idx]

    assert set(g_train).isdisjoint(set(g_test)), "Group leakage detected between train and test!"
    print(f"Split: train={len(X_train)} ({y_train.mean():.3f} pos), test={len(X_test)} ({y_test.mean():.3f} pos)")

    # 2. Define model-family-specific pipelines (all stateful steps inside Pipeline)
    dummy_pipe = DummyClassifier(strategy="prior")

    linear_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", RobustScaler()),
                ]),
                num_cols,
            ),
            (
                "low_cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    (
                        "ohe",
                        OneHotEncoder(
                            handle_unknown="infrequent_if_exist",
                            min_frequency=0.02,
                            sparse_output=True,
                        ),
                    ),
                ]),
                low_cat_cols,
            ),
            (
                "high_cat",
                Pipeline([
                    ("te", TargetEncoder(smooth="auto", cv=5, target_type="binary", random_state=42)),
                    ("scale", RobustScaler()),
                ]),
                high_cat_cols,
            ),
        ],
        remainder="drop",
    )
    linear_pipe = Pipeline([
        ("prep", linear_prep),
        ("clf", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42)),
    ])

    # HistGradientBoosting handles NaNs natively and does not require numeric scaling
    hgb_prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                ),
                low_cat_cols + high_cat_cols,
            ),
        ],
        remainder="drop",
    )
    cat_indices = list(range(len(num_cols), len(num_cols) + len(low_cat_cols) + len(high_cat_cols)))
    hgb_pipe = Pipeline([
        ("prep", hgb_prep),
        (
            "clf",
            HistGradientBoostingClassifier(
                categorical_features=cat_indices,
                early_stopping=True,
                random_state=42,
            ),
        ),
    ])

    # 3. Multi-metric group-aware CV baseline comparison (with train score overfit check)
    cv = StratifiedGroupKFold(n_splits=5)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "neg_log_loss": "neg_log_loss",
    }

    # Prevent OpenMP/BLAS oversubscription when parallelizing CV workers
    with threadpool_limits(limits=1):
        for name, est in [("Dummy", dummy_pipe), ("LogisticRegression", linear_pipe), ("HGBDT_default", hgb_pipe)]:
            res = cross_validate(
                est, X_train, y_train, cv=cv, groups=g_train,
                scoring=scoring, return_train_score=True, n_jobs=-1,
            )
            print(
                f"{name:18s} | val PR-AUC={res['test_pr_auc'].mean():.4f}±{res['test_pr_auc'].std():.4f} "
                f"(train={res['train_pr_auc'].mean():.4f}) | "
                f"val ROC-AUC={res['test_roc_auc'].mean():.4f}"
            )

        # 4. RandomizedSearchCV on HGBDT (beats brute-force GridSearchCV on 4+ continuous params)
        search = RandomizedSearchCV(
            estimator=hgb_pipe,
            param_distributions={
                "clf__learning_rate": loguniform(0.015, 0.2),
                "clf__max_leaf_nodes": randint(15, 64),
                "clf__min_samples_leaf": randint(15, 100),
                "clf__l2_regularization": loguniform(1e-3, 10.0),
            },
            n_iter=20,
            cv=cv,
            scoring=scoring,
            refit="pr_auc",
            return_train_score=True,
            random_state=42,
            n_jobs=-1,
        )
        search.fit(X_train, y_train, groups=g_train)

    best_idx = search.best_index_
    print(
        f"\nTuned HGBDT best CV PR-AUC={search.best_score_:.4f} "
        f"(train={search.cv_results_['mean_train_pr_auc'][best_idx]:.4f})"
    )
    print(f"Best params: {search.best_params_}")
    best_model = search.best_estimator_

    # 5. Edge-case inference checks (unseen categories, NaNs, single-row DataFrame)
    edge_df = pd.DataFrame(
        [
            {
                "invoice_amt": np.nan,
                "days_overdue": 180.0,
                "utilization": np.nan,
                "region": "ANTARCTICA_UNSEEN",
                "plan": None,
                "industry": "IND_999_NEW",
            }
        ]
    )
    edge_prob = best_model.predict_proba(edge_df)[:, 1]
    assert edge_prob.shape == (1,) and np.isfinite(edge_prob[0]), "Edge-case inference failed!"

    # 6. Safe persistence (skops.io with explicit allowlist inspection) + pinned version manifest
    out_dir = Path("artifacts_example")
    out_dir.mkdir(exist_ok=True)
    orig_test_probs = best_model.predict_proba(X_test)[:, 1]

    if HAS_SKOPS:
        model_path = out_dir / "hgb_pipeline.skops"
        sio.dump(best_model, model_path)
        untrusted = sio.get_untrusted_types(file=model_path)
        # Explicitly inspect/verify against a reviewed allowlist rather than trusting blindly
        allowed_prefixes = ("sklearn.", "numpy.", "scipy.", "builtins.")
        disallowed = [t for t in untrusted if not t.startswith(allowed_prefixes)]
        assert not disallowed, f"Refusing to load unexpected types: {disallowed}"
        reloaded = sio.load(model_path, trusted=untrusted)
    else:
        model_path = out_dir / "hgb_pipeline.joblib"
        joblib.dump(best_model, model_path, compress=3)
        reloaded = joblib.load(model_path)

    manifest = {
        "artifact": model_path.name,
        "format": "skops" if HAS_SKOPS else "joblib",
        "sha256": sha256_file(model_path),
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
        },
        "feature_columns": list(X_train.columns),
        "cv_pr_auc_mean": float(search.best_score_),
    }
    (out_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 7. Round-trip verification & single final untouched holdout evaluation
    reloaded_test_probs = reloaded.predict_proba(X_test)[:, 1]
    assert np.allclose(orig_test_probs, reloaded_test_probs, rtol=1e-6, atol=1e-8), "Round-trip mismatch!"
    print(
        f"Holdout Test (untouched): PR-AUC={average_precision_score(y_test, reloaded_test_probs):.4f}, "
        f"ROC-AUC={roc_auc_score(y_test, reloaded_test_probs):.4f}"
    )
    print(f"Saved artifact + manifest to {out_dir.resolve()} (round-trip verified).")


if __name__ == "__main__":
    main()
```

---

## Example 2: Compliant Custom Transformer (scikit-learn 1.6+) & `TransformedTargetRegressor`

**Scenario:** A regression pipeline needs a stateful `QuantileClipper` transformer that caps extreme numeric outliers using **train-fold** quantiles while tolerating `NaN` values, plus log-target scaling via `TransformedTargetRegressor`.

```python
"""Custom stateful scikit-learn 1.6+ transformer verified with check_estimator
and paired with TransformedTargetRegressor.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.utils.estimator_checks import check_estimator
from sklearn.utils.validation import check_is_fitted, validate_data


class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip numeric columns to quantile bounds learned strictly in fit()."""

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def fit(self, X, y=None):
        if not (0.0 <= self.lower_q < self.upper_q <= 1.0):
            raise ValueError("Require 0.0 <= lower_q < upper_q <= 1.0")
        X = validate_data(self, X, ensure_all_finite="allow-nan", dtype="numeric")
        # Handle all-NaN columns safely by falling back to (-inf, +inf)
        with np.errstate(all="ignore"):
            low = np.nanquantile(X, self.lower_q, axis=0)
            high = np.nanquantile(X, self.upper_q, axis=0)
        self.lower_bounds_ = np.where(np.isnan(low), -np.inf, low)
        self.upper_bounds_ = np.where(np.isnan(high), np.inf, high)
        return self

    def transform(self, X):
        check_is_fitted(self, attributes=["lower_bounds_", "upper_bounds_"])
        X = validate_data(self, X, reset=False, ensure_all_finite="allow-nan", dtype="numeric")
        return np.clip(X, self.lower_bounds_, self.upper_bounds_)


if __name__ == "__main__":
    # 1. Verify full scikit-learn Estimator API compliance (clone, set_params, NaN tags, etc.)
    check_estimator(QuantileClipper())
    print("check_estimator(QuantileClipper()) passed!")

    # 2. Compose inside Pipeline + TransformedTargetRegressor for skewed positive targets
    rng = np.random.default_rng(7)
    X = rng.normal(size=(800, 6))
    X[0, 0] = 500.0  # Extreme outlier
    X[5, 2] = np.nan
    y = np.expm1(2.0 + 0.8 * np.clip(X[:, 0], -3, 3) - 0.5 * X[:, 1] + rng.normal(0, 0.3, size=800))

    inner_pipe = Pipeline([
        ("clip", QuantileClipper(lower_q=0.01, upper_q=0.99)),
        ("imp", SimpleImputer(strategy="median")),
        ("scale", RobustScaler()),
        ("reg", Ridge(alpha=1.0)),
    ])
    model = TransformedTargetRegressor(
        regressor=inner_pipe,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=True,
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        model, X, y, cv=cv,
        scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"},
        return_train_score=True,
    )
    print(
        f"CV MAE={-scores['test_mae'].mean():.3f} (train={-scores['train_mae'].mean():.3f}) | "
        f"CV RMSE={-scores['test_rmse'].mean():.3f}"
    )

    # Confirm predictions are automatically back on the original target scale
    model.fit(X[:600], y[:600])
    preds = model.predict(X[600:])
    print(
        f"Holdout MAE={mean_absolute_error(y[600:], preds):.3f}, "
        f"RMSE={root_mean_squared_error(y[600:], preds):.3f}"
    )
```
