# Worked Example: Leak-Free Mixed-Type Feature Pipeline in scikit-learn

This executable example demonstrates an end-to-end, leak-free feature-engineering workflow for a synthetic timestamped transaction-risk dataset containing:
- Skewed numerical features with missing values and outliers (`amount`, `account_age_days`)
- Low-cardinality categoricals (`channel`, `device_os`)
- High-cardinality categorical (`merchant_id`) with long-tail unseen levels at test time
- UTC timestamp (`event_ts`) transformed into cyclical `sin`/`cos` (linear model) vs. integer calendar parts (GBDT)
- Short free-text descriptions (`memo_text`) compressed via `TfidfVectorizer` + `TruncatedSVD`
- Strictly lagged per-customer rolling spend features (`.shift(1)`), verified with a Future-Perturbation Test
- Side-by-side chronological CV ablation comparing a minimal baseline against model-family-specific pipelines (`LogisticRegression` vs. `HistGradientBoostingClassifier`)

*(Designed for Python 3.11+, NumPy 2.x, pandas 2.2+, scikit-learn 1.5+; verify installed versions locally before running.)*

---

## Complete Executable Script

```python
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
    TargetEncoder,
)


def fill_missing_text(series: pd.Series) -> pd.Series:
    """Replace null text entries with empty strings before TF-IDF vectorization."""
    return series.fillna("").astype(str)


def make_synthetic_transactions(n_rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic timestamped mixed-type transaction data with realistic quirks."""
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp("2025-01-01 00:00:00+00:00")
    offsets_min = np.sort(rng.integers(0, 60 * 24 * 90, size=n_rows))
    event_ts = start_ts + pd.to_timedelta(offsets_min, unit="min")

    customer_ids = rng.integers(1, 250, size=n_rows)
    # Long-tail high-cardinality merchants (400 merchants, Zipf-like skew)
    raw_m = rng.zipf(a=1.6, size=n_rows)
    merchant_ids = np.array([f"M_{min(int(v), 400):04d}" for v in raw_m])
    # Introduce brand-new merchants exclusively in the final 20% time window
    late_mask = np.arange(n_rows) >= int(0.8 * n_rows)
    new_merch_mask = late_mask & (rng.random(n_rows) < 0.15)
    merchant_ids[new_merch_mask] = [f"M_NEW_{i:03d}" for i in rng.integers(1, 60, size=new_merch_mask.sum())]

    amount = rng.lognormal(mean=3.6, sigma=1.1, size=n_rows)
    account_age_days = rng.gamma(shape=2.0, scale=120.0, size=n_rows)
    channel = rng.choice(["web", "ios", "android", "pos", "api"], size=n_rows, p=[0.4, 0.25, 0.25, 0.08, 0.02])
    device_os = rng.choice(["ios", "android", "windows", "macos", "linux"], size=n_rows, p=[0.3, 0.3, 0.22, 0.15, 0.03])

    risky_merchants = {f"M_{i:04d}" for i in range(1, 40) if i % 4 == 0}
    memo_vocab_normal = ["coffee shop", "grocery market", "utility bill", "monthly transit", "book store"]
    memo_vocab_risky = ["urgent wire transfer", "crypto gift voucher", "overnight cash advance", "international wire"]

    hour = pd.Series(event_ts).dt.hour.to_numpy()
    is_night = ((hour >= 1) & (hour <= 5)).astype(float)
    is_risky_m = np.isin(merchant_ids, list(risky_merchants)).astype(float)

    logit = (
        -3.1
        + 0.55 * np.log1p(amount) / 4.0
        - 0.003 * account_age_days
        + 1.15 * is_risky_m
        + 0.90 * is_night
        + 0.70 * (channel == "web").astype(float)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob)

    memos = np.where(
        rng.random(n_rows) < np.where(y == 1, 0.45, 0.05),
        rng.choice(memo_vocab_risky, size=n_rows),
        rng.choice(memo_vocab_normal, size=n_rows),
    )

    # Inject MAR/MNAR missingness
    age_missing_prob = np.where(y == 1, 0.22, 0.06)
    account_age_days = np.where(rng.random(n_rows) < age_missing_prob, np.nan, account_age_days)
    amount = np.where(rng.random(n_rows) < 0.02, np.nan, amount)
    device_os = np.where(rng.random(n_rows) < 0.04, None, device_os)

    return pd.DataFrame(
        {
            "event_id": np.arange(n_rows),
            "customer_id": customer_ids,
            "event_ts": event_ts,
            "amount": amount,
            "account_age_days": account_age_days,
            "channel": channel,
            "device_os": device_os,
            "merchant_id": merchant_ids,
            "memo_text": memos,
            "is_fraud": y,
        }
    )


def add_lagged_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal per-customer historical spend features (no lookahead)."""
    out = df.sort_values(["customer_id", "event_ts", "event_id"]).copy()
    grp = out.groupby("customer_id", sort=False)["amount"]

    out["prev_3_mean_amt"] = grp.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    out["prev_3_cnt"] = grp.transform(lambda s: s.shift(1).rolling(3, min_periods=1).count()).fillna(0.0)
    out["amt_to_prev_3_ratio"] = out["amount"] / (out["prev_3_mean_amt"].fillna(out["amount"]) + 1e-6)
    out["memo_char_len"] = out["memo_text"].fillna("").str.len().astype(np.float32)

    # Restore chronological order for time-series splitting
    return out.sort_values(["event_ts", "event_id"]).reset_index(drop=True)


class DatetimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract UTC datetime features in cyclical (linear/NN) or calendar-integer (tree) mode."""

    def __init__(self, mode: str = "cyclical") -> None:
        self.mode = mode

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> DatetimeFeatureExtractor:
        if self.mode not in {"cyclical", "tree"}:
            raise ValueError(f"Unsupported mode: {self.mode}")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        ts = pd.to_datetime(X.iloc[:, 0], utc=True)
        hour = ts.dt.hour.to_numpy(dtype=np.float64) + ts.dt.minute.to_numpy(dtype=np.float64) / 60.0
        dow = ts.dt.dayofweek.to_numpy(dtype=np.float64)
        is_weekend = (dow >= 5).astype(np.float64)
        if self.mode == "cyclical":
            return np.column_stack(
                [
                    np.sin(2.0 * np.pi * hour / 24.0),
                    np.cos(2.0 * np.pi * hour / 24.0),
                    np.sin(2.0 * np.pi * dow / 7.0),
                    np.cos(2.0 * np.pi * dow / 7.0),
                    is_weekend,
                ]
            )
        return np.column_stack([ts.dt.hour.to_numpy(dtype=np.float64), dow, is_weekend])

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if self.mode == "cyclical":
            return np.array(["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend"])
        return np.array(["hour_int", "dow_int", "is_weekend"])


def build_pipelines() -> dict[str, Pipeline]:
    """Return raw baseline plus engineered Linear and GBDT pipelines."""
    raw_num = ["amount", "account_age_days"]
    eng_num = ["amount", "account_age_days", "prev_3_mean_amt", "prev_3_cnt", "amt_to_prev_3_ratio", "memo_char_len"]
    low_cat = ["channel", "device_os"]
    high_cat = ["merchant_id"]

    baseline_prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), raw_num),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
                    ]
                ),
                low_cat,
            ),
        ],
        remainder="drop",
    )
    baseline_lr = Pipeline([("prep", baseline_prep), ("clf", LogisticRegression(max_iter=1000, C=1.0))])

    linear_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                        ("pwr", PowerTransformer(method="yeo-johnson", standardize=False)),
                        ("sc", RobustScaler()),
                    ]
                ),
                eng_num,
            ),
            (
                "low_cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.02)),
                    ]
                ),
                low_cat,
            ),
            (
                "high_cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("te", TargetEncoder(smooth="auto", cv=5, target_type="binary", random_state=42)),
                        ("sc", RobustScaler()),
                    ]
                ),
                high_cat,
            ),
            ("dt", DatetimeFeatureExtractor(mode="cyclical"), ["event_ts"]),
            (
                "text",
                Pipeline(
                    [
                        ("fill", FunctionTransformer(fill_missing_text, validate=False)),
                        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=300, min_df=3, sublinear_tf=True)),
                        ("svd", TruncatedSVD(n_components=8, random_state=42)),
                        ("sc", RobustScaler()),
                    ]
                ),
                "memo_text",
            ),
        ],
        remainder="drop",
    )
    engineered_lr = Pipeline([("prep", linear_prep), ("clf", LogisticRegression(max_iter=1000, C=0.5))])

    gbdt_prep = ColumnTransformer(
        transformers=[
            # GBDT handles NaNs natively and is invariant to monotonic scaling
            ("num", "passthrough", eng_num),
            (
                "low_cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2),
                low_cat,
            ),
            (
                "high_cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("te", TargetEncoder(smooth="auto", cv=5, target_type="binary", random_state=42)),
                    ]
                ),
                high_cat,
            ),
            ("dt", DatetimeFeatureExtractor(mode="tree"), ["event_ts"]),
            (
                "text",
                Pipeline(
                    [
                        ("fill", FunctionTransformer(fill_missing_text, validate=False)),
                        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=300, min_df=3, sublinear_tf=True)),
                        ("svd", TruncatedSVD(n_components=8, random_state=42)),
                    ]
                ),
                "memo_text",
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,  # HistGradientBoostingClassifier requires dense arrays
    )
    engineered_gbdt = Pipeline(
        [
            ("prep", gbdt_prep),
            ("clf", HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=150, random_state=42)),
        ]
    )

    return {
        "baseline_linear": baseline_lr,
        "engineered_linear": engineered_lr,
        "engineered_gbdt": engineered_gbdt,
    }


def verify_no_lookahead(raw_df: pd.DataFrame) -> None:
    """Future-perturbation test: corrupting t > cutoff must not alter lagged features at t <= cutoff."""
    cutoff = raw_df["event_ts"].quantile(0.7)
    base = add_lagged_customer_features(raw_df)

    corrupted = raw_df.copy()
    future_mask = corrupted["event_ts"] > cutoff
    corrupted.loc[future_mask, "amount"] = 1.0e8
    corrupted.loc[future_mask, "is_fraud"] = 1 - corrupted.loc[future_mask, "is_fraud"]
    pert = add_lagged_customer_features(corrupted)

    cols = ["prev_3_mean_amt", "prev_3_cnt", "amt_to_prev_3_ratio"]
    pd.testing.assert_frame_equal(
        base.loc[base["event_ts"] <= cutoff, cols].reset_index(drop=True),
        pert.loc[pert["event_ts"] <= cutoff, cols].reset_index(drop=True),
        rtol=1e-12,
        atol=1e-12,
    )


def verify_edge_case_inference(fitted_pipe: Pipeline) -> None:
    """Confirm pipeline survives unseen merchants, all-null numerics, negative values, and empty text."""
    stress_batch = pd.DataFrame(
        {
            "event_ts": [pd.Timestamp("2025-05-01 03:15:00+00:00"), pd.Timestamp("2025-05-02 18:45:00+00:00")],
            "amount": [np.nan, -15.0],
            "account_age_days": [np.nan, 0.0],
            "prev_3_mean_amt": [np.nan, 1e6],
            "prev_3_cnt": [0.0, 3.0],
            "amt_to_prev_3_ratio": [np.nan, -0.5],
            "memo_char_len": [0.0, 12.0],
            "channel": ["unseen_channel", None],
            "device_os": [None, "harmony_os"],
            "merchant_id": ["M_NEVER_SEEN", None],
            "memo_text": [None, "brand new unseen tokens xyz"],
        }
    )
    preds = fitted_pipe.predict_proba(stress_batch)[:, 1]
    assert preds.shape == (2,) and np.all(np.isfinite(preds)), f"Invalid stress predictions: {preds}"


def main() -> None:
    raw_df = make_synthetic_transactions(n_rows=3000, seed=42)
    verify_no_lookahead(raw_df)

    df = add_lagged_customer_features(raw_df)
    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]
    X_train, y_train = train_df.drop(columns=["is_fraud"]), train_df["is_fraud"]
    X_test, y_test = test_df.drop(columns=["is_fraud"]), test_df["is_fraud"]

    tscv = TimeSeriesSplit(n_splits=4)
    pipelines = build_pipelines()

    for name, pipe in pipelines.items():
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=tscv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        verify_edge_case_inference(pipe)
        test_prob = pipe.predict_proba(X_test)[:, 1]
        print(
            f"{name:18s} | "
            f"CV ROC-AUC={cv_res['test_roc_auc'].mean():.4f}±{cv_res['test_roc_auc'].std():.4f} | "
            f"CV PR-AUC={cv_res['test_pr_auc'].mean():.4f}±{cv_res['test_pr_auc'].std():.4f} | "
            f"Holdout ROC-AUC={roc_auc_score(y_test, test_prob):.4f} | "
            f"Holdout PR-AUC={average_precision_score(y_test, test_prob):.4f}"
        )


if __name__ == "__main__":
    main()
```

---

## Key Design Takeaways

1. **Zero Train/Test Leakage:** Every stateful step (`SimpleImputer`, `PowerTransformer`, `RobustScaler`, `OneHotEncoder`, `TargetEncoder`, `TfidfVectorizer`, `TruncatedSVD`) sits inside `ColumnTransformer` -> `Pipeline` and is fit strictly inside each `TimeSeriesSplit` training fold.
2. **Model-Family Specialization:** `engineered_linear` applies `add_indicator=True`, Yeo-Johnson power transform, `RobustScaler`, infrequent-bucket `OneHotEncoder`, and cyclical `sin`/`cos` datetimes. `engineered_gbdt` skips monotonic scaling and imputation on numerics (using native NaN handling) and uses integer datetime parts.
3. **Unseen Merchant Resilience:** `TargetEncoder` falls back to the training global prior for brand-new merchants (`M_NEW_*`) in the final 20% time window, verified by `verify_edge_case_inference`.
4. **Falsifiable Temporal Check:** `verify_no_lookahead` proves that corrupting future amounts and labels cannot change historical lagged rolling features.
