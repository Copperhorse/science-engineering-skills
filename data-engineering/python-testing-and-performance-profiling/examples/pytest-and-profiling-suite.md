# Worked Examples: ML Pytest + Hypothesis Suite & ETL Profiling

These two self-contained, executable examples demonstrate:
1. A complete `pytest` + `Hypothesis` test suite covering edge cases, mathematical invariants, training-serving parity, leakage/split guards, smoke training, and safe serialization round-trips.
2. An evidence-first profiling script using Python stdlib (`cProfile`, `pstats`, `tracemalloc`, `time.perf_counter`, `time.process_time`, `resource.getrusage`) to diagnose and fix a slow, memory-heavy ETL step while proving numerical equivalence.

---

## Example 1: Feature Preprocessing & Scoring Module + `pytest` / `Hypothesis` Suite

### Module Under Test (`risk_pipeline.py`)

```python
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KNOWN_CHANNELS = ("web", "ios", "android")
FEATURE_COLUMNS = ("log_amount_z", "is_web", "is_ios", "is_android")


def _clean_amount(value: Any) -> float:
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(fval):
        return 0.0
    return float(np.clip(fval, 0.0, 1e6))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))


@dataclass
class RiskModelArtifact:
    amount_mean: float
    amount_std: float
    weights: np.ndarray
    bias: float

    @classmethod
    def fit(cls, train_df: pd.DataFrame, y: np.ndarray, lr: float = 0.2, steps: int = 40) -> "RiskModelArtifact":
        if len(train_df) == 0:
            raise ValueError("Cannot fit RiskModelArtifact on empty DataFrame")
        cleaned = np.array([_clean_amount(v) for v in train_df["amount"].to_numpy()], dtype=np.float64)
        log_amt = np.log1p(cleaned)
        mean = float(np.mean(log_amt))
        std = float(np.std(log_amt))
        safe_std = std if std > 1e-12 else 1.0

        artifact = cls(amount_mean=mean, amount_std=safe_std, weights=np.zeros(4, dtype=np.float64), bias=0.0)
        X = artifact.transform_batch(train_df)
        y_arr = np.asarray(y, dtype=np.float64)

        for _ in range(steps):
            probs = _sigmoid(X @ artifact.weights + artifact.bias)
            err = probs - y_arr
            artifact.weights -= lr * (X.T @ err) / len(y_arr)
            artifact.bias -= lr * float(np.mean(err))
        return artifact

    def transform_batch(self, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.empty((0, len(FEATURE_COLUMNS)), dtype=np.float64)
        raw_amt = pd.to_numeric(df["amount"], errors="coerce").to_numpy(dtype=np.float64)
        finite_amt = np.where(np.isfinite(raw_amt), raw_amt, 0.0)
        clipped = np.clip(finite_amt, 0.0, 1e6)
        log_amt_z = (np.log1p(clipped) - self.amount_mean) / self.amount_std

        channels = df["channel"].fillna("").astype(str).to_numpy()
        one_hot = np.column_stack([(channels == ch).astype(np.float64) for ch in KNOWN_CHANNELS])
        return np.column_stack([log_amt_z, one_hot])

    def transform_single(self, record: dict[str, Any]) -> np.ndarray:
        amt = _clean_amount(record.get("amount"))
        log_amt_z = (np.log1p(amt) - self.amount_mean) / self.amount_std
        raw_ch = record.get("channel")
        ch = "" if (raw_ch is None or pd.isna(raw_ch)) else str(raw_ch)
        one_hot = [1.0 if ch == known else 0.0 for known in KNOWN_CHANNELS]
        return np.array([log_amt_z, *one_hot], dtype=np.float64)

    def predict_proba_batch(self, df: pd.DataFrame) -> np.ndarray:
        X = self.transform_batch(df)
        return _sigmoid(X @ self.weights + self.bias)

    def save(self, path: Path) -> None:
        payload = {
            "amount_mean": self.amount_mean,
            "amount_std": self.amount_std,
            "weights": self.weights.tolist(),
            "bias": self.bias,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RiskModelArtifact":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            amount_mean=float(payload["amount_mean"]),
            amount_std=float(payload["amount_std"]),
            weights=np.asarray(payload["weights"], dtype=np.float64),
            bias=float(payload["bias"]),
        )


def temporal_entity_split(df: pd.DataFrame, cutoff_ts: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df.loc[df["event_ts"] < cutoff_ts].copy()
    train_entities = set(train["user_id"])
    test = df.loc[(df["event_ts"] >= cutoff_ts) & (~df["user_id"].isin(train_entities))].copy()
    return train, test
```

### Automated Test Suite (`test_risk_pipeline.py`)

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

from risk_pipeline import RiskModelArtifact, temporal_entity_split


@pytest.fixture(scope="module")
def make_events():
    def _factory(n: int = 40, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
        rng = np.random.default_rng(seed)
        amounts = rng.lognormal(mean=3.2, sigma=0.9, size=n)
        channels = rng.choice(["web", "ios", "android"], size=n)
        timestamps = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
        user_ids = np.arange(n)  # unique per event for clean split demo
        df = pd.DataFrame({
            "user_id": user_ids,
            "event_ts": timestamps,
            "amount": amounts,
            "channel": channels,
        })
        y = (np.log1p(amounts) > 3.2).astype(np.float64)
        return df, y
    return _factory


@pytest.fixture(scope="module")
def fitted_artifact(make_events) -> RiskModelArtifact:
    """Module-scoped read-only artifact compatible with Hypothesis @given tests."""
    df, y = make_events(n=60, seed=7)
    return RiskModelArtifact.fit(df, y, lr=0.25, steps=50)


@pytest.mark.parametrize(
    "rows",
    [
        [],  # empty DataFrame
        [{"amount": 25.0, "channel": "web"}],  # single-row inference
        [{"amount": np.nan, "channel": None}, {"amount": None, "channel": "ios"}],  # all-null amounts
        [{"amount": 1e12, "channel": "unseen_kiosk"}, {"amount": -50.0, "channel": "android"}],  # extreme + unseen
    ],
)
def test_transform_edge_cases(fitted_artifact, rows):
    df = pd.DataFrame(rows, columns=["amount", "channel"])
    X = fitted_artifact.transform_batch(df)
    probs = fitted_artifact.predict_proba_batch(df)
    assert X.shape == (len(df), 4)
    assert probs.shape == (len(df),)
    assert np.isfinite(X).all()
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_constant_amount_column_does_not_divide_by_zero():
    df = pd.DataFrame({"amount": [10.0, 10.0, 10.0], "channel": ["web", "ios", "web"]})
    y = np.array([0.0, 1.0, 0.0])
    art = RiskModelArtifact.fit(df, y, steps=5)
    assert np.isfinite(art.transform_batch(df)).all()


@settings(max_examples=80, deadline=None)
@given(
    hnp.arrays(
        np.float64,
        shape=hnp.array_shapes(min_dims=1, max_dims=1, min_side=2, max_side=40),
        elements=st.floats(min_value=-1e5, max_value=1e7, allow_nan=False, allow_infinity=False),
    )
)
def test_hypothesis_permutation_and_probability_invariants(fitted_artifact, amounts):
    channels = np.resize(["web", "ios", "android", "unknown"], len(amounts))
    df = pd.DataFrame({"amount": amounts, "channel": channels})
    probs = fitted_artifact.predict_proba_batch(df)

    # Bounded probabilities & finite features
    assert probs.shape == (len(amounts),)
    assert np.isfinite(probs).all()
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Row permutation invariance
    perm = np.arange(len(amounts))[::-1]
    probs_perm = fitted_artifact.predict_proba_batch(df.iloc[perm].reset_index(drop=True))
    np.testing.assert_allclose(probs_perm, probs[perm], rtol=1e-12, atol=1e-12)


def test_training_serving_parity(fitted_artifact):
    df = pd.DataFrame({
        "amount": [0.0, 15.5, np.nan, -10.0, 2e7],
        "channel": ["web", "ios", None, "unseen", "android"],
    })
    batch_X = fitted_artifact.transform_batch(df)
    online_X = np.vstack([
        fitted_artifact.transform_single(rec) for rec in df.to_dict(orient="records")
    ])
    np.testing.assert_allclose(batch_X, online_X, rtol=1e-12, atol=1e-12)


def test_split_and_fit_leakage_guards(make_events):
    df, y = make_events(n=50, seed=11)
    cutoff = df["event_ts"].iloc[30]
    train_df, test_df = temporal_entity_split(df, cutoff_ts=cutoff)

    assert len(train_df) > 0 and len(test_df) > 0
    assert set(train_df["user_id"]).isdisjoint(test_df["user_id"])
    assert train_df["event_ts"].max() < test_df["event_ts"].min()

    # Contamination guard: mutating test-side rows in full dataset must not alter fitted state
    art_clean = RiskModelArtifact.fit(train_df, y[train_df.index], steps=10)
    mutated_full = df.copy()
    mutated_full.loc[test_df.index, "amount"] = 1e12
    train_mut, _ = temporal_entity_split(mutated_full, cutoff_ts=cutoff)
    art_after = RiskModelArtifact.fit(train_mut, y[train_mut.index], steps=10)
    assert art_clean.amount_mean == art_after.amount_mean
    np.testing.assert_array_equal(art_clean.weights, art_after.weights)


def test_smoke_training_decreases_loss(make_events):
    df, y = make_events(n=80, seed=99)
    art0 = RiskModelArtifact.fit(df, y, lr=0.3, steps=0)
    art1 = RiskModelArtifact.fit(df, y, lr=0.3, steps=25)

    def bce(art: RiskModelArtifact) -> float:
        p = np.clip(art.predict_proba_batch(df), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    assert not np.allclose(art0.weights, art1.weights)
    assert bce(art1) < bce(art0) * 0.75


def test_serialization_roundtrip(fitted_artifact, tmp_path, make_events):
    df, _ = make_events(n=15, seed=5)
    preds_before = fitted_artifact.predict_proba_batch(df)

    artifact_path = tmp_path / "risk_model.json"
    fitted_artifact.save(artifact_path)
    reloaded = RiskModelArtifact.load(artifact_path)

    preds_after = reloaded.predict_proba_batch(df)
    np.testing.assert_allclose(preds_before, preds_after, rtol=1e-12, atol=1e-12)
```

**Run command:**
```bash
pytest -v test_risk_pipeline.py
```

---

## Example 2: Profiling & Optimizing a Slow, Memory-Heavy Python ETL Step (`profile_etl.py`)

This standalone script uses only stdlib (`cProfile`, `pstats`, `tracemalloc`, `time`, `resource`) plus `numpy` to diagnose a slow per-row Python dictionary/loop aggregation and prove both speedup and numerical parity after vectorizing.

```python
from __future__ import annotations

import cProfile
import gc
import io
import pstats
import resource
import sys
import time
import tracemalloc

import numpy as np


def make_synthetic_batch(n_rows: int = 120_000, n_groups: int = 500, seed: int = 42):
    rng = np.random.default_rng(seed)
    group_ids = rng.integers(0, n_groups, size=n_rows, dtype=np.int64)
    amounts = rng.lognormal(mean=2.5, sigma=0.7, size=n_rows)
    return group_ids, amounts, n_groups


def aggregate_slow_python(group_ids: np.ndarray, amounts: np.ndarray, n_groups: int) -> np.ndarray:
    """Baseline anti-pattern: per-row Python boxing + list accumulation."""
    buckets: dict[int, list[float]] = {g: [] for g in range(n_groups)}
    for g, amt in zip(group_ids.tolist(), amounts.tolist()):
        buckets[g].append(amt if amt > 0.0 else 0.0)
    means = np.zeros(n_groups, dtype=np.float64)
    for g, vals in buckets.items():
        if vals:
            means[g] = sum(vals) / len(vals)
    return means


def aggregate_vectorized(group_ids: np.ndarray, amounts: np.ndarray, n_groups: int) -> np.ndarray:
    """Optimized: zero Python row loops, single-pass NumPy bincount."""
    clipped = np.maximum(amounts, 0.0)
    sums = np.bincount(group_ids, weights=clipped, minlength=n_groups)
    counts = np.bincount(group_ids, minlength=n_groups)
    return np.divide(sums, counts, out=np.zeros(n_groups, dtype=np.float64), where=counts > 0)


def benchmark_and_profile(name: str, fn, *args, warmup: int = 1, repeats: int = 5):
    for _ in range(warmup):
        fn(*args)

    walls, cpus = [], []
    for _ in range(repeats):
        gc.collect()
        t0, c0 = time.perf_counter(), time.process_time()
        out = fn(*args)
        walls.append(time.perf_counter() - t0)
        cpus.append(time.process_time() - c0)

    gc.collect()
    tracemalloc.start()
    snap1 = tracemalloc.take_snapshot()
    pr = cProfile.Profile()
    pr.enable()
    out = fn(*args)
    pr.disable()
    snap2 = tracemalloc.take_snapshot()
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss_raw / (1024 * 1024) if sys.platform == "darwin" else rss_raw / 1024

    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).strip_dirs().sort_stats("tottime").print_stats(5)
    top_diff = snap2.compare_to(snap1, "lineno")[:2]

    print(f"\n=== {name} ===")
    print(
        f"median_wall={np.median(walls)*1e3:.2f} ms | "
        f"p95_wall={np.percentile(walls, 95)*1e3:.2f} ms | "
        f"median_cpu={np.median(cpus)*1e3:.2f} ms | "
        f"peak_py_mem={peak_py_bytes / (1024**2):.2f} MiB | "
        f"process_max_rss={rss_mb:.1f} MiB"
    )
    print("Top cProfile self-time (tottime) lines:")
    print(buf.getvalue().strip())
    if top_diff:
        print("Top tracemalloc delta:", top_diff[0])
    return out, float(np.median(walls))


def main() -> None:
    group_ids, amounts, n_groups = make_synthetic_batch()
    out_slow, t_slow = benchmark_and_profile("Baseline (Python loop)", aggregate_slow_python, group_ids, amounts, n_groups)
    out_fast, t_fast = benchmark_and_profile("Optimized (NumPy bincount)", aggregate_vectorized, group_ids, amounts, n_groups)

    # Always prove numerical parity after optimization
    np.testing.assert_allclose(out_slow, out_fast, rtol=1e-12, atol=1e-12)
    print(f"\nParity verified (np.allclose). Speedup: {t_slow / t_fast:.1f}x")


if __name__ == "__main__":
    main()
```

**Run command:**
```bash
python profile_etl.py
```

**Interpreting the output:**
- `cProfile` (`tottime`) immediately highlights `aggregate_slow_python` and `list.append` (`ncalls` = 120,000) as the dominant hotspot, and `tracemalloc` flags the Python list/float boxing allocations.
- Switching to `np.bincount` eliminates Python object creation and row loops, reducing wall time by >15–30x and slashing Python traced heap usage from several MiB to a few KiB while proving `np.allclose` parity.
