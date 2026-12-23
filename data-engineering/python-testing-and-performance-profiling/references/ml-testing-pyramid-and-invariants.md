# ML Testing Pyramid, Mocking Policy & Hypothesis Invariant Catalog

This reference provides concrete test architecture, mocking rules, property-based invariant patterns, and ML-specific verification recipes for `pytest` (8.x) and `Hypothesis` (6.x).

---

## 1. The Data & ML Testing Pyramid

Traditional software testing pyramids assume deterministic business logic with exact expected outputs. Data and ML systems require an extended pyramid that verifies **data edge cases, mathematical invariants, split integrity, training-serving parity, training dynamics, and artifact round-trips**.

| Layer | Purpose | Typical Input | Speed | CI Cadence | Primary Failure Caught |
|---|---|---|---|---|---|
| **1. Unit & Edge-Case Matrix** | Verify exact behavior on known inputs & pathological boundaries | 0–20 synthetic rows | <50 ms/test | Every PR | Crashes on empty/null/unseen inputs, off-by-one bugs |
| **2. Property-Based (`Hypothesis`)** | Verify mathematical/structural invariants over broad randomized inputs | 50–200 generated arrays/records | 0.1–2 s/test | Every PR | Silent NaNs, broken monotonicity, order-dependent bugs |
| **3. Split & Leakage Guards** | Enforce entity disjointness, time ordering, fit-on-train-only | 50–500 synthetic rows | <200 ms/test | Every PR | Future lookahead, group overlap, global scaling leakage |
| **4. Training-Serving Parity** | Prove batch feature pipeline equals online single-row scoring | 20–100 diverse rows | <500 ms/test | Every PR | Training-serving skew, dtype/null handling divergence |
| **5. Serialization Round-Trip** | Save artifact to `tmp_path`, reload, compare outputs via `np.allclose` | Small fitted estimator | <1 s/test | Every PR | Broken custom pickling, missing state, schema drift |
| **6. Smoke Training** | Run 2–5 optimization steps on tiny separable synthetic data | 32–128 synthetic samples | 1–10 s/test | PR / nightly | Frozen weights, NaN gradients, wrong loss/shape wiring |
| **7. End-to-End Integration** | Run full CLI/pipeline on small representative snapshot | 500–5,000 rows | 5–60 s | Nightly / release | Wiring, path, config, and orchestration integration bugs |

---

## 2. `pytest` Architecture for Data & ML Code

### Fixture Scopes & Immutability

DataFrames and NumPy arrays are mutable. Sharing a mutable fixture across tests with `scope="module"` or `scope="session"` causes subtle order-dependent failures.

| Pattern | When to Use | Guardrail |
|---|---|---|
| **Factory fixture** (`def make_df(): ...`) | Default choice for tabular/array inputs | Returns a fresh object on every call with overridable `n`, `seed`, edge flags |
| **`tmp_path` (function scope)** | Testing Parquet/CSV/JSON/model save & reload | Auto-cleaned per test; never write artifacts into repo working tree |
| **`tmp_path_factory` (session/module)** | Large read-only fixture files or fitted baseline artifacts | Treat returned files as strictly read-only; never mutate in place |
| **Frozen NumPy arrays** | Shared read-only numeric fixtures | Call `arr.setflags(write=False)` before yielding so accidental mutation raises `ValueError` |

### Edge-Case Parametrization Matrix

Every tabular transform or feature function should be tested against this standard matrix via `@pytest.mark.parametrize`:

| Edge Case | What to Pass | Expected Contract |
|---|---|---|
| Empty DataFrame | `pd.DataFrame(columns=EXPECTED_COLS)` | Returns empty output with exact expected schema/dtypes (no `IndexError`/`ZeroDivisionError`) |
| Single-row inference | 1-row DataFrame (`len == 1`) | Succeeds without squeezing 2D arrays to 1D or failing `std(ddof=1)` -> NaN |
| All-null column | Column of all `np.nan` / `None` / `pd.NA` | Imputes deterministically or raises explicit validation error—never leaks silent NaN downstream |
| Unseen category | Category value absent during `.fit()` | Maps cleanly to unknown bucket / zero vector / fallback prior without `KeyError` |
| Extreme numeric values | `0.0`, `-0.0`, `1e15`, `-1e15`, `np.inf`, `-np.inf` | Clipped, scaled, or rejected explicitly without overflow to `inf`/`nan` |
| Constant-variance feature | All identical values (`[5.0, 5.0, 5.0]`) | Scaler avoids division by zero (`std == 0` -> scale = `1.0`, output `0.0`) |
| Non-default DataFrame index | Shuffled / string / non-contiguous index (`index=[10, 3, 99]`) | Output preserves or resets index intentionally without NaN misalignment on join/assign |
| Timezone & DST timestamps | UTC vs naive vs offset-aware timestamps | Normalizes to UTC or fails fast on mixed timezones |

### Strict Mocking Policy (Boundary-Only Mocking)

**Rule:** Mock ONLY external I/O boundaries and non-deterministic system interfaces. NEVER mock the transformation, aggregation, SQL logic, or estimator under test.

| Boundary Type | Mock or Real? | Preferred Tool |
|---|---|---|
| External HTTP API / feature store client / S3 bucket | **Mock** | `monkeypatch.setattr`, `unittest.mock.patch`, or local fake/in-memory stub |
| Current wall clock (`datetime.now`) / env vars | **Mock** | `monkeypatch.setenv`, injectable `clock` parameter |
| Local filesystem I/O | **Real (isolated)** | `tmp_path` fixture |
| SQLite / DuckDB analytical query logic | **Real (in-memory)** | `:memory:` database populated with tiny fixture tables |
| NumPy / pandas / Polars / scikit-learn / PyTorch transforms | **NEVER mock** | Execute real code on small deterministic synthetic data |

**Anti-pattern (tautological test):**
```python
# BAD: mocks the very normalization function under test—proves nothing!
def test_pipeline_bad(monkeypatch):
    monkeypatch.setattr("my_pkg.features.normalize_amounts", lambda df: df)
    out = run_scoring_pipeline(sample_df)
    assert len(out) == len(sample_df)
```

**Correct pattern (mock external loader only, run real transform):**
```python
# GOOD: injects synthetic data at the I/O boundary; executes real feature & scoring code
def test_pipeline_good(monkeypatch, make_transactions):
    df = make_transactions(n=12, seed=7)
    monkeypatch.setattr("my_pkg.io.fetch_from_warehouse", lambda query: df.copy())
    scores = run_scoring_pipeline(query="ignored")
    assert scores.shape == (12,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
```

---

## 3. Hypothesis Invariant Catalog for Data & ML

Use `Hypothesis` to express domain truths that must hold for *all* valid inputs, not just hand-picked examples.

| Invariant | Mathematical Statement | Applicable Transforms / Models |
|---|---|---|
| **Shape & Index Preservation** | `len(f(X)) == len(X)` and index alignment preserved | Row-wise feature transforms, encoders, batch predictors |
| **Finiteness (No NaN/Inf)** | `isfinite(X)` (or handled nulls) => `isfinite(f(X))` | Imputers, scalers, log/box-cox transforms, model scores |
| **Idempotency** | `f(f(x)) == f(x)` | Clipping, deduplication, whitespace/case normalization, rounding, sorting |
| **Monotonicity** | `x1 <= x2` => `f(x1) <= f(x2)` | `log1p`, sigmoid, rank transforms, monotonic GBDTs, risk calibration |
| **Permutation Invariance** | `f(P @ X) == P @ f(X)` (row-wise) or `agg(P @ X) == agg(X)` | Stateless row transforms, batch inference, summary aggregations |
| **Bounded Probabilities** | `0 <= p <= 1` and `sum(p, axis=-1) ≈ 1` | Classifiers, softmax heads, calibrated probability pipelines |
| **Scale / Shift Invariance** | `zscore(a*x + b) ≈ zscore(x)` for `a > 0` | Standardizers, cosine similarity, correlation metrics |
| **Conservation / Accounting** | `sum(allocated_parts) ≈ total` | Normalization weights, stratified split sizes (`len(train) + len(test) == len(full)`) |
| **Determinism Under Seed** | `f(X, seed=s) == f(X, seed=s)` | Samplers, synthetic generators, seeded estimators |

### Hypothesis Configuration Best Practices
- **Avoid slow DataFrame generation:** Generating wide pandas DataFrames directly with `hypothesis.extra.pandas` can trigger `HealthCheck.too_slow`. Prefer generating compact NumPy arrays with `hypothesis.extra.numpy.arrays(...)` and wrapping them in a DataFrame inside the test.
- **CI stability:** Set `@settings(max_examples=100, deadline=None)` for NumPy/ML tests so variable CI CPU speeds do not cause false `DeadlineExceeded` errors. Use `derandomize=True` in deterministic CI profiles or commit shrunk failing examples as explicit `@pytest.mark.parametrize` regression tests.
- **Avoid trivial vacuous filtering:** Do not abuse `assume(...)` to discard >50% of generated inputs; instead constrain the strategy bounds directly (e.g., `min_value=-1e4, max_value=1e4, allow_nan=False`).

---

## 4. ML-Specific Test Patterns

### A. Training-Serving Equivalence Test
Batch training pipelines often operate on pandas/Polars DataFrames while online serving operates on single JSON/dict payloads. Test both paths against the exact same records:

```python
def test_training_serving_parity(fitted_preprocessor, make_transactions):
    batch_df = make_transactions(n=25, seed=123)
    batch_matrix = fitted_preprocessor.transform_batch(batch_df)

    online_rows = [
        fitted_preprocessor.transform_single(record)
        for record in batch_df.to_dict(orient="records")
    ]
    online_matrix = np.vstack(online_rows)

    assert batch_matrix.shape == online_matrix.shape
    np.testing.assert_allclose(batch_matrix, online_matrix, rtol=1e-6, atol=1e-8)
```

Include null values, unseen categories, and extreme floats in `batch_df`—those are where batch vs. online code most frequently diverges (e.g., `pd.isna(None)` vs `math.isnan(None)` raising `TypeError`).

### B. Leakage & Split-Invariant Tests
1. **Entity / Group Disjointness:**
   `assert set(train_df["entity_id"]).isdisjoint(test_df["entity_id"])`
2. **Strict Temporal Cutoff (Forecasting / Event Data):**
   `assert train_df["event_ts"].max() < test_df["event_ts"].min()`
   (When embargo windows are required, assert `(test_min - train_max) >= embargo_delta`.)
3. **Fit-on-Train-Only Contamination Test:**
   Fit pipeline twice: once on `(train_df, test_df)` and once on `(train_df, mutated_test_df)` where `mutated_test_df` has extreme values (`1e9`) or flipped labels. Verify that fitted parameters (scaler means/stds, encoder vocabularies, model weights) are **bitwise identical**. Any difference proves test-set leakage!

### C. Smoke Training Test (PyTorch / Iterative Learners)
A smoke training test validates training mechanics in seconds without waiting for real dataset convergence:
- Construct a tiny, linearly separable synthetic batch (`N=64`, `D=8`) with a fixed seed.
- Record initial parameter clones and initial loss.
- Run 5–10 optimizer steps on the same batch.
- Assert:
  1. Output shape and dtype match target contract.
  2. All losses and gradients are finite (`torch.isfinite`).
  3. At least one trainable parameter actually changed (`not torch.allclose(p_before, p_after)`).
  4. Final loss is strictly lower than initial loss (`loss_final < loss_init * 0.9`).

### D. Serialization Round-Trip Test
- Fit estimator / preprocessor on synthetic data and compute `preds_before = model.predict_proba(X_test)`.
- Save to `tmp_path / "artifact..."` using a safe format (`json` + `.npz`, `safetensors`, `torch.save(state_dict)` + `torch.load(..., weights_only=True)`, `onnx`, or `skops.io`).
- Instantiate a **fresh** object from the saved file (do not reuse in-memory references).
- Compute `preds_after` and assert `np.testing.assert_allclose(preds_before, preds_after, rtol=1e-6, atol=1e-8)`.
