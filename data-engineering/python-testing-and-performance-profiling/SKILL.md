---
name: python-testing-and-performance-profiling
description: >-
  Design and run automated pytest and Hypothesis test suites and disciplined CPU/memory profiling for Python data, ETL, and ML pipelines. Covers ML-specific testing (feature edge cases, mathematical invariants, training-serving parity, leakage/split guards, smoke training, serialization round-trips) and evidence-first profiling (time.perf_counter, pytest-benchmark, cProfile/pstats, py-spy, line_profiler, tracemalloc, memray, CI regression gates). Use when writing tests for transforms or models, diagnosing slowdowns or memory spikes, or gating performance regressions. Hand off schema contracts to data-quality-and-validation, refactoring to python-data-science-engineering, and GPU/VRAM sizing to hardware-aware-ml-training-and-inference.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-engineering
---

# Python Testing and Performance Profiling

## Purpose & Scope

Build high-signal automated test suites and run evidence-based CPU/memory profiling for Python data pipelines, feature transforms, and machine learning code. This skill enforces two core engineering rules: **verify mathematical and data invariants against real code** (never mock away the logic under test) and **always measure before optimizing**.

**Explicit handoffs to adjacent skills:**
- **Dataset schema contracts & production data checks** (Pandera, Great Expectations, dbt tests) -> `data-quality-and-validation`.
- **Packaging, typing, modular refactoring, and config structure** -> `python-data-science-engineering`.
- **Statistical split design & deep leakage auditing across experiments** -> `model-validation-and-data-leakage-audit`.
- **SQL query plans and database bottlenecks** (`EXPLAIN ANALYZE`) -> `sql-engineering-and-query-optimization`.
- **GPU/VRAM budgeting, mixed precision, ONNX/INT8 quantization** -> `hardware-aware-ml-training-and-inference`.
- **Model serving endpoints, load testing, and production drift alerts** -> `model-serving-and-monitoring`.

---

## When to Activate

Activate this skill when the user asks to:
- Write or harden `pytest` suites for feature engineering, ETL transforms, scoring modules, or ML pipelines.
- Add property-based tests (`Hypothesis`) for numerical invariants, permutation invariance, idempotency, or probability bounds.
- Verify training-serving parity, temporal/entity split isolation, smoke training convergence, or model serialization round-trips.
- Diagnose slow Python ETL/ML steps, high CPU usage, GIL contention, memory spikes, or gradual memory leaks.
- Benchmark candidate implementations or add non-flaky performance/memory regression gates in CI.

---

## Prerequisites & Initial Inspection

Before writing tests or profiling, inspect the execution environment and installed tool versions:

```bash
python --version
python -c "import os, platform; print(platform.platform(), 'CPUs:', os.cpu_count())"
python -c "
for pkg in ('pytest', 'hypothesis', 'numpy', 'pandas', 'polars', 'pytest_benchmark', 'line_profiler', 'memray'):
    try:
        m = __import__(pkg)
        print(f'{pkg}: {getattr(m, \"__version__\", \"installed\")}')
    except ImportError:
        print(f'{pkg}: not installed')
"
```

- Inspect existing `pyproject.toml`, `pytest.ini`, `conftest.py`, and CI workflows before creating parallel configs.
- Check available RAM (`free -h` on Linux) and avoid loading full production files into unit tests or initial profile runs; start with a representative, fixed-size slice.
- Always prefer stdlib tools (`cProfile`, `pstats`, `tracemalloc`, `time.perf_counter`, `timeit`, `resource`) when third-party profilers are absent.

---

## Decision-Making Framework

### 1. Choosing the Right Test Layer

| Test Layer | Best For | Unsuitable When | Trade-Offs & Alternatives |
|---|---|---|---|
| **Unit + `@pytest.mark.parametrize`** | Edge cases: empty DataFrame, single row, all-null column, unseen categories, extreme outliers | Discovering unknown input combinations across continuous domains | Fast (<1s), explicit failure cases; pair with Hypothesis for broader input coverage |
| **Property-Based (`Hypothesis`)** | Mathematical & pipeline invariants: monotonicity, idempotency, shape, permutation invariance, `[0, 1]` bounds | Heavy I/O, slow model training, or non-deterministic external services | Catches subtle corner cases automatically; cap `max_examples` and generate arrays over wide DataFrames |
| **Training-Serving Parity** | Proving batch DataFrame pipeline equals online single-row scoring function | Batch-only offline analytics with no online path | Prevents silent skew; compare with `np.allclose` + explicit `rtol`/`atol` |
| **Leakage & Split Guard** | Enforcing disjoint entity IDs, strict `train_max_ts < test_min_ts`, fit-on-train-only | Statistical validity of business metrics (hand off to `model-validation-and-data-leakage-audit`) | Cheap structural invariant; run on every PR |
| **Smoke Training Test** | Catching broken gradients, shape mismatches, NaN losses, or frozen parameters in 2–5 steps | Measuring final generalization accuracy or hyperparameter optimality | Runs in seconds on synthetic data; never assert strict production AUC |
| **Serialization Round-Trip** | Verifying save -> reload reproduces predictions within tolerance (`np.allclose`) | Testing cross-major-version compatibility without pinned envs | Catches custom-object/dtype/schema serialization bugs early |

### 2. Choosing the Right Profiling & Benchmarking Tool

| Tool | Measures | Overhead & C-Extension Visibility | Unsuitable When |
|---|---|---|---|
| `time.perf_counter()` / `timeit` | Wall-clock latency (compare vs `time.process_time()` to separate CPU from I/O) | Negligible; measures end-to-end including C calls | Locating *which* function or line inside a pipeline is slow |
| `pytest-benchmark` | Repeatable micro/meso benchmarks with warmup, stats, and baseline comparison | Low; CI-friendly JSON comparison | Profiling multi-minute distributed jobs or memory spikes |
| `cProfile` + `pstats` | Deterministic function-level `ncalls`, `tottime` (self), and `cumtime` (inclusive) | Moderate (5–30%); shows C call boundary time, not C internals | Tight micro-loops distorted by call-hook overhead or live production processes |
| `py-spy` | Statistical sampling CPU flamegraphs (`--native` for C/C++/Rust/NumPy) | Very low (<5%); safe for staging/production and sees native frames | Counting exact call counts for short sub-10ms scripts |
| `line_profiler` (`kernprof`) | Exact per-line timing inside targeted pure-Python functions | High if applied broadly; pure-Python lines only | Profiling an entire codebase blindly—narrow to 1–3 functions via `cProfile` first |
| `tracemalloc` (stdlib) | Python heap allocations (`PyMem_*`), snapshot diffs for leaks, peak traced bytes | Moderate–high; **misses** direct C/NumPy/Arrow/PyTorch `malloc`/`mmap` | Diagnosing native buffer spikes (pair with `memray` or `resource.getrusage`) |
| `memray` + `resource.getrusage` | Peak RSS + native & Python heap flamegraphs (`--native`) | Low–moderate (Linux/macOS); sees NumPy/Arrow/PyTorch C allocations | Windows environments (use `tracemalloc` + OS RSS counters instead) |

For deeper test taxonomy, invariant formulas, and profiling diagnostics, open [references/ml-testing-pyramid-and-invariants.md](references/ml-testing-pyramid-and-invariants.md) and [references/profiling-and-benchmarking-playbook.md](references/profiling-and-benchmarking-playbook.md).

---

## Step-by-Step Workflow

### Workflow A: Building a Data/ML Test Suite
1. **Map boundaries and contracts:** Identify pure transforms, stateful fit/transform estimators, external I/O boundaries (DB, S3, HTTP), and serving paths.
2. **Design isolated fixtures:** Put immutable factory fixtures and `tmp_path` helpers in `conftest.py`; pin `np.random.default_rng(seed)` for deterministic synthetic data.
3. **Cover the edge-case matrix:** Use `@pytest.mark.parametrize` for empty input, 1-row inference, all-null column, unseen categories, duplicate keys, and extreme values.
4. **Encode invariants with Hypothesis:** Add `@given` tests for finite outputs, shape/index alignment, monotonicity, idempotency, permutation invariance, and bounded probabilities.
5. **Add ML structural tests:** Implement training-serving parity, split/leakage guards, 2-step smoke training, and serialization round-trip checks.
6. **Verify failure detection:** Temporarily break a transform or inject leakage locally to confirm tests actually fail, then restore and run `pytest -v`.

### Workflow B: Evidence-First Performance & Memory Optimization
1. **Lock correctness first:** Write or run a parity test capturing reference outputs (`np.allclose` / `assert_frame_equal`) before touching code.
2. **Establish baseline metrics:** Measure median + p95 wall time (`perf_counter`), CPU time (`process_time`), and peak RSS (`ru_maxrss`) across realistic data sizes with warmup iterations.
3. **Classify the bottleneck:** Compare `wall` vs `cpu` time (`wall >> cpu` => I/O, lock, or sync wait; `wall ≈ cpu` => single-core compute; `cpu > wall` => multi-threaded native code).
4. **Profile before editing:** Run `cProfile`/`pstats` (sort by `cumtime` and `tottime`) or `py-spy` for CPU; run `tracemalloc` snapshot diffs and `memray`/RSS for memory.
5. **Optimize the top hotspot only:** Replace row loops/`.apply()` with vectorization, eliminate intermediate copies, stream/chunk I/O, or hoist repeated work—never optimize cold paths.
6. **Re-measure and verify parity:** Confirm outputs match baseline within tolerance and report before/after metrics, speedups, and peak memory deltas.

---

## Technical Implementation

### 1. Pytest Fixtures, Edge-Case Matrix, and Boundary-Only Mocking

Mock **only** external I/O boundaries (HTTP clients, object stores, clocks, databases)—never mock the data transformation, estimator, or math under test.

```python
import numpy as np
import pandas as pd
import pytest

@pytest.fixture
def make_transactions():
    """Factory fixture returning fresh DataFrames so mutations never leak across tests."""
    def _factory(n: int = 8, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        return pd.DataFrame({
            "user_id": np.arange(n) % 4,
            "amount": rng.lognormal(mean=3.0, sigma=0.8, size=n),
            "channel": rng.choice(["web", "ios", "android"], size=n),
        })
    return _factory

@pytest.mark.parametrize("amounts", [
    [],                        # empty input
    [42.0],                    # single-row inference
    [np.nan, np.nan],          # all-null column
    [0.0, 1e12, -5.0],         # extreme outlier & negative value
])
def test_log1p_clip_edge_cases(amounts):
    arr = np.asarray(amounts, dtype=np.float64)
    cleaned = np.nan_to_num(np.clip(arr, 0.0, 1e6), nan=0.0)
    out = np.log1p(cleaned)
    assert out.shape == arr.shape
    assert np.isfinite(out).all()
    assert (out >= 0.0).all()
```

### 2. Hypothesis Invariants & ML Structural Guards

```python
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

@settings(max_examples=100, deadline=None)
@given(hnp.arrays(np.float64, shape=hnp.array_shapes(min_dims=1, max_dims=1, max_side=64),
                  elements=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False)))
def test_sigmoid_probability_invariants(logits):
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))
    assert probs.shape == logits.shape
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    # Monotonicity: sorted inputs produce non-decreasing probabilities
    order = np.argsort(logits)
    assert np.all(np.diff(probs[order]) >= -1e-12)
```

For full split-leakage guards, training-serving parity, smoke training, and serialization round-trip tests, see [examples/pytest-and-profiling-suite.md](examples/pytest-and-profiling-suite.md).

### 3. Stdlib CPU (`cProfile`) & Memory (`tracemalloc` + RSS) Profiling

```python
import cProfile, pstats, resource, statistics, sys, time, tracemalloc

def profile_callable(fn, *args, warmup: int = 1, repeats: int = 5):
    for _ in range(warmup):
        fn(*args)
    walls, cpus = [], []
    for _ in range(repeats):
        t0, c0 = time.perf_counter(), time.process_time()
        fn(*args)
        walls.append(time.perf_counter() - t0)
        cpus.append(time.process_time() - c0)

    tracemalloc.start()
    snap1 = tracemalloc.take_snapshot()
    pr = cProfile.Profile()
    pr.enable()
    result = fn(*args)
    pr.disable()
    snap2 = tracemalloc.take_snapshot()
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss_raw / (1024 * 1024) if sys.platform == "darwin" else rss_raw / 1024
    stats = pstats.Stats(pr).strip_dirs().sort_stats("cumtime")
    walls_sorted = sorted(walls)
    p95_idx = min(len(walls_sorted) - 1, int(0.95 * len(walls_sorted)))
    return {
        "result": result,
        "median_wall_s": statistics.median(walls),
        "p95_wall_s": walls_sorted[p95_idx],
        "median_cpu_s": statistics.median(cpus),
        "peak_py_mb": peak_py_bytes / (1024 * 1024),
        "peak_rss_mb": rss_mb,
        "top_allocs": snap2.compare_to(snap1, "lineno")[:5],
        "stats": stats,
    }
```

### 4. Non-Flaky CI Performance Regression Gates

Avoid brittle absolute wall-clock assertions (`assert elapsed < 0.02`) on shared CI runners. Instead:
- Compare relative throughput via `pytest-benchmark` (`pytest --benchmark-compare=baseline --benchmark-compare-fail=median:25%`) on dedicated runners, OR
- Assert **algorithmic scaling** (`t(4*N) / t(N) < 6.0` to catch accidental $O(N^2)$ regressions) and **allocation/peak-memory ceilings** (`peak_py_mb < budget_mb`), which are far less noisy than CPU clock jitter.

---

## Validation & Quality Assurance

- **Verify test efficacy:** Confirm tests fail when an invariant is intentionally broken (e.g., removing NaN handling or leaking test stats into a scaler); green tests that never fail on bugs are worthless.
- **Pin seeds & Hypothesis reproduction:** Record failing Hypothesis `@reproduce_failure` seeds as explicit `@pytest.mark.parametrize` regression cases.
- **Prove optimization parity:** Always assert numeric equivalence (`np.allclose` / `pandas.testing.assert_frame_equal`) between baseline and optimized implementations on both normal and edge-case inputs.
- **Report measured evidence only:** Cite exact commands run, test counts, and measured before/after metrics; never estimate speedups or claim tests passed without executing them.

---

## Failure Modes & Troubleshooting

| Failure Mode | Symptom | Diagnosis & Fix |
|---|---|---|
| **Over-mocking logic under test** | Tests stay green even when feature math is broken | Replace mocks of internal transforms with real tiny fixtures; restrict `monkeypatch`/`mock` to external I/O boundaries |
| **Shared mutable fixture pollution** | Tests pass individually but fail in different order | Switch to factory fixtures or return `.copy()`; run with randomized order (`pytest-randomly`) |
| **`tracemalloc` blind to native RAM spike** | Peak RSS jumps by GBs while `tracemalloc` reports a few MB | `tracemalloc` omits C/NumPy/Arrow/PyTorch `malloc`; profile with `memray --native` and inspect `ru_maxrss` |
| **Misreading `cProfile` `tottime` vs `cumtime`** | Optimizing an outer wrapper function yields 0% speedup | Sort by both `cumtime` (call chain) and `tottime` (actual self work); drill into the leaf function or excessive `ncalls` |
| **Flaky CI timing assertions** | Random PR failures under noisy CI CPU load | Replace raw wall-clock caps with scaling-ratio checks, allocation limits, or `pytest-benchmark` on pinned runners |
| **Microbenchmark traps** | Artificial 10x speedup that disappears in production | Add warmup runs, use realistic non-cached input sizes, check GC overhead, and include serialization/I/O if end-to-end |

---

## Performance & Resource Optimization

- **Keep unit suites fast:** Target <10s for unit + property tests on synthetic data; mark heavy integration/training tests with `@pytest.mark.slow` and parallelize independent tests via `pytest -n auto` (`pytest-xdist`).
- **Scope expensive fixtures carefully:** Use `scope="module"` or `scope="session"` only for strictly read-only fixtures (e.g., loaded static model weights or immutable lookup tables).
- **Control profiling overhead:** Use `py-spy` (sampling) for long-running or production workloads; reserve `cProfile`, `line_profiler`, and `tracemalloc` for bounded representative slices.
- **Target high-leverage Python bottlenecks first:** Eliminate per-row Python loops (`df.iterrows()`, `df.apply(axis=1)`), redundant DataFrame copies, repeated regex/schema compilation, and unnecessary Python-to-C type boxing.

---

## Security, Privacy & Responsible Engineering

- **Never use real PII or raw production dumps** in unit test fixtures, committed snapshots, or public benchmark scripts; generate synthetic distributions with `np.random.default_rng`.
- **Safe deserialization in round-trip tests:** Never load untrusted `pickle` or `joblib` files; use `torch.load(..., weights_only=True)`, `safetensors`, ONNX, `skops.io`, or JSON + NumPy arrays for untrusted boundaries.
- **Sanitize profiling artifacts:** Heap dumps, `memray` captures, and `py-spy` traces can expose environment strings, tokens, or record payloads—keep them out of git and shared logs.
- **Production profiler safety:** Obtain explicit authorization before attaching `py-spy` or native profilers to live multi-tenant services (`ptrace` permissions and latency impact).

---

## Output Expectations

Every testing or profiling deliverable must include:
1. **Exact commands executed** (e.g., `pytest -v`, `python profile_etl.py`) and observed exit status / pass counts.
2. **Test coverage map** listing edge cases, invariants, parity/leakage/smoke/serialization tests, and any mocked I/O boundaries.
3. **Profiling evidence table** (when optimizing): baseline vs. optimized median/p95 wall time, CPU time, peak traced memory and peak RSS, top `cProfile` (`cumtime`/`tottime`) or `memray` hotspots, and verified output parity.
4. **Known limits & caveats:** Environment hardware, sample size profiled, non-deterministic tolerances, and any unverified third-party tools.

---

## References

- **Local deep guides (open as needed):**
  - Open [references/ml-testing-pyramid-and-invariants.md](references/ml-testing-pyramid-and-invariants.md) when designing ML test hierarchies, Hypothesis invariant libraries, mocking policies, or training-serving parity and leakage guards.
  - Open [references/profiling-and-benchmarking-playbook.md](references/profiling-and-benchmarking-playbook.md) when choosing between `cProfile`, `py-spy`, `line_profiler`, `tracemalloc`, and `memray`, interpreting `tottime` vs `cumtime`, or avoiding microbenchmark and CI flakiness traps.
  - Open [examples/pytest-and-profiling-suite.md](examples/pytest-and-profiling-suite.md) for a complete runnable `pytest` + `Hypothesis` test suite and stdlib `cProfile` + `tracemalloc` ETL profiling workflow.
- **Official documentation:**
  - pytest: https://docs.pytest.org/en/stable/
  - Hypothesis: https://hypothesis.readthedocs.io/en/latest/
  - Python profilers (`cProfile`, `pstats`, `timeit`, `tracemalloc`): https://docs.python.org/3/library/profile.html & https://docs.python.org/3/library/tracemalloc.html
  - `pytest-benchmark`: https://pytest-benchmark.readthedocs.io/en/latest/
  - `py-spy`: https://github.com/benfred/py-spy
  - `line_profiler`: https://kernprof.readthedocs.io/en/latest/
  - `memray`: https://bloomberg.github.io/memray/
