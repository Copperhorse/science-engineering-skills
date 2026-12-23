# Python Performance Profiling & Benchmarking Playbook

Never optimize Python data or ML code by intuition. Intuition routinely targets code responsible for <3% of runtime while missing I/O stalls, accidental $O(N^2)$ scans, per-row Python boxing, or hidden native memory copies.

---

## 1. Profiler & Benchmark Tool Selection Matrix

| Tool | Primary Question Answered | Scope / Granularity | Overhead | Sees C / NumPy / Arrow / Rust? | Platform / Install | When NOT to Use |
|---|---|---|---|---|---|---|
| `time.perf_counter()` + `time.process_time()` | How long does it take, and is it CPU-bound or I/O-bound? | Whole block / stage | ~0% | Yes (total wall & CPU) | Python stdlib | Finding which internal function is slow |
| `timeit` | Fast comparison of tiny pure expressions | Single expression / snippet | ~0% | Yes (total wall) | Python stdlib | End-to-end pipelines with state or I/O |
| `pytest-benchmark` | Repeatable micro/meso benchmark with stats & CI baseline diffs | Python callables inside `pytest` | Low | Yes (total wall) | `pip install pytest-benchmark` | Memory profiling or multi-minute ETL jobs |
| `cProfile` + `pstats` | Which Python functions dominate runtime and call counts? | Function-level deterministic tracing | 5–30% (higher on tiny loops) | Shows time spent *inside* C calls as single leaf, not C call stack | Python stdlib | Production services; very fine loops where call-hook overhead skews results |
| `py-spy` | Where is CPU time spent in live/long processes including native extensions? | Statistical sampling flamegraphs (`--native`) | <5% | **Yes** (`--native` unwinds C/C++/Rust/Cython) | `pip install py-spy` (Linux/macOS/Win) | Sub-10ms snippets where sample count is too low |
| `line_profiler` (`kernprof`) | Which specific lines inside a hot pure-Python function are slow? | Line-level inside `@profile` functions | High if broad | No (opaque time on C-calling line) | `pip install line-profiler` | Profiling whole applications before narrowing via `cProfile` |
| `tracemalloc` | Which Python lines allocate/retain Python heap objects? | Line/traceback diffs on `PyMem_*` | 20–100%+ | **No** (misses direct C `malloc`/`mmap` in NumPy/Arrow/PyTorch) | Python stdlib | Diagnosing native buffer spikes (NumPy/Polars/PyTorch RAM) |
| `memray` | What causes peak RSS or native + Python heap allocations? | Native & Python allocation flamegraphs | Low–moderate | **Yes** (tracks `malloc`, `mmap`, Python & native frames) | `pip install memray` (Linux/macOS) | Windows (unsupported); use `tracemalloc` + OS RSS |
| `resource.getrusage` | What was the process high-water mark RSS? | Process peak memory | ~0% | **Yes** (OS resident memory) | Unix stdlib (`resource`) | Pinpointing *which* line allocated the memory |

---

## 2. Step 1: Isolate I/O vs. Single-Core CPU vs. Multi-Threaded Native Code

Before attaching a profiler, measure both **wall time** (`time.perf_counter()`) and **process CPU time** (`time.process_time()`):

| Observed Ratio | Dominant Bottleneck | Next Diagnostic Tool |
|---|---|---|
| `wall >> cpu` (e.g., `wall=12.0s`, `cpu=0.4s`) | Disk I/O, network/DB latency, sleep, lock/GIL wait, or GPU sync | Stage timers around I/O, SQL `EXPLAIN ANALYZE`, `py-spy --idle` |
| `wall ≈ cpu` (ratio ~0.85–1.15) | Single-threaded Python bytecode or single-threaded C loop | `cProfile` + `pstats`, then `line_profiler` on top pure-Python function |
| `cpu > wall` (e.g., `cpu=18.0s`, `wall=3.0s`) | Multi-threaded native BLAS/OpenMP/Polars/PyTorch execution | `py-spy --native`, thread-count tuning (`OMP_NUM_THREADS`), hardware profiler |

---

## 3. Interpreting `cProfile` & `pstats` Correctly

`cProfile` records five key columns per function:

- **`ncalls`**: Total calls (shown as `total/primitive` when recursive).
- **`tottime`** *(self time)*: Time spent directly in this function **excluding** calls to sub-functions.
- **`percall` (1st)**: `tottime / ncalls`.
- **`cumtime`** *(cumulative time)*: Time spent in this function **including** all sub-functions it called.
- **`percall` (2nd)**: `cumtime / primitive_calls`.

### Diagnostic Patterns

| Pattern in `pstats` | Meaning | Action |
|---|---|---|
| High `cumtime`, near-zero `tottime` | Orchestrator/wrapper function delegating work | Call `stats.print_callees("func_name")` to find the slow child |
| High `tottime`, low `ncalls` | Heavy work inside one function (tight Python loop or single big C call like `sort`/`merge`) | If pure Python: inspect with `line_profiler` and vectorize. If C call: inspect algorithm/data size or `py-spy --native` |
| Huge `ncalls` (millions), tiny `percall`, high total `tottime` | Python per-row call overhead (`df.apply`, `iterrows`, repeated `pd.Timestamp`, dict construction) | Replace row-wise Python calls with vectorized NumPy/pandas/Polars array operations |
| Dominated by `<built-in method builtins.eval>` / `compile` / `re._compile` | Repeated parsing or compilation inside a loop | Hoist compilation outside the loop (`re.compile` once, parse once) |

**Useful `pstats` inspection snippet:**
```python
import cProfile, pstats

with cProfile.Profile() as pr:
    run_etl_step(batch)

stats = pstats.Stats(pr).strip_dirs()
print("=== Top 15 by Cumulative Time ===")
stats.sort_stats("cumtime").print_stats(15)
print("=== Top 15 by Self Time (tottime) ===")
stats.sort_stats("tottime").print_stats(15)
```

### Using `py-spy` & `line_profiler`
- **`py-spy` (sampling with native frames):**
  ```bash
  py-spy record --native -o profile.svg -- python run_pipeline.py
  py-spy top --pid <PID>
  ```
- **`line_profiler` (targeted pure-Python hotspot):**
  Add `@profile` to 1–2 functions identified by `cProfile`, then run:
  ```bash
  kernprof -l -v my_module.py
  ```
  Remove `@profile` decorators (or guard them) before committing production code.

---

## 4. Memory Profiling: Spikes vs. Leaks & Native Allocation Blind Spots

### Critical Caveat: `tracemalloc` vs. Native Memory (`memray` / RSS)

`tracemalloc` hooks Python's `PyMem_*` allocator. It accurately tracks Python dicts, lists, strings, tuples, and DataFrame object columns—**but it does NOT track direct OS allocations (`malloc`, `calloc`, `mmap`) performed inside C/C++/Rust extensions** (large NumPy `ndarray` buffers, PyArrow arrays, Polars chunks, DuckDB buffers, PyTorch CPU tensors).

Always report **both**:
1. **`tracemalloc` peak traced bytes & snapshot diffs** (for Python object overhead and leaks).
2. **Process peak RSS** via `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`:
   - **Linux:** `ru_maxrss` is in **kilobytes (KiB)** -> divide by `1024` for MiB.
   - **macOS:** `ru_maxrss` is in **bytes** -> divide by `1024 * 1024` for MiB.
3. **`memray`** when `peak_rss >> tracemalloc_peak` (proving a native C/C++/Rust allocation spike):
   ```bash
   memray run --native -o mem.bin python run_pipeline.py
   memray flamegraph --leaks mem.bin -o mem_flame.html
   memray stats mem.bin
   ```

### Diagnosing Transient Spikes vs. True Memory Leaks

| Symptom | Root Cause Examples | How to Verify | Fix Strategy |
|---|---|---|---|
| **Transient Spike** (RSS jumps 4–10x mid-step, then stabilizes) | Chained pandas copies (`df.assign(...).merge(...)`), converting Arrow/float arrays to Python `object`/`list`, exploding wide joins, loading entire Parquet dataset at once | Peak RSS spikes on single batch; repeating batch 5x does NOT grow RSS linearly | Stream/chunk batches, project only needed columns (`columns=[...]`), downcast float64->float32 where precision allows, use Polars lazy/Arrow buffers |
| **Memory Leak** (memory rises monotonically across iterations) | Unbounded `@lru_cache(maxsize=None)`, appending tensors/DataFrames to global lists, circular references with `__del__`, retaining PyTorch autograd graphs (`losses.append(loss)` instead of `loss.item()`) | Run 3 warmup iterations, then compare `tracemalloc` snapshot at iter 3 vs iter 13 (growth proportional to iterations) | Bound caches (`maxsize`), call `.item()`/`.detach()`, clear batch references, inspect `gc.get_referrers()` |

---

## 5. Microbenchmark Traps & Honest Reporting

Avoid these six common benchmarking errors:

1. **Cold-start distortion:** Always run 1–3 warmup iterations before timing (imports, NumPy/BLAS threadpool init, allocator pools, OS page cache).
2. **Reporting only `min` or `mean`:** Report **median and p95** (and `N` repeats). Means are skewed by GC pauses or OS interrupts; `min` hides tail latency spikes.
3. **Cache-resident toy inputs:** Benchmarking on 100 rows fits entirely in CPU L1 cache and hides memory-bandwidth and algorithmic scaling costs. Benchmark at realistic production slice sizes (e.g., `10k`, `100k`, `1M` rows).
4. **Ignoring garbage collection & intermediate allocation cost:** Run `gc.collect()` before each measured iteration for cleaner comparisons, and verify peak RSS alongside wall time (a 2x faster method that uses 8x RAM may OOM in production).
5. **Unequal comparison (apple-to-orange I/O or validation):** Ensure baseline and candidate perform identical input parsing, null handling, dtype conversions, and output materialization (e.g., don't compare a lazy Polars plan without `.collect()` against an eager pandas pipeline).
6. **Comparing unverified outputs:** Never celebrate a speedup before asserting `np.allclose` / `assert_frame_equal` against the baseline output.

---

## 6. Non-Flaky Performance Regression Gates in CI

Shared CI runners have noisy CPU neighbors; hardcoding `assert elapsed < 0.05` produces constant false positives. Use three resilient gating patterns instead:

1. **Algorithmic Scaling Gate (Hardware-Independent):**
   Measure wall time at size `N` and `4 * N` (after warmup). For an intended $O(N)$ pipeline, assert `t_4n / t_n < 6.5` (catching accidental $O(N^2)$ regressions where the ratio jumps to ~16x) even on slow CI CPUs.
2. **Peak Memory / Allocation Budget Gate:**
   `tracemalloc` peak bytes (and RSS delta on dedicated runners) are highly deterministic across machines for fixed input sizes. Gate against regressions such as `peak_py_mb < 1.3 * expected_mb`.
3. **`pytest-benchmark` Baseline Comparison (Dedicated Runner):**
   ```bash
   # Record baseline on main branch
   pytest tests/bench/ --benchmark-save=main_baseline
   # Compare PR against baseline with noise-aware tolerance
   pytest tests/bench/ --benchmark-compare=main_baseline --benchmark-compare-fail=median:25%
   ```
   Disable CPU frequency scaling noise where possible, pin `OMP_NUM_THREADS=1` for single-threaded benchmarks, and keep microbenchmarks in a separate CI job (`-m benchmark`) so unit test suites remain fast.
