# Vectorization, Memory Budgets & Concurrency Guide

Use this reference when selecting a tabular/numeric engine, estimating RAM footprints, eliminating row loops, debugging pandas Copy-on-Write (CoW), or deciding between `asyncio`, `ThreadPoolExecutor`, and `ProcessPoolExecutor`.

---

## 1. NumPy vs. pandas 2.2+ vs. Polars 1.x Selection Matrix

| Dimension | NumPy (`2.x` / `1.26+`) | pandas (`2.2+` / `2.3+`) | Polars (`1.x` Lazy & Streaming) |
|---|---|---|---|
| **Data model** | Homogeneous N-D dense arrays | Heterogeneous 2-D tables with explicit `Index` | Arrow-backed columnar tables, index-free |
| **Execution model** | Eager C/SIMD ufuncs | Eager (mostly single-threaded) | Lazy query plan with optimizer + multi-threaded Rust |
| **Safe dataset size (in-memory)** | Up to ~50% of RAM (watch temporary arrays) | Up to ~20–30% of RAM (3–5x inflation during joins/groupby) | Up to ~40–50% eager; **>RAM via streaming (`sink_parquet` / `engine="streaming"`)** |
| **Missing values** | `np.nan` (floats only); masked arrays | `NaN` (NumPy backend) or `pd.NA` (nullable/Arrow backend) | Native Arrow validity bitmaps for all types (`null` distinct from float `NaN`) |
| **String memory** | Fixed-width Unicode/bytes or Python objects | Object dtype = high overhead; use `dtype_backend="pyarrow"` or `string[pyarrow]` | Compact Arrow string views (`pl.String`) |
| **Query optimizations** | Manual | Manual (`usecols`, `filters` at read time) | Automatic predicate pushdown, projection pushdown, common subplan elimination |
| **When NOT to use** | Complex relational joins, mixed schemas | >2–4 GB raw files on 8–16 GB RAM machines, multi-core ETL | Code tightly coupled to `MultiIndex`, rolling custom pandas-only extensions |

### Practical Rule of Thumb
1. **Pure dense numeric math (matrix ops, custom losses, simulations):** NumPy.
2. **Tabular ETL, >500 MB files, Parquet pipelines, or >RAM transforms:** Polars Lazy (`scan_parquet` / `scan_csv`).
3. **Interactive analysis <500 MB or direct handoff to `statsmodels`/`scikit-learn` with named indices:** pandas 2.2+ with CoW enabled and Parquet I/O (or Polars for heavy ETL followed by `.to_pandas()` on the final small feature table).

---

## 2. Eliminating Anti-Patterns: Row Loops to Vectorized Expressions

### Common Bottlenecks and Direct Replacements

| Anti-Pattern | Why It Is Slow | Vectorized Replacement |
|---|---|---|
| `for _, row in df.iterrows():` | Boxes every row into a new `pd.Series` (100x–1,000x slower) | NumPy ufuncs, `np.where`, `np.select`, Polars `pl.when().then().otherwise()` |
| `df.apply(fn, axis=1)` | Python loop over rows disguised as a method call | Column-wise arithmetic, boolean masks, `.str`/`.dt` accessors, `pl.Expr` |
| `df.loc[i] = ...` inside a loop | Reallocates and copies the entire DataFrame on every iteration ($O(N^2)$) | Build Python lists/dicts or NumPy arrays first, construct DataFrame once |
| String `if/elif` in `.apply()` | Per-row Python interpreter dispatch | `Series.map(mapping_dict)` (pandas), `pl.col().replace_strict(mapping)` (Polars), or `np.select` |
| Rolling/group Python UDFs | Breaks C/Rust fast paths | Built-in `.groupby().transform()`, `rolling()`, `pl.Expr.over("group")` window expressions |

### NumPy Views, Copies & Contiguous Memory

```python
import numpy as np

rng = np.random.default_rng(42)
matrix = rng.standard_normal((10_000, 128))  # C-contiguous float64 (~10.2 MB)

# Basic slicing returns a VIEW (O(1) memory, shares parent buffer):
view = matrix[:100, :]
assert np.shares_memory(matrix, view)

# Fancy/boolean indexing returns a COPY (allocates new memory):
copy_arr = matrix[matrix[:, 0] > 0]
assert not np.shares_memory(matrix, copy_arr)

# Memory retention trap: a tiny view keeps a huge parent alive in RAM!
small_detached = matrix[:10, :4].copy()  # Break reference so `matrix` can be GC'd
del matrix

# Memory layout check before tight row-wise C/SIMD reductions:
col_slice = small_detached[:, ::2]  # Strided, non-contiguous
if not col_slice.flags["C_CONTIGUOUS"]:
    col_slice = np.ascontiguousarray(col_slice)
```

---

## 3. pandas 2.2+ Copy-on-Write (CoW) & Pitfalls

Starting in pandas 2.0+ (default in 3.0), Copy-on-Write ensures every indexing operation behaves as if it returns a copy while deferring the physical memory copy until mutation.

Enable it explicitly in pandas 2.2+ codebases so bugs surface immediately rather than on upgrade:

```python
import pandas as pd

pd.options.mode.copy_on_write = True
```

### Pitfalls Under CoW

1. **Chained assignment silently fails or raises `ChainedAssignmentError`:**
   - **Bad:** `df[df["status"] == "open"]["priority"] = 1`
   - **Good:** `df.loc[df["status"] == "open", "priority"] = 1`
2. **Mutating a NumPy array obtained via `.to_numpy()`:**
   - Under CoW, `df["x"].to_numpy()` returns a **read-only** view when possible. Trying to mutate it in place raises `ValueError: assignment destination is read-only`.
   - Pass `copy=True` when you intentionally want a writable scratch buffer.
3. **Hidden `object` dtype blowup:**
   - Each Python string in an `object` column stores an 8-byte pointer plus a ~50–80 byte `PyObject` header.
   - Prefer `pd.read_parquet(..., dtype_backend="pyarrow")` or convert low-cardinality string columns (`nunique / len < 0.5`) to `"category"`.

---

## 4. Memory Footprint Calculation & Safe Downcasting

### Estimating DataFrame RAM Before Loading

$$\text{RAM}_{\text{columns}} \approx N_{\text{rows}} \times \sum_{j} \text{bytes}(\text{dtype}_j)$$

- **CSV inflation:** An uncompressed numeric CSV is typically ~1x–2x its disk size in RAM, whereas a Parquet file (zstd/snappy compressed) often expands **3x–8x** when decompressed into pandas, and **1.5x–3x** in Arrow/Polars.
- **Working headroom:** Eager joins, sorts, and `groupby` operations require **2x–4x** the in-memory table size for hash tables and intermediate buffers.
- **Rule:** If `parquet_size_bytes * 6 > available_ram_bytes`, do **not** eagerly load into pandas. Use Polars lazy streaming (`scan_parquet` -> `sink_parquet`) or chunked Arrow/Parquet batch iteration (`pyarrow.parquet.ParquetFile.iter_batches`).

### Safe Downcasting Checklist

Never blindly cast all floats to `float32` or ints to `int16`:

| Column Kind | Safe Dtype | Risk if Over-Downcast |
|---|---|---|
| Primary keys, user/order IDs | `int64` / `uint64` | Silent overflow or wraparound past $2.14 \times 10^9$ (`int32`) |
| Monetary / accounting amounts | `int64` (minor units/cents) or `Decimal` / `float64` | `float32` loses 1-cent precision above ~$167,772 |
| Timestamps | `datetime64[us, UTC]` or `int64` epoch | Precision truncation or year-2038 overflow in 32-bit |
| Counts, ages, flags | Smallest signed/unsigned int verified against `[min, max]` | Overflow if future data exceeds observed sample max |
| Continuous ML features (already normalized) | `float32` (after checking `rtol` impact) | Catastrophic cancellation in sums/variances on large unscaled numbers |
| Repeated text categories | `category` (pandas) / `pl.Enum` or `pl.Categorical` (Polars) | Wastes memory if cardinality approaches row count (>50% unique) |

```python
import numpy as np
import pandas as pd


def safe_downcast_int(series: pd.Series, headroom_factor: float = 2.0) -> pd.Series:
    """Downcast non-null integer Series with safety margin for future growth."""
    if series.isna().any() or not pd.api.types.is_integer_dtype(series.dtype):
        return series
    lo, hi = int(series.min()), int(series.max())
    lo_pad, hi_pad = int(lo * headroom_factor), int(hi * headroom_factor)
    for dtype in (np.int8, np.int16, np.int32, np.int64):
        info = np.iinfo(dtype)
        if info.min <= lo_pad and hi_pad <= info.max:
            return series.astype(dtype)
    return series
```

---

## 5. Processing Larger-than-RAM Data

### Strategy A: Polars Lazy Streaming (Preferred for Parquet / NDJSON / CSV)

1. Use `pl.scan_parquet(...)` or `pl.scan_csv(...)` (never `read_*`).
2. Apply `.filter(...)` and `.select(...)` as early as possible; inspect `.explain()` to confirm `SELECTION` and `PROJECT` pushdown into the scan node.
3. For outputs that are also large, stream directly to disk with `.sink_parquet(dst)` (never `.collect()` into memory first).
4. For small aggregated results from huge inputs, use `.collect(engine="streaming")` (Polars >= 1.25; on earlier Polars 1.x versions check `pl.__version__` and use `.collect(streaming=True)`).
5. Watch out for non-streamable operations (e.g., complex Python UDFs via `map_elements`, certain global sorts without streaming support); verify with `lf.explain(engine="streaming")` where supported.

### Strategy B: PyArrow Batch Streaming (Zero-Dependency-Bloat Fallback When PyArrow Is Already Installed)

```python
from pathlib import Path
import pyarrow.parquet as pq


def sum_column_in_batches(parquet_path: Path, col: str, batch_size: int = 100_000) -> float:
    pf = pq.ParquetFile(parquet_path)
    total = 0.0
    for batch in pf.iter_batches(batch_size=batch_size, columns=[col]):
        total += float(batch.column(0).to_numpy(zero_copy_only=False).sum())
    return total
```

### Strategy C: Generator-Based Chunked CSV Ingestion

```python
from collections.abc import Iterator
from pathlib import Path
import pandas as pd


def iter_clean_chunks(csv_path: Path, chunksize: int = 100_000) -> Iterator[pd.DataFrame]:
    reader = pd.read_csv(
        csv_path,
        usecols=["event_id", "amount", "country"],
        dtype={"event_id": "int64", "amount": "float64", "country": "category"},
        chunksize=chunksize,
    )
    for chunk in reader:
        yield chunk.loc[chunk["amount"].notna()]
```

---

## 6. Concurrency Decision Guide: GIL, `asyncio`, Threads & Processes

In standard CPython, the Global Interpreter Lock (GIL) allows only one thread to execute Python bytecode at a time. (Even with experimental free-threaded Python 3.13t builds, verify `sys._is_gil_enabled()` before assuming GIL-free threads.)

| Workload Type | Recommended Primitive | Why | Common Pitfall |
|---|---|---|---|
| **Vectorizable array/table math** | NumPy / Polars / PyArrow (single call) | Executes in C/Rust/SIMD; Polars auto-parallelizes across cores | Wrapping Polars in `ProcessPoolExecutor` causes thread oversubscription |
| **Many concurrent HTTP/DB/file I/O calls** | `asyncio` + `httpx.AsyncClient` / `aiofiles` + `asyncio.Semaphore` | Thousands of concurrent sockets on 1 thread with tiny RAM overhead | Unbounded `asyncio.gather()` triggers rate limits, FD exhaustion, or OOM |
| **Blocking sync I/O SDK (no async client)** | `ThreadPoolExecutor(max_workers=...)` | GIL is released while waiting on OS sockets/disk | Setting `max_workers` too high exhausts DB connections |
| **Unvectorizable CPU-bound Python** (regex parsing, custom solvers, pure-Python transforms) | `ProcessPoolExecutor(max_workers=os.cpu_count())` | Separate Python interpreters bypass the GIL | Large objects pickled per task cause IPC overhead > compute savings |

### Avoiding Thread Oversubscription

When running `ProcessPoolExecutor` alongside BLAS/NumPy/Polars, each worker process can spawn `N_cores` internal threads ($N^2$ thrashing). Pin thread environment variables before launching worker pools:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 python -m my_pkg.cli
```

### Safe Bounded Async Pattern (Python 3.11+ `TaskGroup`)

```python
import asyncio
import httpx


async def fetch_bounded(urls: list[str], concurrency: int = 10) -> list[bytes]:
    sem = asyncio.Semaphore(concurrency)
    results: list[bytes | None] = [None] * len(urls)

    async with httpx.AsyncClient(timeout=httpx.Timeout(15.0)) as client:
        async def _worker(idx: int, url: str) -> None:
            async with sem:
                resp = await client.get(url)
                resp.raise_for_status()
                results[idx] = resp.content

        async with asyncio.TaskGroup() as tg:
            for idx, url in enumerate(urls):
                tg.create_task(_worker(idx, url))

    return [r for r in results if r is not None]
```
