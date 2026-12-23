---
name: python-data-science-engineering
description: Engineer maintainable, vectorized, memory-safe, and production-ready Python code for data science and data engineering. Activate when refactoring exploratory Jupyter notebooks or ad-hoc scripts into typed src-layout packages with pyproject.toml, choosing between NumPy, pandas 2.2+, and Polars 1.x, eliminating df.iterrows()/.apply(axis=1) bottlenecks, processing larger-than-RAM Parquet/CSV files via lazy streaming or chunking, modeling runtime configs with dataclasses or Pydantic v2, selecting asyncio vs ProcessPoolExecutor around the GIL, or setting up structured logging and reproducible environments (uv/venv). Do not use for deep pytest/profiling design (hand off to python-testing-and-performance-profiling), warehouse SQL tuning (sql-engineering-and-query-optimization), or HTTP API/Docker serving (model-serving-and-monitoring).
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-engineering
---

# Python Data Science Engineering

## Purpose & Scope

Transform exploratory analytical code into modular, typed, vectorized, and resource-aware Python packages following Ponytail minimalism (smallest complete solution without cutting corners on validation, reproducibility, or safety).

- **In scope:** Modern packaging (`pyproject.toml`, `src/` layout), Python 3.11+ static typing (`Protocol`, `TypedDict`, generics), `dataclasses` vs. Pydantic v2 config/boundary models, `uv`/`venv` dependency hygiene, NumPy/pandas 2.2+/Polars 1.x vectorization and memory management, lazy streaming for >RAM datasets, `asyncio` vs. `ProcessPoolExecutor` concurrency, and structured `logging`.
- **Handoffs to adjacent skills:**
  - Deep test suites, property-based testing, `cProfile`, and `tracemalloc` -> `python-testing-and-performance-profiling`
  - Schema contracts and data expectations (Pandera, Great Expectations) -> `data-quality-and-validation`
  - Idempotent ingestion, CDC, partitioning, and backfills -> `data-pipeline-engineering`
  - Database query plans and warehouse pushdown -> `sql-engineering-and-query-optimization`
  - `Pipeline`/`ColumnTransformer` modeling -> `scikit-learn-model-development`
  - FastAPI serving, Dockerization, and drift monitoring -> `model-serving-and-monitoring`

## When to Activate

- Refactoring a Jupyter notebook or monolithic script into an importable, testable Python package.
- Eliminating slow `df.iterrows()`, `.apply(axis=1)`, or nested Python loops over tabular/numeric arrays.
- Choosing between NumPy, pandas 2.2+ (Copy-on-Write), and Polars 1.x (lazy/streaming) for a workload.
- Transforming datasets approaching or exceeding available RAM without out-of-memory (OOM) crashes.
- Designing typed configurations, immutable runtime settings, or external boundary validators.
- Parallelizing I/O-bound API/file fetches (`asyncio`) vs. CPU-bound compute (`ProcessPoolExecutor`).
- Replacing ad-hoc `print()` debugging, global state, and hardcoded paths/secrets with structured logging and environment-driven config.

## Prerequisites & Initial Inspection

Before choosing libraries or writing code, inspect the runtime environment, hardware limits, and existing project structure:

```bash
python --version
python -c "import os, platform; print(platform.platform(), 'CPUs:', os.cpu_count())"
free -h 2>/dev/null || vm_stat
df -h .
python -c "
for pkg in ('numpy', 'pandas', 'polars', 'pyarrow', 'pydantic', 'pydantic_settings', 'httpx'):
    try:
        m = __import__(pkg)
        print(f'{pkg}: {getattr(m, \"__version__\", \"installed\")}')
    except ImportError:
        print(f'{pkg}: NOT installed')
"
```

Inspect `pyproject.toml`, lockfiles (`uv.lock`, `requirements*.txt`), existing `src/` modules, and input file sizes/schemas (`ls -lh` or Parquet metadata) before adding any new dependency.

## Decision-Making Framework

### 1. Tabular & Numeric Engine Selection

| Criterion | NumPy (`2.x` / `1.26+`) | pandas (`2.2+`) | Polars (`1.x` Lazy) |
|---|---|---|---|
| **Best fit** | Dense homogeneous arrays, linear algebra, vectorized math | Medium tables (<20–30% RAM), scikit-learn/statsmodels interop, rich time-series indexing | Large tables (GBs or >RAM), multi-core ETL, columnar Parquet pipelines |
| **Memory multiplier** | ~1–2x array size (views avoid copies) | ~3–5x raw file size (eager execution) | ~1–2x; streaming (`sink_parquet`) runs in bounded RAM |
| **Unsuitable when** | Heterogeneous schemas, grouped string joins | Data >30% of RAM, heavy multi-core transforms | Downstream API strictly requires pandas Index/MultiIndex without `.to_pandas()` |
| **Key trade-off** | Minimal overhead; no schema/join semantics | Broadest ecosystem; single-threaded, high RAM | Fastest & memory-safe via query optimizer; stricter typing, expression DSL |

### 2. Data Containers & Validation

- **`@dataclass(frozen=True, slots=True)`**: Use for trusted internal DTOs, algorithm parameters, and hot-path objects. Zero external dependencies, minimal memory, fast instantiation.
- **Pydantic v2 (`BaseModel` / `BaseSettings`)**: Use at untrusted boundaries (CLI/JSON/YAML/API payloads, environment configuration via `pydantic-settings`). Avoid Pydantic inside tight per-row loops; validate at batch or boundary level instead.

### 3. Concurrency Model (Respecting the GIL)

- **Vectorize first** (NumPy/Polars/Arrow release the GIL in C/Rust) before adding any concurrency.
- **`asyncio` (`httpx.AsyncClient` / `aiofiles` + `asyncio.Semaphore`)**: Use ONLY for high-concurrency network/disk I/O. Never use `asyncio` to speed up CPU-bound Python or NumPy loops—blocking the event loop degrades throughput.
- **`concurrent.futures.ProcessPoolExecutor`**: Use for CPU-bound Python work that cannot be vectorized (e.g., per-document parsing, independent simulations). Account for process spawn overhead and IPC serialization cost.
- **`ThreadPoolExecutor`**: Use only for blocking sync I/O libraries or C-extension calls known to release the GIL.

For detailed sizing formulas, CoW pitfalls, and full concurrency matrices, read [references/vectorization-and-memory-guide.md](references/vectorization-and-memory-guide.md).

## Step-by-Step Workflow

1. **Audit & scope:** Capture hardware limits, installed library versions, input sizes, and existing modules. Apply the Ponytail Decision Ladder—reuse stdlib/existing packages before adding dependencies.
2. **Isolate contracts:** Define typed config (`BaseSettings` or frozen `dataclass`), input/output schemas, and clear module boundaries (`io.py`, `transforms.py`, `config.py`, `cli.py`).
3. **Establish a deterministic baseline:** Keep exploratory notebooks in `notebooks/` read-only; extract pure, side-effect-free transformation functions into `src/<pkg>/` with explicit inputs and outputs.
4. **Vectorize & optimize memory:** Replace row loops (`iterrows`, `.apply(axis=1)`) with NumPy/pandas/Polars expressions. Push down column projections and row filters to Parquet reads. Use lazy streaming when data approaches or exceeds RAM.
5. **Wire observability & error handling:** Configure structured `logging` in the entry point (never `logging.basicConfig()` or `print()` inside library modules). Fail fast with actionable exceptions on schema or config violations.
6. **Verify parity & static hygiene:** Run `mypy`/`pyright`, `ruff`, and numerical/schema parity checks against baseline outputs, then hand off comprehensive test/profiling expansion to `python-testing-and-performance-profiling`.

## Technical Implementation

### Typed Configuration & Package Boundary (Pydantic v2 + Dataclasses)

Use `BaseSettings` at the entrypoint boundary and frozen `dataclass` objects for pure internal parameters. See [references/packaging-and-config-patterns.md](references/packaging-and-config-patterns.md) for the full `pyproject.toml`, `src/` layout, and JSON logger setup.

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PipelineSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", env_file=".env", extra="forbid", frozen=True)

    input_path: Path
    output_path: Path
    api_token: SecretStr | None = None
    min_amount: float = Field(default=0.0, ge=0.0)

    @field_validator("input_path")
    @classmethod
    def must_exist(cls, value: Path) -> Path:
        if not value.exists():
            raise ValueError(f"Input path does not exist: {value}")
        return value


@dataclass(frozen=True, slots=True)
class WindowSpec:
    lookback_days: int
    clip_upper: float


class TabularSink(Protocol):
    def write(self, path: Path) -> None: ...
```

### Vectorization: NumPy & pandas 2.2+ Copy-on-Write

```python
import numpy as np
import pandas as pd

pd.options.mode.copy_on_write = True  # Enforces pandas 3.0 semantics; prevents silent chained writes


def score_transactions_pandas(df: pd.DataFrame, high_value: float) -> pd.DataFrame:
    required = {"amount", "country", "is_refund"}
    if missing := required - set(df.columns):
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    amount = out["amount"].to_numpy(dtype=np.float64, copy=False)
    is_refund = out["is_refund"].to_numpy(dtype=bool, copy=False)

    out["net_amount"] = np.where(is_refund, -amount, amount)
    out["tier"] = np.select(
        condlist=[is_refund, amount >= high_value, amount > 0],
        choicelist=["refund", "high", "standard"],
        default="zero_or_invalid",
    )
    out["tier"] = out["tier"].astype("category")
    return out
```

### Larger-than-RAM Processing with Polars 1.x Lazy Streaming

```python
from pathlib import Path
import polars as pl


def aggregate_large_parquet(src: Path, dst: Path, min_amount: float) -> None:
    """Stream-filter and aggregate a >RAM Parquet dataset directly to disk."""
    lf = (
        pl.scan_parquet(src)
        .filter(pl.col("amount") >= min_amount)
        .select(["account_id", "event_date", "amount", "is_refund"])
        .with_columns(
            pl.when(pl.col("is_refund"))
            .then(-pl.col("amount"))
            .otherwise(pl.col("amount"))
            .alias("net_amount")
        )
        .group_by(["account_id", "event_date"])
        .agg(
            pl.col("net_amount").sum().alias("daily_net"),
            pl.len().alias("tx_count"),
        )
    )
    # Inspect lf.explain() before running to verify predicate/projection pushdown.
    lf.sink_parquet(dst)  # Streams to disk; for in-memory results use .collect(engine="streaming") (Polars >=1.25)
```

### Bounded Async I/O vs. CPU-Bound Multiprocessing

```python
import asyncio
from concurrent.futures import ProcessPoolExecutor
import httpx


async def fetch_all(urls: list[str], max_concurrency: int = 16) -> list[dict[str, object]]:
    sem = asyncio.Semaphore(max_concurrency)
    limits = httpx.Limits(max_connections=max_concurrency, max_keepalive_connections=max_concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0), limits=limits) as client:
        async def _get(url: str) -> dict[str, object]:
            async with sem:
                resp = await client.get(url)
                resp.raise_for_status()
                return resp.json()

        return await asyncio.gather(*(_get(u) for u in urls))


def run_cpu_batches(items: list[bytes], worker_fn, max_workers: int | None = None) -> list[float]:
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(worker_fn, items, chunksize=max(1, len(items) // 32)))
```

For a full end-to-end refactor showing before/after notebook code, CLI wiring, and tests, read [examples/notebook-to-package-refactor.md](examples/notebook-to-package-refactor.md).

## Validation & Quality Assurance

Run static checks, schema checks, and parity verification before declaring a refactor complete:

```bash
ruff check src tests
mypy src
python -c "import polars as pl; print(pl.scan_parquet('data.parquet').explain())"  # Verify pushdown
```

- **Numerical parity:** Compare refactored vectorized output against the original baseline using `np.testing.assert_allclose(..., rtol=1e-6, atol=1e-8)` and exact schema/dtype assertions.
- **Boundary & empty-input tests:** Verify behavior on 0-row DataFrames, all-null columns, NaN/Inf values, and missing columns.
- **No silent precision loss:** Before downcasting `int64 -> int32` or `float64 -> float32`, assert min/max bounds and acceptable rounding tolerance.

## Failure Modes & Troubleshooting

| Failure Mode | Root Cause | Remediation |
|---|---|---|
| `ChainedAssignmentError` / silent no-op write | Chained indexing `df[df.a > 0]["b"] = 1` under pandas CoW | Use single-step `df.loc[df["a"] > 0, "b"] = 1` or vectorized `np.where` |
| OOM killed (exit 137) on multi-GB CSV/Parquet | Eager `pd.read_csv()` / `pl.read_parquet()` multiplying RAM 3–5x | Switch to `pl.scan_parquet()` + `sink_parquet()`, or `pd.read_csv(chunksize=...)` with explicit `usecols`/`dtype` |
| `asyncio` pipeline is slower than sync | CPU-bound NumPy/parsing work blocking the single event loop | Vectorize first; offload remaining CPU work via `ProcessPoolExecutor` (or `asyncio.to_thread` only for GIL-releasing C code) |
| Silent integer wraparound or NaN drift | Blind downcasting (`astype(np.int16)` / `float32`) on IDs or currency | Keep IDs/timestamps in `int64`, currency in `Decimal`/integer cents/`float64`, validate bounds before downcasting |
| Pydantic `AttributeError` / deprecation crash | Mixing Pydantic v1 (`@validator`, `.dict()`, `class Config`) with v2 | Migrate to `@field_validator`, `model_dump()`, `model_validate()`, and `ConfigDict` |
| `ProcessPoolExecutor` hangs or re-runs script | Missing `if __name__ == "__main__":` guard under `spawn` | Always wrap process pool entrypoints in `if __name__ == "__main__":` and pass picklable top-level functions |

## Performance & Resource Optimization

- **Projection & predicate pushdown:** Always specify `columns=[...]` and `filters=[...]` in `pd.read_parquet`, or chain `.filter()`/`.select()` immediately after `pl.scan_parquet()`.
- **Storage format:** Convert repeatedly read CSV/JSON to Parquet (`zstd` compression) once; columnar reads cut I/O 5–20x.
- **Memory layout:** Check `arr.flags["C_CONTIGUOUS"]` before tight C/NumPy reductions; avoid unnecessary `.copy()` by inspecting views (`np.shares_memory`), while copying slices explicitly when breaking retention of a huge parent buffer.
- **Low-cardinality strings:** Convert repeated strings (<50% unique) to `category` (pandas) or `pl.Categorical` / `pl.Enum` (Polars) to cut string RAM by 5–10x.
- **Bounded concurrency:** Always cap async fan-out with `asyncio.Semaphore` and chunk multiprocessing work (`chunksize`) to amortize IPC overhead.

## Security, Privacy & Responsible Engineering

- **Never log secrets or PII:** Mask tokens with `pydantic.SecretStr`; log row counts, latency, and schema summaries—never raw emails, SSNs, auth headers, or customer payloads.
- **No hardcoded paths or credentials:** Load secrets and paths strictly via environment variables (`pydantic-settings`) or injected CLI arguments; never commit `.env` files.
- **Avoid untrusted `pickle`:** Use Parquet, Arrow IPC, JSON, or `safetensors` for data exchange; `pickle.load` executes arbitrary code.
- **Supply-chain hygiene:** Pin exact versions in lockfiles (`uv.lock` or `pip-compile` with hashes) and keep runtime dependencies minimal.

## Output Expectations

Every engineering deliverable should include:
1. **Verified environment & resource rationale:** Python/library versions and why the chosen engine/concurrency model fits RAM and CPU limits.
2. **Modular, typed code:** Clean `src/` package layout, `pyproject.toml`, typed interfaces, zero `print()` statements in libraries, zero hardcoded secrets/paths.
3. **Verification evidence:** Exact static-check, query-plan, and parity test commands executed with observed outputs, plus any unverified assumptions explicitly flagged.

## References

### Bundled Reference Files
- **[references/vectorization-and-memory-guide.md](references/vectorization-and-memory-guide.md)** — Open when choosing between NumPy/pandas/Polars, calculating DataFrame memory budgets, debugging Copy-on-Write or view-vs-copy issues, downcasting safely, or sizing `asyncio` vs. `ProcessPoolExecutor`.
- **[references/packaging-and-config-patterns.md](references/packaging-and-config-patterns.md)** — Open when scaffolding a new `src/` package, writing `pyproject.toml`, setting up `uv`/`venv` lockfiles, deciding `dataclass` vs. Pydantic v2, or configuring structured JSON logging.
- **[examples/notebook-to-package-refactor.md](examples/notebook-to-package-refactor.md)** — Open for a complete before/after walkthrough refactoring a slow `iterrows()` Jupyter notebook into a typed, vectorized, configurable Python package with Polars and pandas implementations.

### Official Documentation
- Python 3 Documentation (`typing`, `dataclasses`, `asyncio`, `logging`): https://docs.python.org/3/
- NumPy User Guide & Vectorization: https://numpy.org/doc/stable/
- pandas Copy-on-Write & IO Guide: https://pandas.pydata.org/docs/
- Polars User Guide (Lazy API & Streaming): https://docs.pola.rs/
- Pydantic v2 & `pydantic-settings`: https://docs.pydantic.dev/latest/
- Python Packaging User Guide (`pyproject.toml`, `src` layout): https://packaging.python.org/
- `uv` Package & Project Manager: https://docs.astral.sh/uv/
