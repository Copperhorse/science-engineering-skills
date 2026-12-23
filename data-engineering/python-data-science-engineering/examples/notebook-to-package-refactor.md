# Worked Example: Refactoring an Exploratory Notebook into a Production Package

This walkthrough refactors a typical exploratory Jupyter notebook—using `df.iterrows()`, global state, hardcoded paths, `print()`, and unsafe chained assignment—into a typed, vectorized, configurable `src/`-layout Python package with both **pandas 2.2+ (CoW)** and **Polars 1.x (lazy streaming)** implementations.

---

## 1. Before: Exploratory Notebook (`notebooks/churn_features_v3_final.ipynb`)

```python
# Cell 1 - globals, hardcoded paths, mixed secrets
import pandas as pd

API_KEY = "sk-live-hardcoded-example"  # Security bug: secret in notebook
df = pd.read_csv("/Users/alice/Downloads/orders_2025.csv")  # Hardcoded path, eager CSV load

# Cell 2 - chained assignment + slow row loop + print debugging
df_clean = df[df["status"] != "cancelled"]
df_clean["amount_usd"] = df_clean["amount"] * 1.0  # SettingWithCopy / CoW bug

tiers = []
net_vals = []
for idx, row in df_clean.iterrows():  # 100x-500x slower than vectorized code
    if row["is_refund"] == True:
        net = -row["amount_usd"]
        tier = "refund"
    elif row["amount_usd"] >= 500:
        net = row["amount_usd"]
        tier = "enterprise"
    else:
        net = row["amount_usd"]
        tier = "standard"
    net_vals.append(net)
    tiers.append(tier)
    if idx < 3:
        print("Processed customer:", row["customer_email"], net)  # PII leak + print()

df_clean["net_usd"] = net_vals
df_clean["tier"] = tiers
summary = df_clean.groupby(["customer_id", "tier"])["net_usd"].sum().reset_index()
summary.to_csv("/Users/alice/Downloads/summary.csv", index=False)
print("Done!", len(summary))
```

### Identified Defects
1. **Security & privacy:** Hardcoded `API_KEY` and `print()` emitting `customer_email` (PII).
2. **Reproducibility:** Hardcoded user home directory paths and unpinned environment.
3. **Correctness:** Chained assignment on a filtered slice (`df_clean["amount_usd"] = ...`) breaks under pandas CoW; no schema validation for required columns or NaNs.
4. **Performance & memory:** `df.iterrows()` runs a Python loop over every row; eager `read_csv` loads unused columns (including PII strings) into RAM.
5. **Testability:** Monolithic notebook cells cannot be imported or unit-tested.

---

## 2. After: Typed, Modular `src/`-Layout Package

### Directory Layout

```text
order-metrics/
├── pyproject.toml
├── src/order_metrics/
│   ├── __init__.py
│   ├── config.py
│   ├── transforms.py
│   └── cli.py
└── tests/
    └── test_transforms.py
```

### `src/order_metrics/config.py` (Boundary Validation with Pydantic v2 + Internal Frozen Dataclass)

```python
from dataclasses import dataclass
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class PipelineConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ORDER_METRICS_",
        extra="forbid",
        frozen=True,
    )

    input_path: Path
    output_path: Path
    enterprise_threshold: float = Field(default=500.0, gt=0.0)
    log_level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR)$")


@dataclass(frozen=True, slots=True)
class TierThresholds:
    enterprise_min_usd: float = 500.0
```

### `src/order_metrics/transforms.py` (Vectorized pandas 2.2+ and Polars 1.x Lazy)

```python
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

from order_metrics.config import TierThresholds

REQUIRED_COLUMNS: tuple[str, ...] = ("customer_id", "status", "amount", "is_refund")


def summarize_orders_pandas(
    df: pd.DataFrame,
    thresholds: TierThresholds,
) -> pd.DataFrame:
    """Vectorized pandas 2.2+ implementation with Copy-on-Write safety."""
    pd.options.mode.copy_on_write = True

    if missing := set(REQUIRED_COLUMNS) - set(df.columns):
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    active = df.loc[df["status"] != "cancelled", list(REQUIRED_COLUMNS)].copy()
    if active.empty:
        return pd.DataFrame(
            {
                "customer_id": pd.Series(dtype="int64"),
                "tier": pd.Series(dtype="category"),
                "net_usd": pd.Series(dtype="float64"),
                "order_count": pd.Series(dtype="int64"),
            }
        )

    amount = active["amount"].to_numpy(dtype=np.float64, copy=False)
    is_refund = active["is_refund"].fillna(False).to_numpy(dtype=bool, copy=False)

    active["net_usd"] = np.where(is_refund, -amount, amount)
    active["tier"] = pd.Categorical(
        np.select(
            condlist=[is_refund, amount >= thresholds.enterprise_min_usd],
            choicelist=["refund", "enterprise"],
            default="standard",
        ),
        categories=["refund", "standard", "enterprise"],
    )

    return (
        active.groupby(["customer_id", "tier"], observed=True, as_index=False)
        .agg(net_usd=("net_usd", "sum"), order_count=("amount", "size"))
        .sort_values(["customer_id", "tier"], kind="mergesort")
        .reset_index(drop=True)
    )


def summarize_orders_polars_lazy(
    input_parquet: Path,
    output_parquet: Path,
    thresholds: TierThresholds,
) -> None:
    """Memory-bounded Polars 1.x streaming implementation for multi-GB / >RAM Parquet files."""
    lf = (
        pl.scan_parquet(input_parquet)
        .select(list(REQUIRED_COLUMNS))  # Projection pushdown: never loads customer_email PII
        .filter(pl.col("status") != "cancelled")
        .with_columns(
            pl.col("is_refund").fill_null(False).alias("is_refund"),
            pl.col("amount").cast(pl.Float64),
        )
        .with_columns(
            pl.when(pl.col("is_refund"))
            .then(-pl.col("amount"))
            .otherwise(pl.col("amount"))
            .alias("net_usd"),
            pl.when(pl.col("is_refund"))
            .then(pl.lit("refund"))
            .when(pl.col("amount") >= thresholds.enterprise_min_usd)
            .then(pl.lit("enterprise"))
            .otherwise(pl.lit("standard"))
            .alias("tier"),
        )
        .group_by(["customer_id", "tier"])
        .agg(
            pl.col("net_usd").sum().alias("net_usd"),
            pl.len().alias("order_count"),
        )
    )

    tmp_path = output_parquet.with_suffix(".parquet.tmp")
    lf.sink_parquet(tmp_path)  # Stream directly to temp file, then atomically replace
    tmp_path.replace(output_parquet)
```

### `src/order_metrics/cli.py` (Entrypoint Wiring & Structured Logging)

```python
import logging
import sys
import time

from order_metrics.config import PipelineConfig, TierThresholds
from order_metrics.transforms import summarize_orders_polars_lazy

logger = logging.getLogger(__name__)


def main() -> int:
    cfg = PipelineConfig()
    logging.basicConfig(
        stream=sys.stderr,
        level=cfg.log_level,
        format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
    )

    t0 = time.perf_counter()
    thresholds = TierThresholds(enterprise_min_usd=cfg.enterprise_threshold)
    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    summarize_orders_polars_lazy(cfg.input_path, cfg.output_path, thresholds)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info("Finished order summary in %.2f ms", elapsed_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

---

## 3. Parity & Edge-Case Verification (`tests/test_transforms.py`)

```python
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
import pytest

from order_metrics.config import TierThresholds
from order_metrics.transforms import summarize_orders_pandas, summarize_orders_polars_lazy


def test_pandas_and_polars_parity(tmp_path: Path) -> None:
    raw = pd.DataFrame(
        {
            "customer_id": [1, 1, 2, 2, 3],
            "status": ["paid", "paid", "cancelled", "paid", "paid"],
            "amount": [600.0, 100.0, 999.0, 50.0, 250.0],
            "is_refund": [False, True, False, False, None],
            "customer_email": ["a@x.io", "a@x.io", "b@x.io", "b@x.io", "c@x.io"],
        }
    )
    thresholds = TierThresholds(enterprise_min_usd=500.0)

    pd_out = summarize_orders_pandas(raw, thresholds)

    src = tmp_path / "orders.parquet"
    dst = tmp_path / "summary.parquet"
    raw.to_parquet(src, index=False)
    summarize_orders_polars_lazy(src, dst, thresholds)

    pl_out = (
        pl.read_parquet(dst)
        .sort(["customer_id", "tier"])
        .to_pandas()
    )
    pd_cmp = pd_out.assign(tier=pd_out["tier"].astype(str)).sort_values(["customer_id", "tier"]).reset_index(drop=True)

    assert list(pd_cmp["customer_id"]) == list(pl_out["customer_id"])
    assert list(pd_cmp["tier"]) == list(pl_out["tier"])
    np.testing.assert_allclose(pd_cmp["net_usd"].to_numpy(), pl_out["net_usd"].to_numpy(), rtol=1e-9)
    assert list(pd_cmp["order_count"]) == list(pl_out["order_count"])


def test_empty_after_filtering_returns_typed_schema() -> None:
    raw = pd.DataFrame({"customer_id": [1], "status": ["cancelled"], "amount": [10.0], "is_refund": [False]})
    out = summarize_orders_pandas(raw, TierThresholds())
    assert out.empty
    assert list(out.columns) == ["customer_id", "tier", "net_usd", "order_count"]


def test_missing_columns_fail_fast() -> None:
    with pytest.raises(ValueError, match="Missing required columns"):
        summarize_orders_pandas(pd.DataFrame({"customer_id": [1]}), TierThresholds())
```

### Verification Commands

```bash
uv run ruff check src tests
uv run mypy src
uv run pytest -v
```
