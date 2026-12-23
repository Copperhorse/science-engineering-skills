# Worked Examples: Pandera, dbt Core 1.8+, and Lightweight SQL Gates

This file provides three complete, runnable validation patterns for an e-commerce `orders` dataset:
1. **Pandera (`0.20+` / `0.3x`)** `DataFrameModel` with lazy validation, referential integrity, cross-column invariants, quarantine routing, and `pytest` negative tests (plus Polars variant).
2. **dbt Core (`1.8+`)** `schema.yml` using `data_tests:` and a singular SQL test for composite uniqueness and cross-column math.
3. **Zero-dependency Python + SQLite/DuckDB** single-pass SQL validation gate for lightweight pipelines.

---

## Example 1: Pandera `DataFrameModel` with Quarantine Routing & Circuit Breaker

### Contract & Gate (`orders_gate.py`)

```python
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

ALLOWED_STATUSES = ["pending", "paid", "shipped", "cancelled"]


class OrdersSchema(pa.DataFrameModel):
    order_id: Series[int] = pa.Field(unique=True, ge=1, nullable=False)
    customer_id: Series[int] = pa.Field(ge=1, nullable=False)
    status: Series[str] = pa.Field(isin=ALLOWED_STATUSES, nullable=False)
    subtotal_cents: Series[int] = pa.Field(ge=0, nullable=False)
    tax_cents: Series[int] = pa.Field(ge=0, nullable=False)
    total_cents: Series[int] = pa.Field(ge=0, nullable=False)
    ordered_at_utc: Series[pd.DatetimeTZDtype] = pa.Field(
        dtype_kwargs={"unit": "ns", "tz": "UTC"}, nullable=False
    )
    shipped_at_utc: Series[pd.DatetimeTZDtype] = pa.Field(
        dtype_kwargs={"unit": "ns", "tz": "UTC"}, nullable=True
    )

    class Config:
        strict = True     # Reject unexpected extra columns
        coerce = False    # Never silently cast bad types

    @pa.dataframe_check(error="total_cents must equal subtotal_cents + tax_cents")
    def check_total_math(cls, df: pd.DataFrame) -> Series[bool]:
        return (df["subtotal_cents"] + df["tax_cents"]) == df["total_cents"]

    @pa.dataframe_check(error="shipped_at_utc must be >= ordered_at_utc when present")
    def check_ship_after_order(cls, df: pd.DataFrame) -> Series[bool]:
        return df["shipped_at_utc"].isna() | (df["shipped_at_utc"] >= df["ordered_at_utc"])

    @pa.dataframe_check(error="shipped orders must have a non-null shipped_at_utc")
    def check_shipped_has_timestamp(cls, df: pd.DataFrame) -> Series[bool]:
        return (df["status"] != "shipped") | df["shipped_at_utc"].notna()


@dataclass
class GateResult:
    status: str
    valid_df: pd.DataFrame
    quarantined_df: pd.DataFrame
    report: dict


def validate_orders_batch(
    df: pd.DataFrame,
    valid_customer_ids: set[int],
    batch_id: str,
    max_bad_ratio: float = 0.05,
    max_freshness_lag_minutes: float = 240.0,
) -> GateResult:
    now_utc = datetime.now(timezone.utc)
    if df.empty:
        raise ValueError(f"Batch {batch_id} is empty; failing fast.")

    # 1. Freshness & future-clock gate (structural / SLA level)
    max_event = df["ordered_at_utc"].max()
    lag_minutes = (now_utc - max_event.to_pydatetime()).total_seconds() / 60.0
    if lag_minutes > max_freshness_lag_minutes:
        raise ValueError(f"Freshness SLA breach: lag={lag_minutes:.1f}m > {max_freshness_lag_minutes}m")
    if lag_minutes < -5.0:
        raise ValueError(f"Future timestamp anomaly detected: max_event={max_event.isoformat()}")

    # 2. Schema + row invariants (lazy collection)
    bad_indices: set[int] = set()
    rule_counts: dict[str, int] = {}

    try:
        OrdersSchema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        fc = exc.failure_cases
        structural = fc[fc["index"].isna()]
        if not structural.empty:
            # Missing column, extra column, or wrong column dtype -> fail fast
            raise ValueError(f"Structural schema violation: {structural[['column', 'check']].to_dict('records')}") from exc
        bad_indices.update(fc["index"].astype(int).tolist())
        for check_name, grp in fc.groupby("check"):
            rule_counts[str(check_name)] = int(grp["index"].nunique())

    # 3. Referential integrity check against parent customer IDs
    orphan_mask = ~df["customer_id"].isin(valid_customer_ids)
    if orphan_mask.any():
        orphan_idx = df.index[orphan_mask].tolist()
        bad_indices.update(orphan_idx)
        rule_counts["fk_customer_id_exists"] = len(orphan_idx)

    bad_ratio = len(bad_indices) / len(df)
    if bad_ratio > max_bad_ratio:
        raise ValueError(
            f"Circuit breaker tripped: {len(bad_indices)}/{len(df)} rows ({bad_ratio:.2%}) failed > {max_bad_ratio:.2%}"
        )

    bad_list = sorted(bad_indices)
    quarantined = df.loc[bad_list].copy()
    if not quarantined.empty:
        quarantined["quarantine_batch_id"] = batch_id
        quarantined["quarantined_at_utc"] = now_utc.isoformat()
    valid = df.drop(index=bad_list).copy()

    status = "WARN" if bad_list else "PASS"
    report = {
        "batch_id": batch_id,
        "checked_at_utc": now_utc.isoformat(),
        "status": status,
        "row_count": len(df),
        "valid_count": len(valid),
        "quarantined_count": len(quarantined),
        "freshness_lag_minutes": round(lag_minutes, 2),
        "rule_failure_counts": rule_counts,
    }
    return GateResult(status=status, valid_df=valid, quarantined_df=quarantined, report=report)
```

### Polars Variant Note (Pandera `0.20+` / `0.3x`)

For large local Parquet files, validate in Polars without loading pandas objects:

```python
import polars as pl
import pandera.polars as pa

class OrdersPolarsSchema(pa.DataFrameModel):
    order_id: int = pa.Field(unique=True, ge=1, nullable=False)
    status: str = pa.Field(isin=["pending", "paid", "shipped", "cancelled"])
    subtotal_cents: int = pa.Field(ge=0)
    tax_cents: int = pa.Field(ge=0)
    total_cents: int = pa.Field(ge=0)

    class Config:
        strict = True
        coerce = False

# Works on pl.DataFrame (full data + schema validation) or pl.LazyFrame (schema validation lazily)
validated_df = OrdersPolarsSchema.validate(pl.read_parquet("orders.parquet"), lazy=True)
```

### Negative Tests (`test_orders_gate.py`)

```python
from datetime import datetime, timedelta, timezone
import pandas as pd
import pytest
from orders_gate import validate_orders_batch

def _sample_df() -> pd.DataFrame:
    now = datetime.now(timezone.utc) - timedelta(minutes=10)
    return pd.DataFrame({
        "order_id": [1, 2, 3],
        "customer_id": [101, 102, 103],
        "status": ["paid", "shipped", "pending"],
        "subtotal_cents": [1000, 2000, 500],
        "tax_cents": [80, 160, 40],
        "total_cents": [1080, 2160, 540],
        "ordered_at_utc": pd.to_datetime([now, now, now], utc=True),
        "shipped_at_utc": pd.to_datetime([pd.NaT, now + timedelta(minutes=5), pd.NaT], utc=True),
    })

def test_valid_batch_passes():
    res = validate_orders_batch(_sample_df(), {101, 102, 103}, batch_id="b1")
    assert res.status == "PASS"
    assert len(res.valid_df) == 3 and len(res.quarantined_df) == 0

def test_row_level_defect_quarantines_within_threshold():
    df = _sample_df()
    df.loc[0, "total_cents"] = 9999  # Violates subtotal + tax == total
    res = validate_orders_batch(df, {101, 102, 103}, batch_id="b2", max_bad_ratio=0.5)
    assert res.status == "WARN"
    assert len(res.valid_df) == 2 and len(res.quarantined_df) == 1
    assert res.report["rule_failure_counts"]["check_total_math"] == 1

def test_unexpected_extra_column_fails_fast():
    df = _sample_df()
    df["mystery_col"] = "unexpected"
    with pytest.raises(ValueError, match="Structural schema violation"):
        validate_orders_batch(df, {101, 102, 103}, batch_id="b3")
```

---

## Example 2: dbt Core 1.8+ Schema Tests & Singular SQL Invariants

### `models/marts/schema.yml`

```yaml
version: 2

models:
  - name: fct_orders
    description: "Validated customer orders fact table (grain: 1 row per order_id)."
    columns:
      - name: order_id
        data_tests:
          - not_null
          - unique
      - name: customer_id
        data_tests:
          - not_null
          - relationships:
              to: ref('dim_customers')
              field: customer_id
              config:
                severity: error
      - name: status
        data_tests:
          - not_null
          - accepted_values:
              values: ['pending', 'paid', 'shipped', 'cancelled']
      - name: total_cents
        data_tests:
          - not_null
```

### Singular SQL Test: `tests/assert_fct_orders_invariants.sql`

In dbt, a singular test **passes when it returns 0 rows**. Configure `store_failures: true` in `dbt_project.yml` or the test config block to materialize failing rows into an audit schema.

```sql
{{ config(severity='error', store_failures=true) }}

SELECT
    order_id,
    status,
    subtotal_cents,
    tax_cents,
    total_cents,
    ordered_at_utc,
    shipped_at_utc,
    CASE
        WHEN subtotal_cents < 0 OR tax_cents < 0 OR total_cents < 0 THEN 'negative_amount'
        WHEN subtotal_cents + tax_cents <> total_cents THEN 'total_mismatch'
        WHEN shipped_at_utc IS NOT NULL AND shipped_at_utc < ordered_at_utc THEN 'shipped_before_ordered'
        WHEN status = 'shipped' AND shipped_at_utc IS NULL THEN 'shipped_missing_timestamp'
    END AS violation_reason
FROM {{ ref('fct_orders') }}
WHERE subtotal_cents < 0
   OR tax_cents < 0
   OR total_cents < 0
   OR subtotal_cents + tax_cents <> total_cents
   OR (shipped_at_utc IS NOT NULL AND shipped_at_utc < ordered_at_utc)
   OR (status = 'shipped' AND shipped_at_utc IS NULL)
```

### Singular SQL Test for Composite Natural Key: `tests/assert_unique_order_lines.sql`

```sql
SELECT order_id, line_number, COUNT(*) AS row_count
FROM {{ ref('fct_order_lines') }}
GROUP BY order_id, line_number
HAVING COUNT(*) > 1
```

---

## Example 3: Lightweight Zero-Dependency SQLite Gate (Ponytail Minimalism)

When a small pipeline already uses SQLite (or DuckDB/Postgres), a 35-line stdlib script replaces heavy frameworks cleanly:

```python
import json
import sqlite3
import sys

GATE_SQL = """
SELECT
    COUNT(*) AS total_rows,
    SUM(CASE WHEN order_id IS NULL THEN 1 ELSE 0 END) AS null_order_id,
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_order_id,
    SUM(CASE WHEN status NOT IN ('pending', 'paid', 'shipped', 'cancelled') OR status IS NULL THEN 1 ELSE 0 END) AS bad_status,
    SUM(CASE WHEN subtotal_cents + tax_cents <> total_cents THEN 1 ELSE 0 END) AS bad_total_math,
    SUM(CASE WHEN shipped_at_utc IS NOT NULL AND shipped_at_utc < ordered_at_utc THEN 1 ELSE 0 END) AS inverted_dates
FROM staging_orders;
"""

def run_sqlite_gate(db_path: str) -> dict:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = dict(conn.execute(GATE_SQL).fetchone())
    failures = {k: v for k, v in row.items() if k != "total_rows" and (v or 0) > 0}
    status = "FAIL" if row["total_rows"] == 0 or failures else "PASS"
    return {"status": status, "metrics": row, "failures": failures}

if __name__ == "__main__":
    report = run_sqlite_gate(sys.argv[1])
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["status"] == "PASS" else 1)
```
