# Validation Frameworks Comparison, Failure Routing & Data Contracts

Use this reference when choosing a validation framework, configuring quarantine vs. fail-fast policies, or drafting a producer-consumer data contract with schema evolution rules.

---

## 1. Framework Decision Matrix

Apply **Ponytail Minimalism**: move right across the table only when simpler layers cannot satisfy the operational requirement.

| Dimension | Zero-Dep SQL / DB Constraints | Pandera (`0.20+` / `0.3x`) | dbt Core (`1.8+` `data_tests`) | Great Expectations Core (`1.0+`) |
|---|---|---|---|---|
| **Primary Engine** | Postgres, DuckDB, SQLite, Snowflake, BigQuery | Python (`pandas`, `polars`, PySpark, Dask, Modin) | SQL data warehouses & lakehouses | Multi-engine (pandas, Spark, SQLAlchemy) |
| **Setup Overhead** | Near zero (1 SQL query / DDL) | Low (1 Python class, `pip install pandera`) | Medium (requires dbt project) | High (context, stores, suites, validation defs) |
| **Row-Level Quarantine** | Native (`INSERT INTO quarantine ... WHERE NOT (...)`) | Native (`lazy=True` -> `SchemaErrors.failure_cases` index split) | Supported via `store_failures: true` or quarantine models | Supported via `unexpected_index_list` (`COMPLETE` result format) |
| **Cross-Table Foreign Keys** | Native (`LEFT ANTI JOIN` / `FOREIGN KEY`) | Requires passing parent ID set into custom check | Native (`relationships:` generic test) | Custom SQL or multi-batch setup |
| **Statistical / Drift Checks** | SQL aggregates (mean, quantiles, z-score, PSI CTE) | `@pa.check` / Hypothesis integration | Custom SQL / `dbt-expectations` | Rich built-in statistical expectations |
| **Human-Readable Reports** | Custom JSON / query output | `failure_cases` DataFrame / JSON export | dbt artifacts (`run_results.json`), Elementary/UI | Built-in static HTML Data Docs |
| **Best Fit** | Single-script pipelines, raw DB gates, constrained environments | ML feature pipelines, Python ETL, pytest unit/integration gates | Analytical warehouse modeling (staging -> marts) | Cross-org data governance portals with non-engineer stakeholders |
| **Avoid When** | Need reusable typed Python DataFrame contracts | Data is 100GB+ in a SQL warehouse (don't extract just to validate) | No warehouse / purely local Python ML script | Small CSVs, single-team jobs, or fast serverless functions |

### Minimal Verified GX Core 1.0+ Pattern (Only When Justified)

Verify `gx.__version__` is `>= 1.0` before using this API (do **not** use legacy pre-1.0 `context.get_validator()` or v2/v3 checkpoints):

```python
import great_expectations as gx
import pandas as pd

def run_gx_gate(df: pd.DataFrame) -> dict:
    context = gx.get_context(mode="ephemeral")
    src = context.data_sources.add_pandas("orders_pandas")
    asset = src.add_dataframe_asset("orders_asset")
    batch_def = asset.add_batch_definition_whole_dataframe("full_batch")

    suite = context.suites.add(gx.ExpectationSuite(name="orders_v1"))
    suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column="order_id"))
    suite.add_expectation(gx.expectations.ExpectColumnValuesToBeUnique(column="order_id"))
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="status", value_set=["pending", "paid", "shipped", "cancelled"]
        )
    )

    val_def = context.validation_definitions.add(
        gx.ValidationDefinition(name="orders_val", data=batch_def, suite=suite)
    )
    result = val_def.run(batch_parameters={"dataframe": df})
    return {"success": bool(result.success), "statistics": result.statistics}
```

---

## 2. Failure Routing Policy Matrix

Every rule in a contract must declare an explicit action so engineers do not guess during incidents.

| Policy | Trigger Conditions | Mechanical Behavior | Required Safeguards |
|---|---|---|---|
| **Fail-Fast (`error`)** | Missing/renamed required columns, breaking dtype mismatch, empty batch when `min_rows > 0`, freshness SLA breach, bad-row ratio `> circuit_breaker` | Abort stage before writing to target; return non-zero exit code; page owner | Idempotent staging area so partial writes never leak to downstream tables |
| **Quarantine (`dead_letter`)** | Row-level defect (bad enum, negative quantity, orphan FK, failed cross-column math, duplicate non-winning row) while bad-row ratio `<= circuit_breaker` | Split valid rows to target; write failing rows + `batch_id`, `rule_ids`, `quarantined_at_utc` to quarantine table/prefix | Mandatory circuit breaker (e.g., `<= 1%` or `<= 500` rows), TTL/retention policy, and replay runbook |
| **Warn-Only (`warn`)** | Statistical drift (PSI `0.10–0.25`), row-count z-score between `2.5` and `4.0`, mild null-rate rise below hard ceiling | Allow batch through; emit structured warning event and dashboard annotation | Review warnings weekly; promote chronic warnings to hard rules or recalibrate thresholds |

### Why Silent Coercion and Silent Dropping Are Forbidden
- **Silent coercion** (`errors="coerce"`, `coerce=True` without pre-check) converts corrupt values like `"N/A"` or `"12,345"` into `NaN` or wrong scales, disguising upstream parser breaks as natural missingness.
- **Silent dropping** (`df.dropna()`, `WHERE total > 0` without auditing) distorts totals, creates survivorship bias in ML training data, and destroys financial reconciliation.
- **Rule:** If a pipeline cleans or drops invalid records, it must emit explicit `input_rows`, `valid_rows`, `quarantined_rows`, and per-rule counts on every run.

---

## 3. Schema Evolution & Compatibility Rules

Classify every upstream schema change before deployment using semantic versioning (`MAJOR.MINOR.PATCH`) on the data contract:

| Change Type | Backward Compatible? (New consumer reads old data) | Forward Compatible? (Old consumer reads new data) | Contract Version Bump | Required Handling |
|---|---|---|---|---|
| Add **optional/nullable** column with default | Yes | Yes (if consumer ignores unknown fields or uses explicit column projection) | `MINOR` (`1.1.0`) | Log schema addition; warn if `strict=True` consumer not yet updated |
| Add **required non-null** column | **No** (old data lacks it) | Yes (if ignored) | `MAJOR` (`2.0.0`) | Dual-write or backfill historical partitions before enforcing |
| Remove or rename column | Yes (if unused) | **No** (breaks old consumers) | `MAJOR` (`2.0.0`) | Deprecation window + dual columns (`old_col`, `new_col`) before removal |
| Widen numeric type (`int32` -> `int64`, `float32` -> `float64`) | Yes | Depends on strict typing | `MINOR` (or `MAJOR` for strict Parquet/Arrow readers) | Test downstream Parquet/SQL schema merge behavior |
| Narrow type (`string` -> `int`, `float` -> `int`) or tighten enum/range | **No** | **No** | `MAJOR` (`2.0.0`) | Audit historical records first; quarantine or migrate violations |
| Expand allowed enum values (add `"refunded"`) | Yes | **No** (old switch/model may not handle new value) | `MAJOR` (or `MINOR` if consumer has explicit `OTHER` fallback) | Notify downstream ML encoders & BI dashboards before release |

---

## 4. Producer-Consumer Data Contract Template (YAML)

Store contracts in version control alongside producer and consumer code (e.g., `contracts/orders.v1.yaml`), and validate CI changes against compatibility rules.

```yaml
contract_id: ecommerce.orders
version: "1.2.0"
status: active
compatibility_mode: BACKWARD   # BACKWARD | FORWARD | FULL
owners:
  producer: checkout-platform-team
  consumers: [finance-analytics, churn-ml-team]
  alert_channel: "#data-quality-orders"

dataset:
  location: "warehouse.raw.orders"
  format: parquet
  grain: "One row per finalized or pending customer order"
  primary_key: [order_id]
  partition_key: order_date_utc
  event_time_column: ordered_at_utc
  ingestion_time_column: ingested_at_utc

slas:
  freshness:
    warn_lag_minutes: 90
    error_lag_minutes: 240
    evaluation_window: "24/7"
  completeness:
    expected_partition_arrival_utc: "02:00"
    min_rows_per_day: 1000
    max_row_drop_pct_vs_7d_median: 30

failure_routing:
  structural_failure: fail_fast
  row_failure: quarantine
  quarantine_location: "warehouse.quarantine.orders"
  circuit_breaker_max_bad_ratio: 0.01
  pii_redaction_in_logs: [customer_email, shipping_address]

schema:
  extra_columns: reject   # reject | warn | allow
  columns:
    - name: order_id
      type: int64
      nullable: false
      unique: true
      constraints: {ge: 1}
    - name: customer_id
      type: int64
      nullable: false
      foreign_key: {table: "warehouse.dim.customers", column: customer_id}
    - name: status
      type: string
      nullable: false
      allowed_values: [pending, paid, shipped, cancelled]
    - name: subtotal_cents
      type: int64
      nullable: false
      constraints: {ge: 0}
    - name: tax_cents
      type: int64
      nullable: false
      constraints: {ge: 0}
    - name: total_cents
      type: int64
      nullable: false
      constraints: {ge: 0}
    - name: shipped_at_utc
      type: timestamp[us, tz=UTC]
      nullable: true
      max_null_rate: 0.35

cross_column_invariants:
  - name: total_math
    expression: "subtotal_cents + tax_cents == total_cents"
    severity: quarantine
  - name: shipped_after_ordered
    expression: "shipped_at_utc IS NULL OR shipped_at_utc >= ordered_at_utc"
    severity: quarantine
  - name: shipped_status_requires_timestamp
    expression: "status != 'shipped' OR shipped_at_utc IS NOT NULL"
    severity: quarantine
```
