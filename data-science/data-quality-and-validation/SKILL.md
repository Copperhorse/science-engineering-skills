---
name: data-quality-and-validation
description: Codifies enforceable data quality gates, schema contracts, referential integrity, statistical drift bounds, freshness SLAs, and quarantine routing using SQL assertions, Pandera (pandas/Polars), dbt Core 1.8+ data_tests, and Great Expectations Core 1.0+. Activate when hardening ingestion or feature pipelines, enforcing producer-consumer data contracts, validating schemas/nulls/duplicates/ranges/cross-column invariants, or routing invalid rows to dead-letter storage. Distinct from exploratory profiling (data-profiling-and-eda), pipeline ingestion mechanics (data-pipeline-engineering), and DAG scheduling (pipeline-orchestration-and-observability).
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-science
---

# Data Quality and Validation

## Purpose & Scope

This skill turns data assumptions into **automated, repeatable validation gates** that prevent silent corruption in analytics, ETL/ELT pipelines, and ML training or inference datasets. It covers schema contracts, nullability thresholds, uniqueness and composite keys, referential integrity, domain and cross-column invariants, statistical distribution bounds, freshness/completeness SLAs, and actionable failure routing (fail-fast, quarantine/dead-letter, warn-only).

**Scope boundaries & handoffs:**
- **Upstream discovery:** Use `data-profiling-and-eda` first when column meanings, distributions, or anomalies are unknown; activate this skill once rules can be codified.
- **Ingestion & storage:** Hand off incremental loading, CDC, partitioning, and idempotent write mechanics to `data-pipeline-engineering` and table design/SCDs to `data-modeling-and-warehousing`.
- **Scheduling & paging:** Hand off DAG retries, alerting routes, and orchestration sensors to `pipeline-orchestration-and-observability`.
- **ML splits & production drift:** Hand off train/test split leakage checks to `model-validation-and-data-leakage-audit` and online prediction drift monitoring to `model-serving-and-monitoring`.

## When to Activate

Activate this skill when the task involves:
- Defining or enforcing tabular schemas (required columns, strict dtypes, nullability, unexpected extra columns, coercion policies).
- Implementing missingness contracts (per-column null-rate ceilings, conditional non-null requirements).
- Checking exact duplicates, natural-key or composite-key uniqueness, and foreign-key referential integrity across files or tables.
- Enforcing domain rules (numeric ranges, regex formats, allowed enums) and cross-column invariants (e.g., `shipped_at >= ordered_at`, `subtotal + tax == total`).
- Guarding against upstream breaks via producer-consumer data contracts, schema evolution rules, freshness lag checks, partition arrival checks, or statistical/volume anomaly bounds.
- Designing failure routing so bad rows are quarantined with audit metadata rather than silently coerced or dropped.

## Prerequisites & Initial Inspection

Before choosing a framework or writing checks, inspect the runtime environment and data contract context:

1. **Data grain & keys:** Identify the table/file grain (1 row per what?), primary/composite natural keys, foreign-key parents, event-time vs. ingestion-time columns, and timezone conventions (prefer UTC).
2. **Volume & compute engine:** Measure row count, file size, format (CSV/Parquet/SQL table), available RAM, and whether data already lives in a SQL warehouse/DuckDB/SQLite or Python memory.
3. **Installed toolchain:** Verify exact package versions before emitting API calls (and run `dbt --version` for warehouse projects):
   ```bash
   python -c "import importlib.metadata as m, importlib.util as u; print({p: m.version(p) for p in ('pandera','pandas','polars','great_expectations') if u.find_spec(p)})"
   ```
4. **Consumer criticality:** Determine downstream blast radius (financial ledger vs. internal dashboard vs. ML feature store) to assign severity tiers (`error` / `quarantine` / `warn`) before coding.

## Decision-Making Framework

Apply **Ponytail Minimalism**: use the lightest tool that satisfies the contract without introducing unnecessary infrastructure. Open [references/validation-frameworks-comparison.md](references/validation-frameworks-comparison.md) for the full comparison matrix, schema evolution compatibility rules, and data contract YAML template.

### Tooling Selection

| Situation | Recommended Tool | Avoid / Why |
|---|---|---|
| Single SQL table, warehouse/DuckDB/SQLite gate, `< 15` rules | **Single-pass SQL gate query** or DB constraints (`CHECK`, `UNIQUE`, `NOT NULL`, `FOREIGN KEY`) | Do not spin up Great Expectations or Python extraction just to validate data already in SQL. |
| Warehouse ELT transformations already managed by dbt | **dbt Core 1.8+ `data_tests:`** + singular SQL tests + `dbt source freshness` | Avoid duplicating dbt tests in an external Python runner unless validating raw pre-load files. |
| Python ETL / ML preprocessing on pandas or Polars DataFrames | **Pandera 0.20+/0.3x** (`DataFrameModel` / `DataFrameSchema`) | Do not write ad-hoc scattered `assert` statements that stop on the first failure and lack row-level failure reports. |
| Multi-team governance needing HTML Data Docs, shared expectation catalogs, and cross-engine checkpoints | **Great Expectations Core 1.0+** (`gx.get_context()`) | Overkill for single-team scripts, small CSVs, or lightweight CI checks. |

### Failure Routing Policy

| Violation Type | Default Action | Rationale |
|---|---|---|
| Structural break (missing required column, breaking dtype change, empty batch, stale SLA breach) | **Fail-fast (`error`)** | Downstream transforms cannot interpret rows safely; halt before corrupting targets. |
| Row-level domain defect (negative price, invalid enum, orphan FK, failed cross-column math) in high-volume feeds | **Quarantine / Dead-letter** (up to a strict bad-row cap, e.g., `<= 1%`, else fail-fast) | Preserves pipeline throughput for valid records while retaining full auditability and replayability. |
| Soft distribution drift (PSI, quantile shift, mild volume swing) | **Warn-only (`warn`)** with logged metrics | Prevents alert fatigue from seasonal spikes while surfacing upstream behavior changes early. |

**Hard rule:** Never silently coerce unparseable strings to `NaN` or drop failing rows without recording counts, rule IDs, and quarantine destinations.

## Step-by-Step Workflow

1. **Profile & classify rules:** Separate *hard structural invariants* (schema, keys, integrity, freshness) from *soft statistical checks* (volume, null-rate drift, distribution shift). Consult [references/statistical-and-freshness-checks.md](references/statistical-and-freshness-checks.md) when designing statistical or lag bounds.
2. **Select the validation layer:** Place checks at **system boundaries**—raw landing/ingestion (schema + freshness), post-transform/curated layer (uniqueness, FKs, business invariants), and pre-model handoff (feature ranges, null ceilings).
3. **Define schema evolution policy:** Declare compatibility mode (`BACKWARD`, `FORWARD`, `FULL`) and how extra columns behave (`strict=True` vs. `strict="filter"` vs. additive nullable columns with version bump).
4. **Implement checks with lazy aggregation:** Collect *all* rule violations in a single validation pass rather than crashing on the first failing column.
5. **Wire failure routing & circuit breakers:** Route row-level defects to a partitioned quarantine table/file with `batch_id`, `failed_rules`, and `quarantined_at`; abort the batch if quarantined fraction exceeds the configured threshold.
6. **Verify rules with negative tests:** Run automated tests with intentionally broken fixtures (missing column, duplicate composite key, null FK, precision edge case, stale timestamp) to prove every check actually fires.
7. **Emit structured validation telemetry:** Persist a JSON/table summary per batch (`batch_id`, `row_count`, `valid_count`, `quarantined_count`, `rule_results`, `max_event_ts`, `status`).

## Technical Implementation

Open [examples/pandera-and-dbt-contracts.md](examples/pandera-and-dbt-contracts.md) for complete, executable examples across Pandera (pandas & Polars), dbt Core 1.8+, and zero-dependency SQL.

### 1. Pandera `DataFrameModel` with Strict Schema & Quarantine Split (0.20+/0.3x)

Use backend-explicit imports (`pandera.pandas` or `pandera.polars`). Keep `coerce=False` by default so silent type casting cannot hide upstream drift; parse explicitly before validation when string inputs are expected.

```python
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

class OrdersContract(pa.DataFrameModel):
    order_id: Series[int] = pa.Field(unique=True, ge=1, nullable=False)
    customer_id: Series[int] = pa.Field(ge=1, nullable=False)
    status: Series[str] = pa.Field(isin=["pending", "paid", "shipped", "cancelled"])
    subtotal_cents: Series[int] = pa.Field(ge=0)
    tax_cents: Series[int] = pa.Field(ge=0)
    total_cents: Series[int] = pa.Field(ge=0)

    class Config:
        strict = True      # Reject unexpected extra columns
        coerce = False     # Fail on dtype mismatch instead of silent casting

    @pa.dataframe_check
    def total_equals_subtotal_plus_tax(cls, df: pd.DataFrame) -> Series[bool]:
        return df["subtotal_cents"] + df["tax_cents"] == df["total_cents"]

def validate_and_quarantine(df: pd.DataFrame, max_bad_ratio: float = 0.01):
    try:
        valid_df = OrdersContract.validate(df, lazy=True)
        return valid_df, df.iloc[0:0].copy(), []
    except pa.errors.SchemaErrors as exc:
        failures = exc.failure_cases
        bad_idx = failures["index"].dropna().unique()
        # Structural errors (e.g., missing/extra column) have null row index -> fail fast
        if len(bad_idx) == 0 or (len(bad_idx) / max(len(df), 1)) > max_bad_ratio:
            raise
        quarantined = df.loc[bad_idx].copy()
        valid = df.drop(index=bad_idx).copy()
        return valid, quarantined, failures[["column", "check"]].drop_duplicates().to_dict("records")
```

### 2. Lightweight Single-Pass SQL Gate (Zero Extra Dependencies)

When data is already in PostgreSQL, DuckDB, or SQLite, validate in one table scan:

```sql
SELECT
    COUNT(*) AS total_rows,
    COUNT(*) FILTER (WHERE order_id IS NULL) AS null_order_id,
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_order_id,
    COUNT(*) FILTER (WHERE subtotal_cents + tax_cents <> total_cents) AS bad_total_math,
    COUNT(*) FILTER (WHERE shipped_at IS NOT NULL AND shipped_at < ordered_at) AS inverted_dates,
    MAX(ordered_at) AS max_ordered_at
FROM staging_orders;
```

### 3. dbt Core 1.8+ Schema Tests (`data_tests:`) & Freshness

Use `data_tests:` (replacing legacy `tests:`) in `models/schema.yml` and place cross-column or composite-key invariants in singular SQL files under `tests/`:

```yaml
version: 2
models:
  - name: fct_orders
    columns:
      - name: order_id
        data_tests: [not_null, unique]
      - name: customer_id
        data_tests:
          - not_null
          - relationships:
              to: ref('dim_customers')
              field: customer_id
      - name: status
        data_tests:
          - accepted_values:
              values: ['pending', 'paid', 'shipped', 'cancelled']
```

For Great Expectations Core 1.0+ (`gx.get_context()`, `BatchDefinition`, `ExpectationSuite`, `ValidationDefinition`), see [references/validation-frameworks-comparison.md](references/validation-frameworks-comparison.md).

## Validation & Quality Assurance

A validation suite that exits `0` proves nothing until tested against defective inputs:
- **Negative / mutation tests:** Write `pytest` cases feeding malformed DataFrames or tables (each rule violated independently + combined multi-rule failure) and assert exact failure reasons and quarantine counts.
- **Boundary tests:** Test empty inputs (`0` rows), 100% null columns, timezone-naive vs. UTC timestamps, float rounding (`np.isclose(..., atol=1e-6)` when cents aren't available), and Unicode/whitespace padding in enum strings.
- **Circuit-breaker test:** Verify that exceeding `max_bad_ratio` aborts the job instead of silently quarantining 50% of a batch.
- **SQL `NULL` semantics check:** Remember `NULL <> value` evaluates to `UNKNOWN` (excluded by `WHERE`). Always test `IS NULL` explicitly or use `IS DISTINCT FROM` in SQL assertions.

## Failure Modes & Troubleshooting

| Symptom | Root Cause | Diagnostic & Fix |
|---|---|---|
| Pipeline passes, but downstream charts show `NaN` spikes | `coerce=True` or `pd.to_numeric(errors="coerce")` silently turned malformed strings into nulls without a null-rate ceiling | Disable silent coercion; validate raw strings first or enforce `max_null_rate` check after explicit parsing. |
| False failures on `subtotal + tax == total` | Binary floating-point drift (`0.1 + 0.2 != 0.3`) | Store monetary amounts as integer minor units (cents) or `Decimal`; otherwise compare with `np.isclose(a + b, c, atol=1e-6)`. |
| Freshness alerts fire every night or DST shift | Comparing timezone-naive local timestamps to UTC `NOW()`, or ignoring low-volume weekend/night windows | Normalize all event/load timestamps to UTC; check partition arrival or time-of-day aware thresholds. |
| Teams ignore validation alerts | Hard `error` alerts triggered by noisy $p < 0.05$ KS tests on `N > 100,000` rows | Switch statistical checks to effect-size bounds (PSI / Wasserstein / KS statistic $D$, not $p$-value alone) and route to `warn`. |
| Referential integrity fails sporadically | Race condition loading child fact table before parent dimension table completes | Enforce DAG ordering or validate against a consistent snapshot/watermark timestamp. |

## Performance & Resource Optimization

- **Push down to the engine:** Run uniqueness, FK joins, null counts, and range checks in SQL or Polars `LazyFrame` rather than pulling gigabytes into pandas.
- **Single-pass scans:** Combine column-level counters into one `SELECT COUNT(*) FILTER (...)` query or one `lazy=True` Pandera pass to avoid scanning large Parquet/tables once per rule.
- **Memory-bounded Python validation:** For datasets exceeding ~30% of available RAM, validate in row-group/chunk streams (Parquet batches) for row-level rules, and run global checks (uniqueness, FKs, exact quantiles) in DuckDB/Polars streaming mode.
- **Sampling rules:** Never sample for primary-key uniqueness, referential integrity, or financial invariants—sampling misses rare corrupt records. Stratified or reservoir sampling is acceptable only for expensive regex or approximate distribution diagnostics on massive tables (document sample size and CI).

## Security, Privacy & Responsible Engineering

- **No PII in logs or alerts:** Pandera `failure_cases`, GX unexpected value lists, and SQL debug prints can leak raw emails, SSNs, or tokens into CI logs and Slack alerts. Redact or hash sensitive columns before logging failure samples; report row counts and synthetic `row_id`s instead.
- **Lock down quarantine storage:** Dead-letter tables/buckets hold raw uncleaned PII and malformed payloads—apply the same encryption, IAM/RBAC, and retention TTL as production tables.
- **Parameterized SQL only:** Never interpolate untrusted table/column names or threshold values via f-strings into validation SQL; validate identifiers against an allowlist and bind values as parameters.
- **Subgroup completeness:** Check missingness and quarantine rates across key demographic or geographic slices when data feeds human-impacting ML models; systematic drops in one subgroup silently bias downstream predictions.

## Output Expectations

Every validation deliverable should produce:
1. **Versioned contract/check code** (Pandera model, dbt `schema.yml` + singular tests, or SQL gate script) with explicit severity tiers and circuit-breaker thresholds.
2. **Automated negative tests** proving each check catches its target defect.
3. **Structured validation report** (JSON/table) containing `batch_id`, `checked_at_utc`, `engine_version`, `row_count`, `valid_count`, `quarantined_count`, per-rule status/counts, freshness lag, and overall gate decision (`PASS`, `WARN`, `FAIL`).
4. **Explicit coverage disclosure:** State which invariants are enforced, which are unverified (e.g., external parent table unavailable), and any statistical threshold assumptions or sample sizes.

## References

- **Local Guides & Examples:**
  - [references/validation-frameworks-comparison.md](references/validation-frameworks-comparison.md) — Open when selecting between SQL, Pandera, dbt, and Great Expectations 1.0+, defining failure-routing policies, or authoring a producer-consumer YAML data contract with schema evolution rules.
  - [references/statistical-and-freshness-checks.md](references/statistical-and-freshness-checks.md) — Open when configuring PSI, KS, JS divergence, robust row-count bounds, freshness lag SLAs, or mitigating alert fatigue.
  - [examples/pandera-and-dbt-contracts.md](examples/pandera-and-dbt-contracts.md) — Open when implementing concrete Pandera (`pandas`/`polars`), dbt Core 1.8+, or zero-dependency SQL validation gates.
- **Official Documentation:**
  - Pandera (0.20+/0.3x): https://pandera.readthedocs.io/en/stable/
  - Great Expectations Core (1.0+): https://docs.greatexpectations.io/docs/core/
  - dbt Core (1.8+ `data_tests` & freshness): https://docs.getdbt.com/docs/build/data-tests
  - Polars LazyFrame & Schema: https://docs.pola.rs/
