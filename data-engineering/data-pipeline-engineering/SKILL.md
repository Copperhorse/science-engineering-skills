---
name: data-pipeline-engineering
description: Designs and implements reliable, idempotent data ingestion and transformation pipelines across batch, micro-batch, CDC, API, and file sources. Activate when building ETL/ELT workflows, incremental loaders, cursor-paginated API extractors, log-based CDC pipelines, Parquet/CSV/JSONL file ingesters, safe historical backfills, schema evolution/quarantine handling, or partitioning layouts. Does NOT cover Airflow/Prefect/Dagster DAG scheduling/alerting (use pipeline-orchestration-and-observability), warehouse dimensional modeling (use data-modeling-and-warehousing), or deep SQL query plan tuning (use sql-engineering-and-query-optimization).
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-engineering
---

# Data Pipeline Engineering

## Purpose & Scope

Build fault-tolerant, idempotent, resource-aware data pipelines that move data from APIs, OLTP databases, and files into analytical stores or lakehouses without duplicates, silent data loss, or source overload.

- **In scope:** ETL vs. ELT architecture, batch vs. streaming selection, incremental ingestion (high-watermark, partition overwrite, log-based CDC), resilient API extraction (cursor pagination, rate limits, jittered retries), atomic file ingestion, staging-and-upsert idempotency, isolated backfills, schema evolution/quarantine, partitioning, and ingestion lineage.
- **Explicit handoffs:**
  - DAG scheduling, retries, SLA alerting, and run monitoring -> `pipeline-orchestration-and-observability`
  - Star schemas, SCD Type 2, and warehouse layer design -> `data-modeling-and-warehousing`
  - Declarative schema contracts and assertion suites (Pandera/GX/dbt) -> `data-quality-and-validation`
  - `EXPLAIN ANALYZE`, index design, and query tuning -> `sql-engineering-and-query-optimization`
  - Packaging Python modules and typing -> `python-data-science-engineering`
  - Document chunking and vector indexing after ingestion -> `rag-and-retrieval-engineering`

## When to Activate

Activate this skill when the user asks to:
- Build or refactor an API, database, or cloud/local file ingestion pipeline.
- Convert a slow full-refresh job into an incremental loader or CDC pipeline.
- Fix duplicate rows, missing late-arriving records, or non-idempotent reruns.
- Plan a historical backfill across months/years without impacting production OLTP databases.
- Handle schema drift, bad records (dead-letter/quarantine), or Parquet small-file explosion.
- Decide between ETL vs. ELT or batch vs. streaming (Kafka/Flink) for a data workflow.

## Prerequisites & Initial Inspection

Before designing or writing code, inspect the source, sink, and execution environment:
1. **SLAs & semantics:** Required data freshness (seconds, minutes, hours, daily), late-arrival window, delete semantics (soft `deleted_at` vs. hard `DELETE`), and primary/natural keys.
2. **Volume & growth:** Current rows/bytes, daily delta volume, peak payload size, and API rate limits/quotas.
3. **Runtime resources:** Check CPU cores, RAM, disk space, and installed versions (`python --version`, `psql --version`, `sqlite3 --version`, installed packages) before choosing in-memory vs. streaming/chunked execution.
4. **Source constraints:** Confirm whether an OLTP read replica exists, whether `updated_at` is indexed and monotonically reliable (UTC, server-set), and whether WAL logical replication is enabled for CDC.

## Decision-Making Framework

Apply the **Ponytail Rule**: choose the simplest architecture that satisfies verified latency, correctness, and compliance requirements. **Never deploy Kafka/Flink streaming when hourly or daily batch meets the latency SLA.**

### 1. ETL vs. ELT

| Criterion | Choose **ETL** (Transform Before Load) | Choose **ELT** (Load Raw, Transform in Sink) |
|---|---|---|
| **PII / Compliance** | Sensitive PII/PCI must be redacted, tokenized, or dropped *before* entering the warehouse/lake. | Raw landing zone is access-controlled and authorized to hold raw payloads. |
| **Compute & Transform Type** | Non-SQL work (binary parsing, PDF/image extraction, API enrichment, heavy regex/ML). | Set-based SQL joins, aggregations, windowing pushed down to DuckDB/Postgres/Snowflake/BigQuery. |
| **Reprocessability** | Acceptable to re-extract from source if business logic changes. | Must replay/re-derive curated tables from immutable raw history without re-hitting source APIs. |
| **Hybrid Default** | Use **EtLT**: minimal pre-load PII scrubbing + schema normalization, then full SQL transforms in-warehouse. | — |

### 2. Batch vs. Micro-Batch vs. Streaming & Incremental Strategy

| Pattern | Best Fit | Unsuitable When | Key Safeguard |
|---|---|---|---|
| **Full Refresh** | Small dimensions (`< 100k` rows / `< 50 MB`) with no reliable change column. | Large tables, tight API quotas, or strict source load limits. | Atomic table swap (`staging` -> `target`) so readers never see empty tables. |
| **High-Watermark Query** | Tables/APIs with indexed server-set `updated_at` + monotonic tie-breaker `id`. | Source executes hard `DELETE`s (invisible to polling) or unindexed timestamps. | Apply **lookback window** (e.g., `watermark - 1h/24h`) + idempotent upsert for late arrivals. |
| **Atomic Partition Overwrite** | Append-only event/log data cleanly partitioned by `event_date`. | Updates mutate arbitrarily old partitions unpredictably. | Stage full partition, validate, then atomically replace target partition. |
| **Log-Based CDC (WAL/Debezium)** | Must capture hard `DELETE`s, sub-minute freshness, or eliminate OLTP polling load. | Simple daily BI reports where batch suffices (unnecessary operational complexity). | Monitor WAL/replication slot retention to avoid filling source primary disk. |
| **Streaming (Kafka + Flink/Spark)** | Sub-second to second-level operational actions (fraud, live alerting) requiring event-time windows. | Hourly/daily dashboards or reporting (over-engineered; fails Ponytail check). | Define explicit **event-time watermarks** and allowed lateness + side-output for too-late data. |

For full comparison tables, CDC trade-offs, cursor pagination proofs, and jitter math, read [references/ingestion-patterns-and-idempotency.md](references/ingestion-patterns-and-idempotency.md).

## Step-by-Step Workflow

1. **Lock the ingestion contract:** Define grain, primary key, event-time vs. processing-time columns, delete handling, nullability, and quarantine policy.
2. **Parameterize the execution window:** Accept explicit `[window_start, window_end)` half-open intervals or partition keys as CLI/function arguments. Never hardcode `NOW()` or `CURRENT_DATE` inside core logic.
3. **Extract defensively:**
   - For APIs: use **cursor (keyset) pagination**, explicit connect/read timeouts, `429 Retry-After` compliance, exponential backoff with **full jitter**, and checkpoint resume cursors after durable writes.
   - For files: track processed URIs + content hashes/ETags in a manifest table; write to `<file>._tmp` and commit via atomic rename (`os.replace`).
4. **Validate & quarantine at the boundary:** Route malformed records (missing PK, unparseable types, schema violations) to a dead-letter/quarantine table with raw payload, error reason, and `run_id` rather than silently dropping rows or poisoning the target.
5. **Stage, deduplicate, and load idempotently:** Load batch into a staging table/prefix, deduplicate by primary key keeping the latest `(updated_at DESC, tie_breaker DESC)`, then execute an atomic `MERGE` / `ON CONFLICT DO UPDATE` or atomic partition overwrite.
6. **Advance watermark atomically:** Commit target upsert and watermark update in the **same transaction** (or only after verified atomic file/partition commit). Never advance watermarks during historical backfills.
7. **Verify idempotency & reconcile:** Run the job twice on the same window and assert identical target row counts, primary-key uniqueness, and deterministic content checksums.

## Technical Implementation

### Core Pattern 1: Resilient Backoff with Full Jitter & Atomic File Landing (Python 3.11+)

```python
from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


def call_with_full_jitter(
    fn: Callable[[], tuple[int, T, float | None]],
    *,
    max_attempts: int = 5,
    base_delay_s: float = 0.5,
    cap_delay_s: float = 30.0,
) -> T:
    """Retry transient HTTP failures honoring Retry-After and full jitter."""
    for attempt in range(max_attempts):
        status, payload, retry_after_s = fn()
        if 200 <= status < 300:
            return payload
        if status not in RETRYABLE_STATUS or attempt == max_attempts - 1:
            raise RuntimeError(f"Non-retryable or exhausted HTTP status={status}")
        exp_cap = min(cap_delay_s, base_delay_s * (2 ** attempt))
        sleep_s = retry_after_s if retry_after_s is not None else random.uniform(0.0, exp_cap)
        time.sleep(min(sleep_s, cap_delay_s))
    raise AssertionError("Unreachable")


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Land file atomically on POSIX/local filesystems via temp-file + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}._tmp")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
```

### Core Pattern 2: Staging -> Deduplicate -> Idempotent `MERGE` (PostgreSQL 15+)

```sql
BEGIN;

-- 1. Bulk-load batch into session-scoped staging table (via COPY in production)
-- 2. Deduplicate within the batch and atomically upsert into target
WITH ranked AS (
    SELECT
        order_id, customer_id, status, amount_cents, updated_at, _run_id, _ingested_at,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY updated_at DESC, _ingested_at DESC
        ) AS rn
    FROM stg_orders
)
MERGE INTO analytics_orders AS tgt
USING (SELECT * FROM ranked WHERE rn = 1) AS src
ON tgt.order_id = src.order_id
WHEN MATCHED AND src.updated_at >= tgt.updated_at THEN
    UPDATE SET
        customer_id  = src.customer_id,
        status       = src.status,
        amount_cents = src.amount_cents,
        updated_at   = src.updated_at,
        _run_id      = src._run_id,
        _ingested_at = src._ingested_at
WHEN NOT MATCHED THEN
    INSERT (order_id, customer_id, status, amount_cents, updated_at, _run_id, _ingested_at)
    VALUES (src.order_id, src.customer_id, src.status, src.amount_cents, src.updated_at, src._run_id, src._ingested_at);

-- 3. Advance high-watermark in the SAME transaction (skip during isolated backfills)
INSERT INTO pipeline_watermarks (pipeline_name, watermark_ts, tie_breaker_id, updated_at)
SELECT 'orders_api', MAX(updated_at), MAX(order_id), NOW()
FROM stg_orders
ON CONFLICT (pipeline_name) DO UPDATE
SET watermark_ts   = GREATEST(pipeline_watermarks.watermark_ts, EXCLUDED.watermark_ts),
    tie_breaker_id = EXCLUDED.tie_breaker_id,
    updated_at     = EXCLUDED.updated_at;

COMMIT;
```

For a complete executable end-to-end Python + SQLite/PostgreSQL pipeline with cursor pagination, retries, quarantine, and idempotency tests, open [examples/idempotent-incremental-api-pipeline.md](examples/idempotent-incremental-api-pipeline.md).

## Validation & Quality Assurance

Run these mandatory checks before declaring any pipeline production-ready:
- **Idempotency proof (2x run test):** Execute the same `[start, end)` window twice consecutively; verify `row_count(run1) == row_count(run2)`, zero duplicate primary keys, and identical table checksum.
- **Late-arrival & out-of-order test:** Replay an older record with `updated_at < tgt.updated_at` and verify the `MERGE` guard (`src.updated_at >= tgt.updated_at`) refuses to overwrite newer state; replay a late-arriving newer record inside the lookback window and verify it updates cleanly.
- **Partial-failure atomicity test:** Abort mid-batch and confirm neither partial target rows nor an advanced watermark were persisted.
- **Reconciliation check:** Compare `source_extracted == target_upserted + duplicates_collapsed + quarantined_rows`.
- **Quarantine volume alarm:** Fail or alert if quarantined rows exceed a defined threshold (e.g., `> 1%` of batch), signaling upstream schema breakage.

## Failure Modes & Troubleshooting

| Failure Mode | Root Cause | Concrete Fix |
|---|---|---|
| **Duplicate or skipped API records** | Using `OFFSET`/`LIMIT` pagination on a mutating source table (rows shift between pages). | Switch to keyset/cursor pagination ordered by `(updated_at, id)` or opaque server cursor. |
| **Silent resurrection / phantom rows** | Source performs hard `DELETE`s while pipeline uses `updated_at` watermark polling. | Switch to log-based CDC (Debezium/WAL), add soft-delete tombstones, or run periodic key-diff reconciliation. |
| **Missing boundary records** | Using strict `>` on non-unique `updated_at` without a tie-breaker ID, or omitting lookback for uncommitted transactions. | Filter `(updated_at, id) > (wm_ts, wm_id)` plus lookback window (`wm_ts - interval`) with idempotent upsert. |
| **Backfill corrupts live watermark** | Backfill job writes its historical `MAX(updated_at)` into the live watermark table. | Pass `--mode=backfill` to disable live watermark writes, or use `GREATEST()` + separate backfill state table. |
| **Small-file explosion** | Writing one Parquet file per micro-batch or partitioning by high-cardinality keys (`user_id`). | Partition by coarse date (`event_date=YYYY-MM-DD`), buffer to 128–512 MB files, and schedule periodic compaction. |
| **Pipeline crashes on upstream column addition** | Strict positional CSV parsing or rigid schema-on-write rejecting additive nullable columns. | Parse by column header, allow additive nullable columns, and quarantine breaking type narrows/missing required fields. |

For the full backfill playbook, OLTP protection limits, schema compatibility matrix, and Parquet sizing/partitioning rules, read [references/backfills-schema-evolution-and-partitioning.md](references/backfills-schema-evolution-and-partitioning.md).

## Performance & Resource Optimization

- **Columnar formats & compression:** Land analytical files as **Parquet** with **Zstd** (best compression/speed balance for cold & warm lakehouse storage) or **Snappy** (lowest CPU overhead for hot intermediate shuffle/compute); avoid raw CSV/JSONL in curated layers.
- **Target file sizes:** Aim for **128–512 MB** per compressed Parquet file (row groups 64–128 MB) to maximize predicate pushdown and minimize object-store `LIST`/open latency.
- **Bulk load over row loops:** Use PostgreSQL `COPY` / DuckDB `read_parquet` / bulk `executemany` into staging tables; never execute per-row `INSERT` or `UPDATE` inside Python loops.
- **Bounded memory:** Stream API pages and chunk file readers (e.g., 10k–50k rows per batch) so peak RAM is $O(\text{batch size})$, not $O(\text{total history})$.
- **OLTP protection during backfills:** Query read replicas, slice by narrow date chunks, cap concurrency (`1–2` workers), add inter-batch throttling, and pause if replica lag spikes.

## Security, Privacy & Responsible Engineering

- **Pre-load PII handling:** If the target lakehouse/warehouse is shared broadly, redact, hash (salted HMAC), or tokenize PII during the **E**xtract/pre-load step (EtLT) before writing raw files.
- **Zero hardcoded credentials:** Inject API tokens and DB DSNs via environment variables or secret managers; use least-privilege read-only source credentials and scoped write permissions on the target schema.
- **Parameterized SQL & safe parsing:** Bind all watermarks, cursors, and values via DB-API parameters; never interpolate untrusted API strings into SQL or table/file paths (sanitize partition values against path traversal).
- **Safe logging & lineage:** Log counts, durations, `run_id`, and cursors—never log raw PII payloads or auth headers. Stamp `_ingested_at`, `_run_id`, and `_source_system` on ingested rows for auditability and incident rollback.

## Output Expectations

Every pipeline design or implementation produced with this skill must deliver:
1. **Architecture rationale:** Explicit ETL vs. ELT and batch vs. CDC vs. streaming decision tied to latency SLAs, delete semantics, and resource budgets.
2. **Idempotent contract:** Primary key, deduplication tie-breaker, watermark/lookback or partition-overwrite specification, and quarantine behavior.
3. **Executable implementation:** Parameterized, resource-bounded code/SQL with explicit timeouts, jittered retries, and atomic commits.
4. **Backfill & schema plan:** Safe historical replay procedure isolated from live state, plus schema evolution rules.
5. **Verification evidence:** Commands and observed outputs confirming 2x-run idempotency, late-arrival handling, and row reconciliation.

## References

### Local Bundled Guides (Open on Demand)
- [references/ingestion-patterns-and-idempotency.md](references/ingestion-patterns-and-idempotency.md) — Open when selecting ETL vs. ELT or batch vs. CDC vs. streaming, designing cursor pagination/retry jitter, or implementing atomic `MERGE`/manifest idempotency across PostgreSQL, SQLite, and object storage.
- [references/backfills-schema-evolution-and-partitioning.md](references/backfills-schema-evolution-and-partitioning.md) — Open when planning historical backfills against live OLTP systems, defining schema evolution/quarantine rules, or tuning Parquet file sizes and partition keys.
- [examples/idempotent-incremental-api-pipeline.md](examples/idempotent-incremental-api-pipeline.md) — Open for a complete, runnable Python 3.11+ incremental API pipeline with cursor pagination, jittered `429`/`503` retries, quarantine table, staging deduplication, idempotent SQLite/PostgreSQL upserts, and verification tests.

### Verified External Documentation
- PostgreSQL `MERGE`, `COPY`, and Logical Replication: https://www.postgresql.org/docs/current/sql-merge.html & https://www.postgresql.org/docs/current/logical-replication.html
- SQLite `UPSERT` (`ON CONFLICT`) and `STRICT` Tables: https://www.sqlite.org/lang_upsert.html & https://www.sqlite.org/stricttables.html
- Debezium Log-Based CDC Architecture: https://debezium.io/documentation/reference/stable/architecture.html
- Apache Parquet Format & Compression Specifications: https://parquet.apache.org/docs/file-format/
- AWS Architecture Blog — Exponential Backoff and Jitter: https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/
