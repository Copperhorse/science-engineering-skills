# Backfills, Schema Evolution & Partitioning Reference

Use this guide when replaying large historical windows against live production systems, designing backward-compatible schema evolution and quarantine tables, or sizing Parquet partitions to avoid small-file explosion.

---

## 1. Safe Historical Backfill Playbook

Backfilling months or years of data is one of the highest-risk operations in data engineering: poorly designed backfills saturate production OLTP databases, corrupt live incremental watermarks, or produce thousands of tiny files.

### Rule 1: Parameterize Every Pipeline Window
Every ingestion entry point must accept explicit half-open boundaries `[start_ts, end_ts)` (or explicit `partition_date` lists) and an execution mode flag (`--mode incremental | backfill`):
- **Never** derive the extraction window from `datetime.now()` or `CURRENT_DATE` deep inside transformation code.
- Half-open intervals (`ts >= start_ts AND ts < end_ts`) guarantee adjacent slices tile cleanly with zero overlap gaps and zero double-counted boundary timestamps.

### Rule 2: Isolate Backfill State from Live Incremental Watermarks
A common catastrophic bug: running a backfill for `2024-01-01..2024-12-31` overwrites `pipeline_watermarks.watermark_ts` from `2026-12-22` back to `2024-12-31`, causing the next scheduled incremental run to attempt pulling 2 years of data in one shot.

**Mandatory safeguards:**
1. When `--mode backfill` is set, **do not write** to the live `pipeline_watermarks` table. Track chunk progress in a separate `backfill_progress(backfill_id, chunk_start, chunk_end, status, rows_loaded, updated_at)` table.
2. Even in incremental mode, defend the watermark update with `GREATEST(existing_watermark, new_watermark)` so out-of-order runs can never rewind the cursor.
3. Preserve monotonic update guards (`WHERE src.updated_at >= tgt.updated_at`) in target `MERGE`/`UPSERT` statements so replaying 2024 history cannot overwrite 2026 updates to long-lived entities (e.g., customer profiles or open orders).

### Rule 3: Protect Source OLTP Databases
Never run an unthrottled `SELECT * FROM orders WHERE created_at BETWEEN '2024-01-01' AND '2025-12-31'` against a primary OLTP database.

| Protection Layer | Concrete Implementation |
|---|---|
| **Read Replica Routing** | Point backfill connections exclusively to an asynchronous read replica (never the primary writer) with a dedicated low-priority DB user (`SET statement_timeout = '60s';`). |
| **Chunked Slicing** | Break 2 years into deterministic slices (e.g., 1 day or 1 week per chunk, sized to `< 500k` rows / `< 500 MB` per slice) ordered chronologically or reverse-chronologically depending on business priority. |
| **Bounded Concurrency** | Cap parallel backfill workers to `1–2` against OLTP sources (or match spare replica CPU `< 30%`). More workers cause disk I/O thrashing and lock/buffer-pool eviction. |
| **Inter-Batch Throttling** | Insert a configurable sleep/rate budget (e.g., `0.5–2.0s` between chunks or max rows/sec) to let production traffic share IOPS. |
| **Replica Lag Circuit Breaker** | Before each chunk, query replica lag; pause automatically if lag exceeds threshold (e.g., `> 10s`). |
| **Index Verification** | Run `EXPLAIN` on the chunk query first to verify an index range scan on `(created_at, id)` or `(updated_at, id)`—never a full table scan per chunk! |

Example PostgreSQL replica lag check before launching each backfill chunk:
```sql
SELECT
    CASE
        WHEN pg_is_in_recovery() THEN
            EXTRACT(EPOCH FROM (NOW() - pg_last_xact_replay_timestamp()))
        ELSE 0
    END AS replica_lag_seconds;
```
If `replica_lag_seconds > 10.0`, sleep with backoff and re-check before querying the next slice.

### Rule 4: Backfill Execution & Cutover Checklist
1. **Dry-run 1 representative slice** (e.g., 1 high-volume day) and measure source query time, memory peak, output Parquet file size, and target upsert duration.
2. **Verify downstream dependencies:** If downstream curated tables aggregate from raw partitions, backfill upstream partitions first, then rebuild downstream partitions in dependency order (using partition overwrite).
3. **Reconcile per-month/per-day totals:** Compare `COUNT(*)` and numeric sums (e.g., `SUM(amount_cents)`) between source and sink per partition before marking the backfill complete.

---

## 2. Schema Evolution & Compatibility Rules

Upstream APIs and databases inevitably change. Classify every schema change by compatibility so pipelines degrade safely instead of silently corrupting metrics or crashing overnight.

### Compatibility Definitions
- **Backward compatible:** New schema/code can read old historical data (most critical for analytical queries scanning multi-year Parquet partitions).
- **Forward compatible:** Old schema/code can safely read new incoming data (critical when producers upgrade before consumers).
- **Full compatible:** Both backward and forward compatible.

### Change Classification Matrix

| Schema Change | Compatibility | Safe Auto-Handling in Pipeline | Required Action |
|---|---|---|---|
| **Add optional/nullable column** | Full (if default is `NULL`) | Yes — evolve target schema (`ADD COLUMN`), backfill historical nulls as `NULL` | Log schema change event; verify downstream `SELECT *` doesn't break positional consumers |
| **Widen numeric type** (`INT32 -> INT64`, `FLOAT32 -> FLOAT64`) | Backward (usually) | Conditional — requires explicit cast in Parquet/SQL readers | Verify Parquet engine supports schema merge; update contract version |
| **Add enum value** | Forward-breaking for strict consumers | Route to staging; alert if unexpected enum appears | Update downstream `CASE`/validation rules before promoting |
| **Rename column** (`amt -> amount_cents`) | **Breaking** | **No** — triggers silent NULLs in old name + unknown column | Dual-write or map alias in staging (`COALESCE(amount_cents, amt)`), migrate consumers, deprecate old name |
| **Drop column** | **Breaking** | **No** — breaks downstream queries | Deprecate with notice, remove downstream refs first, then drop |
| **Narrow type / change unit** (`DECIMAL -> INT`, dollars -> cents) | **Breaking (silent corruption risk!)** | **No** — quarantine immediately | Create new column (`amount_cents`) rather than mutating meaning of existing column |
| **Tighten nullability** (nullable -> `NOT NULL`) | **Breaking** on historical data | **No** — quarantine null rows | Clean historical data or supply explicit sentinel/default before tightening |

### Dead-Letter / Quarantine Table Pattern
Never silently drop malformed rows (`except Exception: pass`) and avoid crashing an entire 1M-row batch over 3 bad vendor records—unless bad rows exceed an anomaly threshold.

Standard quarantine schema:
```sql
CREATE TABLE pipeline_quarantine (
    quarantine_id   BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    pipeline_name   TEXT NOT NULL,
    run_id          TEXT NOT NULL,
    source_cursor   TEXT,
    source_pk       TEXT,
    error_code      TEXT NOT NULL,   -- e.g., 'MISSING_PK', 'INVALID_TIMESTAMP', 'TYPE_MISMATCH'
    error_detail    TEXT NOT NULL,
    raw_payload     TEXT NOT NULL,   -- verbatim JSON/CSV row (redacted if PII policy applies)
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    replayed_at     TIMESTAMPTZ      -- populated once fixed and re-ingested
);
```
**Circuit breaker rule:** Abort the pipeline run (do not commit) if `quarantined_rows / total_rows > max_error_rate` (e.g., `1%` or `> 100` rows on small batches). A 50% quarantine rate indicates an upstream API/schema outage, not isolated dirty records.

---

## 3. Partitioning, File Sizing & Data Lineage

### Parquet File Sizing Rules
- **Sweet spot:** **128 MB – 512 MB** per compressed Parquet file (with row groups of **64 MB – 128 MB**).
- **Small-file explosion:** Having 100,000 files of 50 KB each causes:
  - Seconds-to-minutes spent solely on S3/GCS `LIST` and Parquet footer metadata reads.
  - Lost columnar dictionary/RLE compression efficiency.
  - Query engine planner memory spikes (DuckDB, Spark, Trino, Athena).
- **Oversized files (`> 2 GB`):** Reduce parallel read fan-out and increase single-task memory pressure during compaction or sorting.

### Partition Key Selection Rules

| Rule | Good Choice | Anti-Pattern (Avoid!) |
|---|---|---|
| **Cardinality** | Low-to-moderate (`event_date=YYYY-MM-DD`, `event_month=YYYY-MM`, `region`) | High-cardinality (`user_id`, `order_id`, `uuid`, `event_timestamp` to second) -> creates millions of tiny directories/files |
| **Filter Alignment** | Column present in `WHERE` clauses of 80%+ of queries and retention deletes (GDPR/TTL drops) | Partitioning by `_ingested_at` when analysts always filter by `event_date` (forces full scans!) |
| **Partition Size Floor** | Each leaf partition holds at least `>= 128 MB` of compressed Parquet | Partitioning a 500 MB/year dataset by day (`1.3 MB/day` -> 365 tiny partitions; use `event_month` or no partitioning!) |
| **Sort / Clustering Order** | Sort within each Parquet file by frequently filtered high-cardinality keys (`tenant_id, user_id, event_ts`) for min/max row-group pruning | Unsorted random writes that defeat Parquet min/max statistics |

### Compaction Strategy
When micro-batch or streaming ingestion unavoidably lands small files (e.g., every 5 minutes):
1. Land raw micro-batches cleanly into an inbox/raw layer.
2. Run a scheduled **compaction job** (hourly/daily) that reads small files for closed partitions, sorts by clustering key, coalesces into 128–512 MB Zstd Parquet files, and atomically replaces the partition (via Iceberg `rewrite_data_files`, Delta `OPTIMIZE`, or atomic staging swap).

### Minimal Operational Lineage Metadata
Stamp lightweight provenance columns on every ingested record (or file manifest) so incidents, backfills, and audits are traceable without heavy external lineage platforms:

| Column | Purpose |
|---|---|
| `_source_system` | Origin identifier (e.g., `stripe_api_v1`, `orders_oltp_replica`) |
| `_run_id` | Unique execution ID (UUID / orchestrator run ID) linking rows to logs and metrics |
| `_ingested_at` | UTC timestamp when the pipeline loaded the row (processing time) |
| `_source_cursor` | API cursor, file URI, or WAL LSN enabling exact replay/debugging |
| `_payload_hash` | Optional SHA-256 hash of business attributes for fast change detection (skipping no-op updates) |
