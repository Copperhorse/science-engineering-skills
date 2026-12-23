# Ingestion Patterns, API Resilience & Idempotency Reference

Use this guide when choosing ingestion architectures (ETL vs. ELT, batch vs. CDC vs. streaming), implementing cursor-paginated resilient API extractors, or guaranteeing exact-once/idempotent state across PostgreSQL, SQLite, and cloud/local file stores.

---

## 1. ETL vs. ELT vs. EtLT Decision Matrix

| Dimension | Traditional **ETL** | Modern **ELT** | Hybrid **EtLT** (Recommended Default for Sensitive Data) |
|---|---|---|---|
| **Where Transforms Run** | Dedicated Python/Spark/JVM compute before load | Target warehouse / analytical engine (Postgres, DuckDB, Snowflake, BigQuery) | Lightweight pre-load hygiene in extractor + business SQL in warehouse |
| **Raw Data Retention** | Often discarded after transform; re-extraction needed on logic change | Full immutable raw landing layer kept in object storage / raw schema | Scrubbed raw layer kept (PII tokenized/redacted before landing) |
| **Strengths** | Enforces PII scrubbing before landing; handles unstructured/binary data (PDFs, images, protobufs); reduces warehouse storage & egress | Pushdown SQL speed; faster schema iteration; replayable curated layers without re-hitting rate-limited APIs | Combines compliance safety with replayable SQL-driven transformations |
| **Unsuitable When** | Frequent metric/schema changes require re-reading fragile third-party APIs | Legal/security policy prohibits raw PII/PCI in analytical storage | Simple non-sensitive SQL-only tables where pure ELT has zero extra moving parts |

---

## 2. Batch vs. Micro-Batch vs. Streaming (Event-Time & Ponytail Rule)

Apply the **Ponytail Rule**: every real-time streaming stack (Kafka + Flink/Spark Structured Streaming + Schema Registry + dead-letter topics + state checkpoints) introduces 5–10x operational overhead compared to scheduled batch. Do **not** build streaming unless business action requires sub-minute latency.

| Dimension | Scheduled Batch (Hourly / Daily) | Micro-Batch (1–15 min) | True Streaming (Sub-Second / Seconds) |
|---|---|---|---|
| **Typical SLA** | 1 hour – 24 hours | 2 – 15 minutes | `< 10` seconds |
| **Good Use Cases** | BI dashboards, financial close, ML training sets, daily billing, RAG document sync | Near-real-time ops dashboards, inventory sync, fast customer support views | Fraud blocking, live anomaly paging, dynamic pricing, real-time clickstream triggers |
| **Time Semantics** | Windowed by `event_time` partition + lookback buffer | Short `event_time` windows + overlapping lookback merge | Explicit **event-time** vs. **processing-time** separation with **watermarks** |
| **Late-Arriving Data** | Handled via lookback window (e.g., re-query last 24h) + idempotent `MERGE` or partition overwrite | Handled via lookback window + frequent compaction to prevent small files | Handled via **watermark delay** (`max_event_time - allowed_lateness`) + allowed lateness window + side-output/dead-letter for too-late events |
| **Failure Recovery** | Re-run the parameterized date/window job (trivial) | Re-run failed micro-batch window | State checkpoint/savepoint restore + offset rewind + deterministic replay |

### Event-Time vs. Processing-Time Watermarking
- **Event time:** When the event actually occurred at the source (e.g., mobile app click timestamp, payment authorization time). Subject to clock skew and offline-device delays.
- **Processing time:** When the pipeline observed or ingested the record (`_ingested_at`). Monotonic, never late, but causes non-deterministic aggregates across replays.
- **Watermark rule:** In both batch and streaming, **partition and aggregate by event time**, track incremental extraction using **server-set ingestion/modification time (`updated_at`)**, and include a **lookback overlap** (`watermark - lookback_interval`) sized to cover the 99.9th percentile transaction commit / network delay (commonly 5–60 minutes for OLTP transactions, 24–72 hours for mobile/partner feeds).

---

## 3. Incremental Ingestion Patterns & Hard-Delete Handling

| Pattern | Mechanism | Detects `INSERT` | Detects `UPDATE` | Detects Hard `DELETE` | Source Load | Best For |
|---|---|---|---|---|---|---|
| **Full Refresh + Atomic Swap** | Extract entire table to staging, swap with target | Yes | Yes | Yes | High (scales as $O(N)$) | Small reference/lookup tables (`< 100k` rows) |
| **High-Watermark Polling** | `WHERE (updated_at, id) > (:wm_ts - :lookback, :wm_id)` | Yes | Yes (if `updated_at` auto-updates) | **No** (silent data drift!) | Low–Medium (needs composite index) | SaaS APIs, append-only tables, or OLTP tables using soft deletes (`deleted_at`) |
| **Atomic Partition Overwrite** | Recompute entire `event_date=D`, stage, atomically replace partition `D` | Yes | Yes (within recomputed window) | Yes (within recomputed window) | Medium (proportional to partition) | Immutable event logs, daily aggregated facts |
| **Log-Based CDC (Debezium / WAL)** | Tail PostgreSQL `pgoutput` logical replication slot or MySQL binlog | Yes | Yes | **Yes** (emits delete/tombstone op `op='d'`) | Very low (sequential log read; zero query scans) | High-volume OLTP tables with hard deletes or tight freshness SLAs |

### High-Watermark Boundary Pitfalls & Exact SQL Predicate
Never use `WHERE updated_at > :last_watermark`:
1. **Tie loss:** Multiple rows sharing the exact same `updated_at` millisecond at a batch boundary get skipped if only a subset was fetched before a limit.
2. **In-flight transaction gap:** Transaction A starts at `10:00:00.100` (setting `updated_at = 10:00:00.100`) and commits at `10:00:04.000`. Meanwhile, the pipeline runs at `10:00:02.000`, sees Transaction B (`10:00:01.900`), and advances the watermark to `10:00:01.900`. Transaction A is **permanently missed**.

**Fix:** Combine a **composite tie-breaker** + **lookback overlap** + **idempotent upsert**:
```sql
SELECT id, customer_id, status, amount_cents, updated_at
FROM source_orders
WHERE updated_at >= :last_watermark_ts - INTERVAL '15 minutes'
  AND updated_at <  :window_end_ts
ORDER BY updated_at ASC, id ASC;
```
Or, when paginating within a single run without reloading the entire lookback on every page, start the run at `effective_start = last_watermark_ts - lookback`, then advance each page via keyset tuple:
```sql
WHERE (updated_at, id) > (:cursor_ts, :cursor_id)
  AND updated_at < :window_end_ts
ORDER BY updated_at ASC, id ASC
LIMIT :page_size;
```

### Log-Based CDC Operational Guardrails
When deploying Debezium or PostgreSQL logical replication (`wal_level = logical`):
- **Monitor slot lag & WAL disk growth:** A disconnected consumer holds WAL segments on the primary until disk fills and crashes the database. Set PostgreSQL `max_slot_wal_keep_size` and alert on `pg_replication_slots` lag bytes.
- **Heartbeat table:** Configure periodic heartbeat writes on low-traffic databases so the slot's `confirmed_flush_lsn` advances even when tracked tables are idle.
- **Tombstone semantics:** Decide upfront whether downstream tables perform physical deletes or soft deletes (`_is_deleted = true`, `_deleted_at`) so historical queries and ML point-in-time joins remain reproducible.

---

## 4. API Ingestion Engineering

### Cursor (Keyset) Pagination vs. Offset Pagination

Why `OFFSET` / `LIMIT` breaks on live APIs:
- Suppose Page 1 returns rows `[1, 2, 3]` sorted by `updated_at DESC`. Before Page 2 (`OFFSET 3`) executes, a new row `0` is inserted at the top. The list is now `[0, 1, 2, 3, 4, 5]`. `OFFSET 3` returns `[3, 4, 5]` — **row `3` is duplicated**.
- Conversely, if row `2` is deleted between Page 1 and Page 2, the list becomes `[1, 3, 4, 5]`. `OFFSET 3` returns `[5]` — **row `4` is silently skipped forever**.
- Furthermore, database `OFFSET N` scans and discards $N$ rows on every page, degrading latency to $O(N^2)$ across a full extraction.

**Rule:** Always prefer opaque server cursors (`next_cursor` / `Link: rel="next"`) or explicit keyset filters (`after_updated_at` + `after_id`). If a legacy API only exposes `OFFSET`, bound the query with an immutable upper timestamp (`created_before = run_start_ts`) and sort ascending by immutable creation order to minimize drift, then deduplicate in staging.

### Rate Limiting, Timeouts & Exponential Backoff with Full Jitter

1. **Always set explicit timeouts:** Separate connect timeout (e.g., `5s`) and read timeout (e.g., `30s`). Never call `requests.get(url)` or `urllib.request.urlopen(url)` without a timeout (default hangs indefinitely and stalls workers).
2. **Honor `429 Too Many Requests` + `Retry-After`:** Parse `Retry-After` whether it is integer delta-seconds (`"12"`) or an RFC 7231 HTTP-date (`"Wed, 21 Oct 2026 07:28:00 GMT"`).
3. **Client-side token bucket:** For strict quotas (e.g., 10 req/s), pace requests proactively with a token bucket rather than slamming the API into continuous `429` throttling.
4. **Retry classification:**
   - **Retryable:** HTTP `429`, `500`, `502`, `503`, `504`, DNS/connection reset, read timeout.
   - **Non-retryable (fail fast):** HTTP `400`, `401`, `403`, `404`, `409`, `422` (retrying wastes quota and masks bugs/expired tokens).
5. **Full Jitter formula (AWS Architecture Blog):**
   $$\text{sleep} = \text{Uniform}\!\left(0,\; \min\left(\text{cap},\; \text{base} \cdot 2^{\text{attempt}}\right)\right)$$
   Full jitter outperforms plain exponential backoff under concurrent workers by spreading retries evenly and preventing thundering-herd collisions.
6. **Cursor checkpointing:** Persist the resume cursor **only after** the current page is durably written to staging/disk. For very long extractions (hours), checkpoint per $K$ pages so a crash at page 4,500 resumes near page 4,500 instead of page 1.

---

## 5. File Ingestion & Atomic Landing

- **Manifest tracking:** Maintain an `ingested_files` metadata table keyed by `(source_uri, content_etag_or_sha256)` with columns `status ('pending'|'loaded'|'failed')`, `row_count`, `run_id`, and `loaded_at`. Skip files whose URI + hash already have `status = 'loaded'`; re-ingest if the same URI arrives with a *new* hash (corrected upstream delivery).
- **Atomic file landing:** Never write directly to the final target path (`s3://bucket/table/dt=2026-01-15/part-000.parquet` or `/data/landing/orders.parquet`). A mid-write crash leaves a truncated, corrupt Parquet file that downstream readers try to scan.
  - **Local/POSIX:** Write to `.<filename>.<pid>._tmp`, call `flush()` + `os.fsync()`, then `os.replace(tmp, final)` (atomic within the same filesystem).
  - **Object storage (S3/GCS):** Single `PutObject`/multipart upload completes atomically upon finalization; for multi-file partitions, write to a unique staging prefix `_staging/<run_id>/`, validate, then atomically register the new files via table format commit (Iceberg/Delta) or pointer manifest swap.
- **Schema-on-read vs. schema-on-write:**
  - Keep the **raw landing zone** permissive (schema-on-read / raw JSONL or Parquet with stringified/variant extras) so ingestion never drops source history.
  - Enforce **schema-on-write** when promoting from raw/staging into curated analytical tables, routing non-conforming records to quarantine.
- **Compression trade-offs (Parquet):**

| Codec | Compression Ratio | Write Speed | Read/Decompress Speed | Recommended Use |
|---|---|---|---|---|
| **Zstd (level 3)** | High (best balance) | Fast | Very Fast | Default for analytical/lakehouse Parquet storage |
| **Snappy** | Moderate | Very Fast | Fastest | Hot intermediate/shuffle Parquet where CPU is tight |
| **Gzip** | High | Slow | Slow | Legacy interoperability only; avoid for new Parquet |

---

## 6. Idempotency Blueprints by Engine

**Idempotency invariant:** Running pipeline $P(\text{window})$ once, twice, or $N$ times produces the exact same target state $S$: $P(P(S, w), w) = P(S, w)$.

### Pattern A: PostgreSQL 15+ (`MERGE` with Monotonic Guard)
- Bulk-load via `COPY stg_table FROM STDIN (FORMAT csv, HEADER true)` (or `psycopg` `copy`).
- Deduplicate staging via `ROW_NUMBER() OVER (PARTITION BY pk ORDER BY updated_at DESC, tie_breaker DESC) = 1`.
- Guard updates with `WHEN MATCHED AND src.updated_at >= tgt.updated_at` so late-arriving stale replays never regress fresher state.
- Commit staging merge + watermark update in a single `BEGIN ... COMMIT` transaction.

### Pattern B: SQLite 3.40+ (`ON CONFLICT DO UPDATE` + `STRICT` + `WAL`)
- Enable `PRAGMA journal_mode = WAL;` and `PRAGMA busy_timeout = 5000;` for safer read concurrency.
- Define target tables with `STRICT` (SQLite 3.37+) to prevent silent dynamic type coercion (e.g., inserting `"N/A"` into an `INTEGER` column).
- Use `INSERT INTO target (...) SELECT ... FROM ranked WHERE rn = 1 ON CONFLICT(pk) DO UPDATE SET ... WHERE excluded.updated_at >= target.updated_at;` inside an explicit `BEGIN IMMEDIATE ... COMMIT` transaction.

### Pattern C: Lakehouse / Partitioned Parquet (Atomic Partition Overwrite)
- Recompute all rows belonging to `event_date = D` (filtering strictly on `event_date = D`, never mixing dates).
- Write coalesced Parquet files (128–512 MB) into `_staging/run=<run_id>/event_date=D/`.
- Run row-count, null-PK, and schema checks on staging files.
- Commit via Iceberg/Delta `REPLACE WHERE event_date = D` (preferred) or atomic manifest/pointer switch. Never `DELETE` the live partition before the replacement is fully written and validated.
