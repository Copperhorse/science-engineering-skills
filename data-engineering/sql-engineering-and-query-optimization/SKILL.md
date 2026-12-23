---
name: sql-engineering-and-query-optimization
description: Write correct, high-performance SQL and diagnose slow queries on PostgreSQL 15-17 and SQLite 3.40+. Use when reading EXPLAIN (ANALYZE, BUFFERS) or EXPLAIN QUERY PLAN, fixing non-SARGable predicates, designing composite/partial/covering/GIN indexes, writing CTEs, window functions, aggregations, and anti-joins without NULL or fan-out bugs, tuning transactions/locking/WAL, or enforcing parameterized query security. Hand off star-schema/SCD design to data-modeling-and-warehousing and ingestion/CDC orchestration to data-pipeline-engineering.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-engineering
---

# SQL Engineering & Query Optimization

## 1. Purpose & Scope

This skill produces semantically exact, secure, resource-efficient SQL and evidence-driven query optimizations for relational engines—primarily **PostgreSQL 15–17** and **SQLite 3.40+**, while noting dialect divergences where relevant. Every optimization follows a strict discipline: **measure the execution plan first, verify semantic equivalence, and add the smallest index or rewrite that removes the real bottleneck**.

**Explicit skill handoffs:**
- Hand off dimensional modeling, normalization, star/snowflake schemas, and SCD Type 2 design to `data-modeling-and-warehousing`.
- Hand off incremental ingestion, CDC, partitioning orchestration, and backfill pipelines to `data-pipeline-engineering`.
- Hand off formal data contract suites (`dbt` data tests, Pandera, Great Expectations) to `data-quality-and-validation`.
- Hand off Python application refactoring or profiling outside SQL execution to `python-data-science-engineering` or `python-testing-and-performance-profiling`.

## 2. When to Activate

Activate this skill when the user asks to:
- Diagnose or speed up a slow SQL query, report, API endpoint, or batch job using `EXPLAIN (ANALYZE, BUFFERS)` or `EXPLAIN QUERY PLAN`.
- Design, audit, or prune B-tree, composite, covering (`INCLUDE`), partial (`WHERE`), expression, or GIN indexes.
- Write or debug complex analytical SQL: recursive/multi-stage CTEs, window functions (`ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`/`LEAD`, running totals), `FILTER (WHERE ...)`, `GROUPING SETS`/`ROLLUP`, or semi/anti-joins.
- Fix subtle correctness bugs: fan-out join explosions, `NOT IN` returning zero rows due to `NULL`s, `RANGE` vs `ROWS` window-frame peer-tying bugs, or dialect mismatches between PostgreSQL and SQLite.
- Resolve transaction anomalies, deadlocks, lock waits, job-queue contention (`FOR UPDATE SKIP LOCKED`), or SQLite `SQLITE_BUSY` write contention.
- Eliminate SQL injection risks in Python/application database access code.

## 3. Prerequisites & Initial Inspection

Never tune blind or recommend indexes from a query string alone. Inspect the live database metadata first:

```sql
-- PostgreSQL 15-17: engine version, table size, bloat/stats freshness, existing indexes
SELECT version();
SELECT relname, n_live_tup, n_dead_tup, last_analyze, last_autoanalyze
FROM pg_stat_user_tables
WHERE relname IN ('orders', 'order_events');

SELECT indexname, indexdef
FROM pg_indexes
WHERE schemaname = 'public' AND tablename = 'orders';

-- SQLite 3.40+: engine version, journal mode, existing indexes
SELECT sqlite_version();
PRAGMA journal_mode;
PRAGMA index_list('orders');
```

Check row counts, cardinalities, selectivity of filter predicates, current indexes (including unused or redundant ones in `pg_stat_user_indexes`), and active locks (`pg_stat_activity` / `pg_locks`) before proposing schema or query changes.

## 4. Decision-Making Framework

| Problem Pattern | Recommended Choice | Unsuitable When / Pitfall | Alternative & Trade-off |
|---|---|---|---|
| Existence check (`id` in another table) | `EXISTS (...)` / `NOT EXISTS (...)` | `NOT IN (subquery)` silently returns **0 rows** if the subquery emits any `NULL` | `LEFT JOIN ... WHERE r.id IS NULL` (watch duplicate fan-out if right side is non-unique) |
| Many-to-many join before aggregation | Pre-aggregate or deduplicate in a CTE, or use `EXISTS` | Direct `JOIN` multiplies rows (`M x N`) and inflates `SUM`/`COUNT` | `LATERAL` top-1 subquery when only one matching child row is needed |
| Multi-step readable query (PG 12+) | Default CTE (inlined if referenced once and non-volatile) | Planner folds CTE and duplicates expensive computation, or prevents filter pushdown when forced | `WITH x AS MATERIALIZED (...)` to fence once-computed results; `NOT MATERIALIZED` to force pushdown |
| Running total / moving window | Explicit `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` + deterministic tiebreaker in `ORDER BY` | Default frame with `ORDER BY` is `RANGE BETWEEN ...`, which sums all peer ties together | Use `RANGE` only when peer-level aggregation (e.g., same-day totals) is explicitly required |
| Top-N per group | `ROW_NUMBER() OVER (PARTITION BY g ORDER BY metric DESC, id)` inside a CTE + `WHERE rn <= N` | `QUALIFY` fails on PostgreSQL and SQLite (DuckDB/Snowflake/BigQuery only) | `LATERAL (... ORDER BY metric DESC LIMIT N)` on PostgreSQL when backed by `(g, metric DESC)` index |
| Composite B-tree column order | **Equality** columns first, then **Sort/Order** or **Range** (ESR rule) | Putting a range column before an equality column breaks index matching on the equality column | If range selectivity is huge and sort is small, test `(eq, range)` vs `(eq, sort)` with `EXPLAIN (ANALYZE, BUFFERS)` |
| High-read selective subset (e.g., `status = 'pending'`) | Partial index (`WHERE status = 'pending'`) + `INCLUDE (payload_cols)` | Query omits the exact `WHERE` predicate so the planner cannot use the partial index | Full composite index if queries filter across all statuses (higher write amplification & size) |
| Concurrent worker queue in PG | `SELECT ... FOR UPDATE SKIP LOCKED LIMIT N` | Standard `FOR UPDATE` blocks concurrent workers on the same rows | Advisory locks or dedicated broker only if queue throughput exceeds DB I/O |
| Concurrent readers + writer in SQLite | `PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=5000`, `BEGIN IMMEDIATE` for writes | High multi-writer concurrency (>1 writer at a time still serializes in SQLite) | Migrate write-heavy concurrent workloads to PostgreSQL |

For full execution-plan diagnostics, composite index trade-offs, and SARGability rewrites, open [references/execution-plans-and-indexing.md](references/execution-plans-and-indexing.md). For join/CTE/window semantics and PostgreSQL-vs-SQLite dialect rules, open [references/analytical-sql-and-dialects.md](references/analytical-sql-and-dialects.md).

## 5. Step-by-Step Optimization Workflow

1. **Capture baseline safely:** Run `EXPLAIN (ANALYZE, BUFFERS)` (PostgreSQL) or `EXPLAIN QUERY PLAN` + timing (SQLite). Wrap any `INSERT`/`UPDATE`/`DELETE` plan check in `BEGIN; EXPLAIN (ANALYZE, BUFFERS) ...; ROLLBACK;`.
2. **Audit correctness first:** Check for `NOT IN` with nullable columns, accidental many-to-many fan-out, `COUNT(*)` vs `COUNT(col)` NULL semantics, implicit `RANGE` window peer ties, and missing deterministic tiebreakers in `ORDER BY` / `LIMIT`.
3. **Inspect planner accuracy:** Compare estimated vs actual rows in `EXPLAIN ANALYZE`. Misestimates > 10x indicate stale statistics (`ANALYZE table;`), correlated columns needing `CREATE STATISTICS`, or non-SARGable expressions hiding column distributions.
4. **Eliminate non-SARGable predicates & unnecessary work:** Rewrite functions on indexed columns (`DATE(ts)`, `LOWER(email)`, `col + 1 > 10`) into indexable range predicates or expression indexes. Drop unused columns (`SELECT *`) and redundant joins/sorts.
5. **Apply minimal indexing:** Check whether existing indexes already cover the leftmost prefix. Add only the narrowest composite, partial, covering (`INCLUDE`), or GIN index justified by measured buffer reads—using `CREATE INDEX CONCURRENTLY` in production PostgreSQL.
6. **Verify equivalence & benchmark:** Prove row-level equivalence against the original (when semantics were intended to match) and compare execution time, `shared hit`/`read` buffers, `temp written` blocks, and write overhead.

## 6. Technical Implementation

### Analytical Query: Anti-Join, Deduplicated Semi-Join, SARGable Range, Explicit Window Frame

```sql
-- PostgreSQL 15-17 (also valid in SQLite 3.40+ with ISO-8601 text timestamps)
WITH delivered_paid_orders AS NOT MATERIALIZED (
    SELECT
        o.order_id,
        o.customer_id,
        o.created_at,
        o.amount_cents
    FROM orders AS o
    WHERE o.status = 'paid'
      AND o.created_at >= TIMESTAMPTZ '2026-03-01 00:00:00+00'
      AND o.created_at <  TIMESTAMPTZ '2026-04-01 00:00:00+00'
      AND NOT EXISTS (
          SELECT 1
          FROM blocked_customers AS b
          WHERE b.customer_id = o.customer_id
      )
      AND EXISTS (
          SELECT 1
          FROM order_events AS e
          WHERE e.order_id = o.order_id
            AND e.event_type = 'delivered'
      )
)
SELECT
    customer_id,
    order_id,
    created_at,
    amount_cents,
    SUM(amount_cents) OVER (
        PARTITION BY customer_id
        ORDER BY created_at, order_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_cents,
    COUNT(*) FILTER (WHERE amount_cents >= 5000) OVER (
        PARTITION BY customer_id
    ) AS high_value_orders
FROM delivered_paid_orders
ORDER BY customer_id, created_at, order_id;
```

### Production Indexing & Concurrency Patterns (PostgreSQL 15–17)

```sql
-- Partial covering B-tree index: equality -> range, includes payload for Index Only Scan
CREATE INDEX CONCURRENTLY idx_orders_paid_created_cover
    ON orders (created_at, customer_id)
    INCLUDE (order_id, amount_cents)
    WHERE status = 'paid';

-- Expression index for case-insensitive email lookups
CREATE INDEX CONCURRENTLY idx_customers_lower_email
    ON customers (lower(email));

-- GIN index for JSONB containment queries (@>)
CREATE INDEX CONCURRENTLY idx_events_payload_gin
    ON order_events USING gin (payload jsonb_path_ops);

-- Non-blocking worker claim with lock & statement safety timeouts
BEGIN;
SET LOCAL lock_timeout = '2s';
SET LOCAL statement_timeout = '10s';
WITH next_job AS (
    SELECT job_id
    FROM job_queue
    WHERE status = 'queued' AND run_after <= now()
    ORDER BY run_after, job_id
    FOR UPDATE SKIP LOCKED
    LIMIT 10
)
UPDATE job_queue AS q
SET status = 'running', claimed_at = now()
FROM next_job
WHERE q.job_id = next_job.job_id
RETURNING q.job_id, q.payload;
COMMIT;
```

### Parameterized Execution & Safe Dynamic Identifiers (Python `psycopg` v3 / `sqlite3`)

```python
import psycopg
from psycopg import sql

ALLOWED_SORT_COLS = {"created_at", "amount_cents", "order_id"}

def fetch_customer_orders(
    conn: psycopg.Connection,
    customer_id: int,
    since_iso: str,
    sort_col: str = "created_at",
) -> list[tuple]:
    if sort_col not in ALLOWED_SORT_COLS:
        raise ValueError(f"Unsupported sort column: {sort_col}")
    query = sql.SQL(
        "SELECT order_id, created_at, amount_cents "
        "FROM orders "
        "WHERE customer_id = %s AND created_at >= %s "
        "ORDER BY {sort} DESC, order_id DESC LIMIT 50"
    ).format(sort=sql.Identifier(sort_col))
    with conn.cursor() as cur:
        cur.execute(query, (customer_id, since_iso))
        return cur.fetchall()
```

For an end-to-end executable walkthrough diagnosing a slow, buggy query in SQLite and PostgreSQL, open [examples/query-optimization-case-study.md](examples/query-optimization-case-study.md).

## 7. Validation & Quality Assurance

- **Semantic equivalence check:** Compare refactored vs original results on representative data using symmetric set difference (`(old EXCEPT ALL new) UNION ALL (new EXCEPT ALL old)`) plus row count and aggregate checksums (`SUM`, `MIN`, `MAX`). When fixing a bug (e.g., `NOT IN` NULL trap or fan-out), explicitly document why row counts *should* differ and verify against ground-truth counts.
- **Edge-case test suite:** Test empty inputs, `NULL` values in join/subquery/aggregation keys, duplicate sort keys (verifying `ROWS` vs `RANGE` and deterministic tiebreakers), timezone boundaries, and SQLite `STRICT` type enforcement.
- **Plan & I/O verification:** Confirm in `EXPLAIN (ANALYZE, BUFFERS)` that sequential scans on large tables are replaced by targeted Index / Index Only / Bitmap scans, `Rows Removed by Filter` drops sharply, `Heap Fetches` is low on covering indexes (after `VACUUM`), and `temp written` is zero or bounded.

## 8. Failure Modes & Troubleshooting

- **`NOT IN` returns 0 rows unexpectedly:** Any single `NULL` in the subquery makes `x <> NULL` evaluate to `UNKNOWN`, filtering every row. Replace with `NOT EXISTS (...)`.
- **Inflated totals after adding a `JOIN`:** A 1-to-many or many-to-many join fans out parent rows before `SUM()`/`COUNT()`. Pre-aggregate the child table in a CTE or switch to `EXISTS`.
- **Running totals jump identically on tied dates:** Omitting the frame clause defaults to `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`, combining all rows with the same `ORDER BY` value. Specify `ROWS BETWEEN ...` and add a unique tiebreaker (e.g., `order_id`).
- **Nested Loop catastrophe (minutes instead of ms):** Caused by severe planner row misestimates (`rows=1` estimated, `actual rows=500000`). Run `ANALYZE`, check correlated predicates (`CREATE STATISTICS`), or remove functions wrapping indexed columns.
- **PostgreSQL 12+ CTE surprise:** Single-use CTEs are inlined automatically; volatile functions or multi-reference CTEs materialize. Use explicit `MATERIALIZED` or `NOT MATERIALIZED` when plan inspection proves the default hurts.
- **Deadlocks (`40P01`) or serialization failures (`40001`):** Enforce consistent lock acquisition order across transactions, keep transactions short (never hold locks during network/HTTP calls), and implement bounded retry loops for `SERIALIZABLE`/`REPEATABLE READ` conflicts.
- **SQLite `database is locked` (`SQLITE_BUSY`):** Enable `PRAGMA journal_mode=WAL;`, set `PRAGMA busy_timeout=5000;`, and start write transactions with `BEGIN IMMEDIATE` to prevent deferred read-to-write upgrade deadlocks.

## 9. Performance & Resource Optimization

- **Read buffers, not just wall time:** Warm cache runs hide I/O regressions. Optimize for total `shared hit + shared read` buffer touches first; fewer blocks touched scales reliably under concurrency.
- **Avoid temp disk spills:** When `EXPLAIN (ANALYZE, BUFFERS)` shows `Sort Method: external merge Disk` or `Batches: >1` in Hash Join/Aggregate, narrow selected columns, push filters earlier, or raise `work_mem` scoped to the session/query (`SET LOCAL work_mem = '64MB'`), never blindly cluster-wide.
- **Control index write amplification & bloat:** Every extra B-tree or GIN index slows `INSERT`/`UPDATE`/`DELETE`, bloats WAL, and blocks PostgreSQL HOT (Heap-Only Tuple) updates when indexed columns change. Never index every column; prune unused indexes (`idx_scan = 0` in `pg_stat_user_indexes`) and keep narrow composite/partial indexes.
- **Replace deep `OFFSET` pagination:** `OFFSET 100000 LIMIT 50` scans and discards 100,000 rows. Use keyset (seek) pagination: `WHERE (created_at, order_id) < ($1, $2) ORDER BY created_at DESC, order_id DESC LIMIT 50`.
- **Batch large DML:** Chunk bulk updates/deletes (e.g., 5k–50k rows per transaction) to avoid long locks, WAL spikes, and vacuum starvation.

## 10. Security, Privacy & Responsible Engineering

- **Zero string interpolation in SQL:** Always pass user-supplied values as bind parameters (`%s` in `psycopg`, `?` or `:name` in `sqlite3`, `$1` in PostgreSQL prepared statements). Never use Python f-strings, `%` formatting, or `+` concatenation for query values.
- **Allowlist dynamic identifiers:** Bind parameters cannot parameterize table names, column names, or sort directions. Validate them strictly against an explicit allowlist and quote via `psycopg.sql.Identifier`.
- **Least privilege & guardrails:** Separate read-only analytical roles from application write roles; avoid superuser connections in apps; enforce `statement_timeout` and `lock_timeout` to prevent accidental DoS from runaway queries.
- **Protect PII in diagnostics:** Redact emails, tokens, and customer records before sharing `EXPLAIN` parameters, slow-query logs (`pg_stat_statements`), or reproduction scripts.

## 11. Output Expectations

Every SQL authoring or optimization deliverable must include:
1. **Diagnosis / Root Cause:** Specific plan nodes, row misestimates, buffer counts, or semantic defects observed (separating measured evidence from hypotheses).
2. **Verified SQL & Minimal DDL:** Dialect-tagged, parameterized SQL plus any required indexes (using `CREATE INDEX CONCURRENTLY` for PostgreSQL production tables) with a brief write-overhead/bloat rationale.
3. **Before vs. After Evidence:** Execution plan changes, buffer/scan reductions, and semantic equivalence verification (or explicit explanation of bug-fix row differences).
4. **Operational & Safety Notes:** Lock impact, `ANALYZE`/`VACUUM` requirements, dialect caveats, and rollback or index-drop commands.

## 12. References

**Local bundled guides (open on demand):**
- [references/execution-plans-and-indexing.md](references/execution-plans-and-indexing.md) — Open when interpreting PostgreSQL `EXPLAIN (ANALYZE, BUFFERS)` or SQLite `EXPLAIN QUERY PLAN`, designing composite/partial/covering/GIN indexes, rewriting non-SARGable predicates, or tuning locks/concurrency.
- [references/analytical-sql-and-dialects.md](references/analytical-sql-and-dialects.md) — Open when writing or debugging complex joins, anti-joins (`NOT IN` NULL trap), recursive/materialized CTEs, window frames (`ROWS` vs `RANGE`), `FILTER`/`GROUPING SETS`, or porting queries between PostgreSQL 15–17 and SQLite 3.40+.
- [examples/query-optimization-case-study.md](examples/query-optimization-case-study.md) — Open when you want a complete executable SQLite + PostgreSQL optimization walkthrough demonstrating plan reading, fan-out removal, NULL-safe anti-joins, SARGable range rewrites, and `ROWS` frame correction.

**Official documentation:**
- PostgreSQL Current Documentation (Planner, `EXPLAIN`, Indexes, Window Functions, Concurrency): https://www.postgresql.org/docs/current/
- PostgreSQL `USING EXPLAIN`: https://www.postgresql.org/docs/current/using-explain.html
- PostgreSQL Index Types & Multi-Column Indexes: https://www.postgresql.org/docs/current/indexes.html
- SQLite Query Planner & `EXPLAIN QUERY PLAN`: https://www.sqlite.org/eqp.html
- SQLite Write-Ahead Logging (WAL) & `STRICT` Tables: https://www.sqlite.org/wal.html and https://www.sqlite.org/stricttables.html
