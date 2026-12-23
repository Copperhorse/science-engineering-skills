# Execution Plans, Indexing Strategy, SARGability & Concurrency Reference

This reference provides deep diagnostic rules for reading PostgreSQL 15–17 `EXPLAIN (ANALYZE, BUFFERS)` and SQLite 3.40+ `EXPLAIN QUERY PLAN`, designing minimal high-leverage indexes, rewriting non-SARGable predicates, and managing transactions and locking safely.

---

## 1. Reading PostgreSQL `EXPLAIN (ANALYZE, BUFFERS)`

Always run `EXPLAIN (ANALYZE, BUFFERS)` rather than bare `EXPLAIN`. Bare `EXPLAIN` shows only planner estimates; `ANALYZE` executes the query and reports actual row counts and timings; `BUFFERS` reveals real I/O (`shared hit`, `shared read`, `temp written`).

> **DML Safety:** `EXPLAIN ANALYZE` actually executes `INSERT`, `UPDATE`, `DELETE`, and `MERGE`. Always wrap write plans in a transaction and roll back:
> ```sql
> BEGIN;
> EXPLAIN (ANALYZE, BUFFERS) DELETE FROM orders WHERE created_at < '2020-01-01';
> ROLLBACK;
> ```

### 1.1 Scan Nodes

| Node | How It Works | Good Signal | Red Flag / Action |
|---|---|---|---|
| **Seq Scan** | Reads entire table heap sequentially | Small tables (< a few thousand rows) or queries reading >15–25% of pages | Large table with high `Rows Removed by Filter` -> missing index or non-SARGable predicate |
| **Index Scan** | Traverses B-tree, then fetches matching heap pages randomly | Selective lookup returning a small fraction of rows | High `shared read` / random I/O on wide ranges -> consider covering index or clustering/rethinking predicate |
| **Index Only Scan** | Satisfies query entirely from index leaves without touching heap | `Heap Fetches: 0` (or very low) | High `Heap Fetches` -> table visibility map is stale; run `VACUUM` / tune autovacuum |
| **Bitmap Index Scan + Bitmap Heap Scan** | Builds page/tuple bitmap from one or more indexes, then reads heap pages sequentially | Medium selectivity (1–15% of rows) or combining two indexes (`BitmapAnd` / `BitmapOr`) | `lossy` blocks (`Heap Blocks: exact=... lossy=...`) means `work_mem` overflowed and PostgreSQL had to recheck rows |

### 1.2 Join Algorithms

| Join Node | Complexity & Mechanism | Best Fit | Common Failure Mode |
|---|---|---|---|
| **Nested Loop** | For each outer row, probes inner side (ideally via index) | Small outer input + indexed inner join key | Outer row estimate is `1` but actual is `100,000` (`loops=100000`) -> catastrophic slowdown. Fix stats (`ANALYZE`, `CREATE STATISTICS`) or index inner key |
| **Hash Join** | Builds in-memory hash table on smaller side, probes with larger side | Medium/large equi-joins without useful sort order | `Batches: > 1` with `temp written` -> hash spilled to disk; filter earlier or raise session `work_mem` |
| **Merge Join** | Walks two inputs already sorted on the join key | Large sorted streams (from B-tree indexes or upstream sort) | Expensive explicit `Sort` node spilling to disk (`external merge Disk`) before merge |

### 1.3 Key Plan Metrics to Audit Every Time

1. **Row Estimate Accuracy (`rows=EST` vs `actual rows=ACT`):**
   - Multiply `actual rows * loops` to get total rows processed by a node.
   - Ratios > 10x cause wrong join algorithms and under-allocated hash tables. Run `ANALYZE table;`; for correlated columns (e.g., `country` + `city`), create extended statistics:
     ```sql
     CREATE STATISTICS st_orders_region_status (dependencies, ndistinct, mcv)
         ON region, status FROM orders;
     ANALYZE orders;
     ```
2. **Filter Waste (`Rows Removed by Filter`):**
   - High `Rows Removed by Filter` inside an `Index Scan` means the index matched too broadly and PostgreSQL fetched heap pages only to discard them. Add the filtered column to the composite index or use a partial index.
3. **Buffer Accounting (`Buffers: shared hit=H read=R dirtied=D written=W`):**
   - `shared hit`: 8 KB pages served from PostgreSQL shared buffers (RAM).
   - `shared read`: 8 KB pages requested from OS page cache / disk.
   - `temp read / temp written`: Spill-to-disk I/O from sorts, hash joins, hash aggregates, or materialized CTEs.
   - **Rule of thumb:** Total blocks touched (`hit + read`) is the most stable optimization KPI across cold vs warm caches.
4. **Sort Spills:**
   - `Sort Method: quicksort Memory: 42kB` or `top-N heapsort` = healthy.
   - `Sort Method: external merge Disk: 184320kB` = spilling to disk. Narrow `SELECT` columns, push `WHERE` earlier, add an index matching `ORDER BY`, or raise `SET LOCAL work_mem = '64MB'` if RAM permits.

---

## 2. Reading SQLite `EXPLAIN QUERY PLAN`

SQLite's `EXPLAIN QUERY PLAN <sql>` prints a compact tree without executing the query.

| Output Phrase | Meaning | Assessment |
|---|---|---|
| `SCAN table` | Full table scan | Acceptable only on tiny tables or full-table aggregates; otherwise add index |
| `SEARCH table USING INTEGER PRIMARY KEY (rowid=?)` | Direct B-tree lookup by primary key | Optimal point lookup |
| `SEARCH table USING INDEX idx (a=? AND b>?)` | B-tree index lookup + table row fetch | Good; check if all selective predicates are in the index prefix |
| `SEARCH table USING COVERING INDEX idx (...)` | Satisfied purely from the index B-tree | Optimal; zero table page lookups |
| `USE TEMP B-TREE FOR ORDER BY / GROUP BY / DISTINCT` | Materializes and sorts in temp space | Eliminate on large result sets by aligning index column order with `ORDER BY` / `GROUP BY` |
| `LIST SUBQUERY` / `CORRELATED SCALAR SUBQUERY` | Subquery evaluation strategy | Ensure correlated subqueries hit an index on the inner table; beware `NOT IN` NULL trap |
| `AUTOMATIC COVERING INDEX` | SQLite built a transient index on the fly for this query | Clear signal that a permanent index is missing |

Always run `ANALYZE;` in SQLite after loading representative data so `sqlite_stat1` records index selectivity.

---

## 3. Indexing Strategy & Trade-offs

### 3.1 B-Tree Leftmost-Prefix Rule & Composite Column Ordering

A B-tree index on `(a, b, c)` is sorted lexicographically by `a`, then `b` within equal `a`, then `c` within equal `(a, b)`.
- **Usable directly for:** `(a)`, `(a, b)`, `(a, b, c)`, `(a = ? AND b > ?)`, `(a = ? ORDER BY b)`.
- **Not usable efficiently for:** `(b)` alone, `(c)` alone, or `(b, c)` without `a` (except via slower index skip/full scan when tiny).
- **Redundancy rule:** An index on `(a, b)` makes a separate single-column index on `(a)` redundant (unless `(a)` is a much narrower covering/unique constraint with heavy lookups).

**Composite Ordering Rule (ESR: Equality -> Sort/Order -> Range, with nuance):**
1. **Equality (`=`, `IN` with few values) columns first:** Narrow the B-tree slice to an exact prefix. Order among multiple equality columns rarely changes lookup cost, though placing columns shared by other queries first maximizes index reuse.
2. **Sort (`ORDER BY`) vs Range (`>`, `<`, `BETWEEN`) column next:**
   - **Range before Sort (`(eq, range, sort)`):** Minimizes scanned index entries when the range is highly selective, then sorts a small surviving set in memory.
   - **Sort before Range (`(eq, sort, range)`):** Avoids sorting altogether and enables early-exit `LIMIT N` when the range is broad and `LIMIT` is small.
   - **Always test both** with `EXPLAIN (ANALYZE, BUFFERS)` when a query has both a range predicate and an `ORDER BY ... LIMIT`.
3. **Never put two range predicates expecting both to seek:** In `(created_at, amount_cents)`, `WHERE created_at >= ... AND amount_cents > ...` seeks on `created_at` and filters `amount_cents` across all matched entries.

### 3.2 Specialized Index Types

| Index Form | PostgreSQL Syntax | SQLite Support | Best Use Case | Trade-offs |
|---|---|---|---|---|
| **Covering (`INCLUDE`)** | `CREATE INDEX ... ON t (a, b) INCLUDE (c, d);` | Put `c, d` as trailing key columns (SQLite has no `INCLUDE` keyword) | Turns `Index Scan` into `Index Only Scan` without sorting/uniqueness overhead on payload columns | Larger index size; prevents HOT updates in PG if `c` or `d` is updated |
| **Partial (`WHERE`)** | `CREATE INDEX ... ON orders (created_at) WHERE status = 'pending';` | Supported (`WHERE` clause on `CREATE INDEX`) | Queries targeting a hot small subset (active jobs, unpaid invoices, non-null tokens) | Query `WHERE` must logically imply the index predicate; tiny storage & minimal write cost |
| **Expression** | `CREATE INDEX ... ON users (lower(email));` | Supported (SQLite 3.9+) | Case-insensitive equality, JSON field extraction (`(payload->>'type')`) | Query expression must match index expression verbatim; computed on every write |
| **GIN** | `CREATE INDEX ... ON docs USING gin (payload jsonb_path_ops);` or `USING gin (search_tsv);` | Use FTS5 virtual tables (`CREATE VIRTUAL TABLE ... USING fts5(...)`) instead | JSONB `@>` containment, array `@>`/`&&`, full-text search (`@@`) | Slow writes & larger WAL; `jsonb_path_ops` is much smaller/faster than default `jsonb_ops` if you only need `@>` |
| **BRIN** | `CREATE INDEX ... ON logs USING brin (created_at);` | Not available | Huge append-only time-series tables (100M+ rows) physically correlated with timestamp | Tiny size (KB vs GB), useless if rows are not physically ordered on disk |

### 3.3 Write Amplification, HOT Updates & Bloat

- Every index adds random B-tree page splits, WAL bytes, and vacuum work to `INSERT`/`UPDATE`/`DELETE`.
- **PostgreSQL HOT (Heap-Only Tuple) Updates:** When an `UPDATE` modifies **only unindexed columns** and free space exists on the same heap page, PostgreSQL skips updating *all* indexes. Indexing frequently mutated columns (`updated_at`, `login_count`, `status` via full index) destroys HOT updates and accelerates bloat.
- **Zero-downtime index builds (PostgreSQL):** Standard `CREATE INDEX` acquires `SHARE` lock, blocking all writes. Always use `CREATE INDEX CONCURRENTLY` (and `DROP INDEX CONCURRENTLY`) in production. Note: cannot run inside a `BEGIN ... COMMIT` block; if it fails, drop the `INVALID` index before retrying.
- **Audit unused indexes (PostgreSQL):**
  ```sql
  SELECT s.relname AS table_name, s.indexrelname AS index_name,
         s.idx_scan, pg_size_pretty(pg_relation_size(s.indexrelid)) AS size
  FROM pg_stat_user_indexes s
  JOIN pg_index i ON i.indexrelid = s.indexrelid
  WHERE s.idx_scan = 0 AND NOT i.indisunique AND NOT i.indisprimary
  ORDER BY pg_relation_size(s.indexrelid) DESC;
  ```

---

## 4. SARGability Rewrite Table

A predicate is **SARGable** (Search ARGument-able) when the optimizer can translate it into B-tree range bounds on an indexed column. Wrapping an indexed column in a function, arithmetic, leading wildcard, or type cast forces a full scan (unless a matching expression or trigram index exists).

| Anti-Pattern (Non-SARGable) | Why Index Fails | SARGable Rewrite / Fix |
|---|---|---|
| `WHERE DATE(created_at) = '2026-03-15'` | Function applied to column | `WHERE created_at >= '2026-03-15 00:00:00+00' AND created_at < '2026-03-16 00:00:00+00'` |
| `WHERE EXTRACT(YEAR FROM created_at) = 2026` | Function hides timestamp bounds | `WHERE created_at >= '2026-01-01' AND created_at < '2027-01-01'` |
| `WHERE LOWER(email) = 'a@b.com'` | Function breaks B-tree lookup on `email` | Create expression index `ON users (lower(email))` (or store normalized lowercase email with `CHECK (email = lower(email))`) |
| `WHERE amount_cents * 1.1 > 5000` | Arithmetic on column | `WHERE amount_cents > 5000 / 1.1` (move math to constant side) |
| `WHERE COALESCE(status, 'open') = 'open'` | Function wraps nullable column | `WHERE status = 'open' OR status IS NULL` (or make `status NOT NULL DEFAULT 'open'`) |
| `WHERE name LIKE '%widget%'` | Leading `%` disables B-tree prefix search | PostgreSQL: `pg_trgm` GIN/GiST index (`gin_trgm_ops`) or FTS `tsvector`; SQLite: FTS5 |
| `WHERE name LIKE 'wid%'` (PG non-C locale) | Standard B-tree under locale collation may not support `LIKE` prefix | Create index with `text_pattern_ops`: `ON items (name text_pattern_ops)` |
| `WHERE user_id = '12345'` (int vs text mismatch) | Implicit cast on column (`text_col = 12345` casts column to int!) | Match parameter type strictly to column type (`WHERE text_col = '12345'`, `WHERE int_col = 12345`) |
| `WHERE a = 1 OR b = 2` (two separate indexes) | Can degrade to Seq Scan or expensive BitmapOr | Keep if BitmapOr is fast; otherwise rewrite selective branches with `UNION ALL` (deduplicating overlap via `AND (a <> 1 OR a IS NULL)`) |

---

## 5. Transactions, Isolation Levels & Concurrency

### 5.1 Isolation Levels (PostgreSQL)

| Isolation Level | Prevented Anomalies | Can Still Occur | Operational Guidance |
|---|---|---|---|
| `READ COMMITTED` *(PG default)* | Dirty reads | Non-repeatable reads, phantom reads, write skew | Default for OLTP; each statement sees latest committed snapshot |
| `REPEATABLE READ` | Dirty, non-repeatable, phantom reads (PG snapshot isolation) | Write skew across two rows | Use for consistent multi-statement read reports/exports; handle `SQLSTATE 40001` on concurrent write conflicts |
| `SERIALIZABLE` | All anomalies including write skew (SSI) | Serialization aborts under contention | Use for strict financial/inventory invariants; **mandatory retry loop on `SQLSTATE 40001`** |

### 5.2 Deadlocks, Timeouts & Queue Contention

- **Prevent deadlocks (`40P01`):** Always lock multiple rows/tables in a deterministic order (e.g., `ORDER BY account_id` before `SELECT ... FOR UPDATE`).
- **Protect latency with timeouts:** Set `lock_timeout` (e.g., `'2s'`) before DDL migrations or `FOR UPDATE` so a blocked session fails fast instead of piling up a lock queue behind `ACCESS EXCLUSIVE` locks.
- **Worker queues (`SKIP LOCKED`):** Always use `FOR UPDATE SKIP LOCKED` so concurrent workers claim disjoint rows without blocking each other.

### 5.3 SQLite Concurrency & WAL Tuning

SQLite allows **many concurrent readers + one writer** in WAL mode, versus blocking readers during writes in legacy rollback-journal mode.

```sql
PRAGMA journal_mode = WAL;        -- persistent per database file
PRAGMA synchronous = NORMAL;      -- safe with WAL; avoids fsync per commit
PRAGMA busy_timeout = 5000;       -- wait up to 5s before raising SQLITE_BUSY
PRAGMA foreign_keys = ON;         -- per-connection! OFF by default in SQLite
PRAGMA temp_store = MEMORY;       -- keep temp B-trees in RAM when small
```

- **Start write transactions with `BEGIN IMMEDIATE`:** Default `BEGIN DEFERRED` acquires a shared read lock first and later attempts to upgrade to a write lock—if two connections do this concurrently, SQLite immediately returns `SQLITE_BUSY` **without waiting for `busy_timeout`**. `BEGIN IMMEDIATE` acquires the write reservation upfront and honors `busy_timeout`.
- **Keep write transactions short:** Batch bulk inserts into chunks (e.g., 1,000–10,000 rows per transaction) rather than autocommitting row-by-row or holding a single multi-minute write lock.
