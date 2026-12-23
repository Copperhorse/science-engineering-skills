# Analytical SQL Semantics & PostgreSQL vs. SQLite Dialect Reference

This reference covers high-risk SQL correctness pitfalls (joins, NULL three-valued logic, fan-out explosions, CTE materialization fences, window frame `ROWS` vs `RANGE`, aggregations) and exact dialect differences between **PostgreSQL 15–17** and **SQLite 3.40+**.

---

## 1. Relational Joins, Anti-Joins & The `NOT IN` NULL Trap

### 1.1 Join Types & Cardinality Hygiene

| Pattern | Result Grain | Key Pitfall | Safe Practice |
|---|---|---|---|
| `INNER JOIN` | Only matching pairs (`M x N` if non-unique) | Silent row multiplication when joining two 1-to-many children of the same parent | Verify uniqueness of join key on at least one side; pre-aggregate child tables before joining |
| `LEFT JOIN` | All left rows + matched right rows | Putting a predicate on the **right table** in `WHERE` (e.g., `WHERE r.status = 'active'`) silently converts `LEFT JOIN` into `INNER JOIN`! | Put right-table filter predicates in the `ON` clause (`LEFT JOIN r ON r.id = l.id AND r.status = 'active'`) |
| Semi-Join (`EXISTS`) | Left rows with >= 1 match (never duplicates left rows) | Using `INNER JOIN` + `SELECT DISTINCT` wastes work building duplicates only to deduplicate | Prefer `EXISTS (SELECT 1 FROM r WHERE r.id = l.id ...)` |
| Anti-Join (`NOT EXISTS`) | Left rows with 0 matches | Using `NOT IN (subquery)` when the subquery column can be `NULL` | Always prefer `NOT EXISTS` over `NOT IN` for subqueries |

### 1.2 Why `NOT IN` Silently Returns 0 Rows on `NULL`

SQL uses **three-valued logic** (`TRUE`, `FALSE`, `UNKNOWN`). The predicate:
```sql
WHERE customer_id NOT IN (SELECT customer_id FROM blocked_customers)
```
is semantically equivalent to:
```sql
WHERE customer_id <> 1 AND customer_id <> 2 AND customer_id <> NULL
```
Because `customer_id <> NULL` evaluates to `UNKNOWN`, the entire `AND` expression evaluates to `UNKNOWN` (never `TRUE`) for **every single row** in the outer table—so the query silently returns **0 rows**!

**Correct anti-join (NULL-safe and index-friendly):**
```sql
SELECT o.order_id, o.customer_id
FROM orders AS o
WHERE NOT EXISTS (
    SELECT 1
    FROM blocked_customers AS b
    WHERE b.customer_id = o.customer_id
);
```
- If `b.customer_id` is `NULL`, `b.customer_id = o.customer_id` is `UNKNOWN` (not a match), so `NOT EXISTS` correctly evaluates to `TRUE`.
- Both PostgreSQL (`Hash Anti Join` / `Merge Anti Join` / `Nested Loop Anti Join`) and SQLite optimize `NOT EXISTS` cleanly with indexes.

### 1.3 Preventing Fan-Out Join Explosions

Joining `orders` to both `order_items` (1:N) and `order_payments` (1:M) creates `N x M` rows per order, inflating `SUM(item_price)` by `M` and `SUM(payment_amount)` by `N`.

**Correct pattern: aggregate each child to the parent grain in CTEs first:**
```sql
WITH item_totals AS (
    SELECT order_id, SUM(line_total_cents) AS items_cents
    FROM order_items
    GROUP BY order_id
),
payment_totals AS (
    SELECT order_id, SUM(paid_cents) AS paid_cents
    FROM order_payments
    GROUP BY order_id
)
SELECT
    o.order_id,
    COALESCE(i.items_cents, 0) AS items_cents,
    COALESCE(p.paid_cents, 0)  AS paid_cents
FROM orders AS o
LEFT JOIN item_totals AS i ON i.order_id = o.order_id
LEFT JOIN payment_totals AS p ON p.order_id = o.order_id;
```

---

## 2. CTE Semantics: Inlining, Materialization & Recursion

### 2.1 PostgreSQL 12+ CTE Optimization Rules

Prior to PostgreSQL 12, every `WITH` CTE was an unconditional **optimization fence** (always materialized). In **PostgreSQL 12–17**:
- **Single-reference, non-side-effecting CTEs** are **inlined** by default (outer `WHERE` predicates push down into the CTE and can use indexes).
- **Multi-reference CTEs** (referenced 2+ times) or CTEs containing data-modifying statements (`INSERT`/`UPDATE`/`DELETE ... RETURNING`) are **materialized** by default.
- Override explicitly only when `EXPLAIN (ANALYZE, BUFFERS)` proves the default is suboptimal:
  - `WITH cte AS MATERIALIZED (...)`: compute once (e.g., expensive function, volatile call, or preventing bad join-order folding).
  - `WITH cte AS NOT MATERIALIZED (...)`: force inlining even when referenced twice, if pushing distinct outer filters down beats computing a huge unindexed temp result.
- **SQLite 3.35+** also supports `AS MATERIALIZED` and `AS NOT MATERIALIZED` hints on CTEs.

### 2.2 Recursive CTEs with Cycle & Depth Protection

Always guard recursive traversals (org charts, BOM graphs, DAGs) against cycles and runaway depth:

```sql
-- PostgreSQL 14+ native CYCLE clause + depth cap
WITH RECURSIVE graph_walk AS (
    SELECT node_id, parent_id, 0 AS depth
    FROM nodes
    WHERE node_id = 1
    UNION ALL
    SELECT n.node_id, n.parent_id, g.depth + 1
    FROM nodes AS n
    JOIN graph_walk AS g ON n.parent_id = g.node_id
    WHERE g.depth < 20
) CYCLE node_id SET is_cycle USING path
SELECT node_id, parent_id, depth
FROM graph_walk
WHERE NOT is_cycle;

-- Portable SQLite 3.40+ equivalent (delimited path string + depth cap)
WITH RECURSIVE graph_walk(node_id, parent_id, depth, path) AS (
    SELECT node_id, parent_id, 0, ',' || node_id || ','
    FROM nodes
    WHERE node_id = 1
    UNION ALL
    SELECT n.node_id, n.parent_id, g.depth + 1, g.path || n.node_id || ','
    FROM nodes AS n
    JOIN graph_walk AS g ON n.parent_id = g.node_id
    WHERE g.depth < 20
      AND instr(g.path, ',' || n.node_id || ',') = 0
)
SELECT node_id, parent_id, depth FROM graph_walk;
```

---

## 3. Window Functions & The `ROWS` vs. `RANGE` Trap

### 3.1 Ranking & Offset Functions

| Function | Tie Behavior (`100, 100, 90`) | Primary Use |
|---|---|---|
| `ROW_NUMBER()` | `1, 2, 3` (arbitrary tiebreak unless deterministic `ORDER BY` is given) | Exact top-N / deduplication (`WHERE rn = 1`) |
| `RANK()` | `1, 1, 3` (leaves gap after ties) | Competition ranking |
| `DENSE_RANK()` | `1, 1, 2` (no gaps) | Top-N distinct tiers/scores |
| `LAG(col, 1, 0)` / `LEAD(col, 1)` | Previous/next row in partition | Period-over-period deltas, session gap detection |
| `FIRST_VALUE` / `LAST_VALUE` | Watch `LAST_VALUE`! Default frame stops at `CURRENT ROW`! | For true partition-wide `LAST_VALUE`, specify `ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING` |

### 3.2 `ROWS BETWEEN` vs. Default `RANGE BETWEEN` Peer-Tying Bug

When a window specification includes `ORDER BY` without an explicit frame clause, the SQL standard defaults to:
```sql
RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
```
`RANGE` defines the frame by **logical peer values** of the `ORDER BY` key—NOT physical row position! If two rows share the same `order_day`, **both** rows include each other in their running total:

| `order_id` | `order_day` | `amount` | Default (`RANGE` on `order_day`) | Explicit (`ROWS` ordered by `order_day, order_id`) |
|---|---|---|---|---|
| 835 | 2026-03-01 | 2736 | 2736 | 2736 |
| 833 | 2026-03-15 | 2710 | **8169** *(includes row 834!)* | **5446** *(exact: 2736 + 2710)* |
| 834 | 2026-03-15 | 2723 | 8169 | 8169 *(exact: 5446 + 2723)* |

**Rule:** For row-by-row running totals or moving N-row windows, **always** write:
1. A deterministic tiebreaker in `ORDER BY` (e.g., `ORDER BY order_day, order_id`).
2. An explicit `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` (or `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW`).
Use `RANGE BETWEEN INTERVAL '7 days' PRECEDING AND CURRENT ROW` (PostgreSQL 11+) intentionally when you want calendar-time sliding windows with gaps.

### 3.3 Filtering Window Results (`QUALIFY` vs. CTE)

`QUALIFY` is supported in DuckDB, Snowflake, and BigQuery, **NOT** in PostgreSQL 15–17 or SQLite 3.40+. In PostgreSQL and SQLite, wrap the window expression in a CTE or subquery and filter in the outer `WHERE`:

```sql
WITH ranked AS (
    SELECT
        customer_id, order_id, created_at, amount_cents,
        ROW_NUMBER() OVER (
            PARTITION BY customer_id
            ORDER BY created_at DESC, order_id DESC
        ) AS rn
    FROM orders
)
SELECT customer_id, order_id, created_at, amount_cents
FROM ranked
WHERE rn = 1;
```

---

## 4. Aggregations & NULL Semantics

- **`COUNT(*)` vs `COUNT(col)` vs `COUNT(DISTINCT col)`:**
  - `COUNT(*)` counts all rows including `NULL`s.
  - `COUNT(col)` counts only rows where `col IS NOT NULL`.
  - `COUNT(DISTINCT col)` ignores `NULL`s (never counts `NULL` as a distinct value).
  - `SUM`, `AVG`, `MIN`, `MAX` ignore `NULL`s; if **all** rows in a group are `NULL`, they return `NULL` (wrap with `COALESCE(SUM(x), 0)` when zero is desired). Watch `AVG(x)` vs `SUM(x) / COUNT(*)` when missingness means zero vs unobserved!
- **Conditional Aggregation with `FILTER (WHERE ...)`:** Supported in both PostgreSQL (9.4+) and SQLite (3.30+), cleaner and often faster than `SUM(CASE WHEN ... THEN 1 ELSE 0 END)`:
  ```sql
  SELECT
      region,
      COUNT(*) AS total_orders,
      COUNT(*) FILTER (WHERE status = 'paid') AS paid_orders,
      COALESCE(SUM(amount_cents) FILTER (WHERE status = 'paid'), 0) AS paid_cents
  FROM orders
  GROUP BY region;
  ```
- **Multi-Level Subtotals (`GROUPING SETS` / `ROLLUP` / `CUBE`):** Supported in PostgreSQL (not SQLite). Use `GROUPING(col)` to distinguish real `NULL` values from subtotal rows (`GROUPING(col) = 1`).

---

## 5. PostgreSQL 15–17 vs. SQLite 3.40+ Dialect Matrix

| Feature | PostgreSQL 15–17 | SQLite 3.40+ | Portability Note |
|---|---|---|---|
| **Type system** | Strict static typing (`BIGINT`, `TIMESTAMPTZ`, `NUMERIC`, `JSONB`, `UUID`) | Dynamic type affinity by default; enforce strict types with `CREATE TABLE ... STRICT;` (3.37+) | Always use `STRICT` on new SQLite tables to catch `'abc'` inserted into `INTEGER` |
| **Upsert (`ON CONFLICT`)** | `INSERT ... ON CONFLICT (k) DO UPDATE SET col = EXCLUDED.col` | Supported (3.24+); same `EXCLUDED.col` syntax | Prefer `ON CONFLICT` for portable upserts |
| **SQL `MERGE`** | Supported (PG 15+; `RETURNING` added in PG 17) | Not supported | Use `INSERT ... ON CONFLICT` + `DELETE` in SQLite |
| **Date/Timestamp storage & math** | `TIMESTAMPTZ`, `created_at + INTERVAL '7 days'`, `date_trunc('day', ts)` | ISO-8601 UTC `TEXT` (`YYYY-MM-DDTHH:MM:SSZ`) or Unix epoch `INTEGER`; `datetime(ts, '+7 days')`, `substr(ts, 1, 10)` | Keep SQLite timestamps fixed-width UTC ISO-8601 so lexicographic order = chronological order (enables SARGable B-tree ranges!) |
| **Case-insensitive match** | `ILIKE` or `lower(col) = lower($1)` with expression index | `LIKE` is ASCII case-insensitive by default (disables standard index unless `COLLATE NOCASE`); `ILIKE` not supported | Use `lower(col)` + expression index in both for predictable Unicode/index behavior |
| **Regex matching** | `col ~ 'pattern'` (case-sensitive), `col ~* 'pattern'` (insensitive) | `REGEXP` operator requires loading/registering a user-defined function | Register `regexp` in Python `sqlite3` or avoid regex in SQLite SQL |
| **NULL sort order (`ORDER BY col ASC`)** | **NULLS LAST** by default (`DESC` -> `NULLS FIRST`) | **NULLS FIRST** by default (`DESC` -> `NULLS LAST`) | **Always write explicit `NULLS LAST` / `NULLS FIRST`** (supported in both PG and SQLite 3.30+) |
| **`RETURNING` clause** | Supported on `INSERT`, `UPDATE`, `DELETE` (and `MERGE` in PG 17) | Supported on `INSERT`, `UPDATE`, `DELETE` (3.35+) | Portable across modern PG & SQLite |
| **`QUALIFY`** | Not supported | Not supported | Always filter window functions in an outer CTE/subquery |
| **`GROUPING SETS` / `ROLLUP`** | Supported | Not supported | Emulate with `UNION ALL` in SQLite if needed |
| **`FILTER (WHERE ...)`** | Supported | Supported (3.30+) | Portable and preferred over `CASE WHEN` |
| **Lateral joins** | `LEFT JOIN LATERAL (...) ON TRUE` | Not supported | Use correlated subqueries or window functions in SQLite |
| **Parameter placeholders** | `$1, $2` (native), `%s` / `%(name)s` (`psycopg` v3) | `?, ?` or `:name` (`sqlite3`) | Never interpolate values into SQL strings |
