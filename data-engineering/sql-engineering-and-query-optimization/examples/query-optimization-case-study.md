# Worked Case Study: Diagnosing & Optimizing a Slow, Buggy Analytical Query

This walkthrough demonstrates an end-to-end SQL engineering workflow on a realistic e-commerce dataset (`customers`, `orders`, `order_events`, `blocked_customers`). The original query suffers from **four simultaneous defects**:
1. **Silent 0-row bug (`NOT IN` NULL trap):** `blocked_customers` contains a `NULL` row, causing `NOT IN` to filter out all rows.
2. **Fan-out inflation (`JOIN order_events`):** Each order has 1–3 lifecycle events (`created`, `shipped`, `delivered`), multiplying `amount_cents` by up to 3x when joined directly.
3. **Non-SARGable date predicate (`strftime('%Y-%m', o.created_at) = '2026-03'`):** Prevents B-tree range seeks on `orders.created_at`.
4. **Window frame peer-tying bug (default `RANGE` on `order_day`):** Multiple orders by the same customer on `2026-03-15` receive the combined day total instead of a step-by-step running sum.

---

## 1. Executable SQLite 3.40+ Reproduction & Verification Script

Run this self-contained Python 3 script (standard library `sqlite3` only) to reproduce the exact bugs, inspect `EXPLAIN QUERY PLAN` before and after, and verify the optimized query.

```python
import sqlite3
import time

conn = sqlite3.connect(":memory:")
conn.executescript("""
PRAGMA foreign_keys = ON;

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    email       TEXT NOT NULL,
    tier        TEXT NOT NULL,
    region      TEXT NOT NULL
) STRICT;

CREATE TABLE orders (
    order_id     INTEGER PRIMARY KEY,
    customer_id  INTEGER NOT NULL REFERENCES customers(customer_id),
    status       TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    amount_cents INTEGER NOT NULL
) STRICT;

CREATE TABLE order_events (
    event_id   INTEGER PRIMARY KEY,
    order_id   INTEGER NOT NULL REFERENCES orders(order_id),
    event_type TEXT NOT NULL,
    event_at   TEXT NOT NULL
) STRICT;

CREATE TABLE blocked_customers (
    customer_id INTEGER
) STRICT;
""")

# Deterministic synthetic dataset: 2,000 customers, 40,000 orders, ~80,000 events
tiers = ["free", "pro", "enterprise"]
regions = ["us-east", "us-west", "eu-west", "ap-south"]
statuses = ["paid", "paid", "paid", "refunded", "cancelled"]

conn.executemany(
    "INSERT INTO customers VALUES (?, ?, ?, ?)",
    [(i, f"User{i}@Example.COM", tiers[i % 3], regions[i % 4]) for i in range(1, 2001)],
)

orders = []
oid = 1
for c in range(1, 2001):
    for k in range(20):
        year = 2025 if k < 10 else 2026
        month = 3 if (year == 2026 and k in (12, 13, 14)) else (k % 12) + 1
        # Intentional same-day collisions on 2026-03-15 to expose RANGE vs ROWS
        day = 15 if (year == 2026 and month == 3 and k in (12, 13)) else ((c + k) % 28) + 1
        ts = f"{year}-{month:02d}-{day:02d}T{(k % 24):02d}:15:00Z"
        status = "paid" if (year == 2026 and month == 3 and c == 42) else statuses[(c + k) % 5]
        amt = 1000 + ((c * 37 + k * 13) % 9000)
        orders.append((oid, c, status, ts, amt))
        oid += 1
conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", orders)

events = []
eid = 1
for o in range(1, oid):
    n_ev = 3 if (o % 3 == 0 or (821 <= o <= 840)) else (o % 3) + 1
    for j in range(n_ev):
        events.append((eid, o, ["created", "shipped", "delivered"][j], f"2026-03-16T10:0{j}:00Z"))
        eid += 1
conn.executemany("INSERT INTO order_events VALUES (?, ?, ?, ?)", events)

# 20 blocked IDs + 1 stray NULL row (realistic dirty data from an outer ETL feed)
conn.executemany("INSERT INTO blocked_customers VALUES (?)", [(i,) for i in range(1, 21)] + [(None,)])
conn.commit()

# --- BEFORE: Slow & Buggy Query ---
slow_buggy_sql = """
SELECT
    o.customer_id,
    o.order_id,
    DATE(o.created_at) AS order_day,
    o.amount_cents,
    SUM(o.amount_cents) OVER (
        PARTITION BY o.customer_id
        ORDER BY DATE(o.created_at)
    ) AS running_cents
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id
JOIN order_events e ON e.order_id = o.order_id
WHERE strftime('%Y-%m', o.created_at) = '2026-03'
  AND o.status = 'paid'
  AND o.customer_id NOT IN (SELECT customer_id FROM blocked_customers)
ORDER BY o.customer_id, order_day;
"""

print("=== BEFORE: EXPLAIN QUERY PLAN ===")
for row in conn.execute("EXPLAIN QUERY PLAN " + slow_buggy_sql):
    print(" ", row)
t0 = time.perf_counter()
buggy_rows = conn.execute(slow_buggy_sql).fetchall()
print(f"BEFORE rows: {len(buggy_rows)} (NULL trap!), elapsed: {(time.perf_counter()-t0)*1000:.2f} ms\n")

# --- FIX 1: Add minimal covering composite indexes + ANALYZE ---
conn.executescript("""
CREATE INDEX idx_orders_status_created_cust
    ON orders (status, created_at, customer_id, amount_cents);
CREATE INDEX idx_order_events_order_type
    ON order_events (order_id, event_type);
CREATE INDEX idx_blocked_customers_id
    ON blocked_customers (customer_id);
ANALYZE;
""")

# --- AFTER: Parameterized, SARGable, NULL-safe, Fan-out-free, Explicit ROWS Frame ---
optimized_sql = """
WITH eligible_orders AS (
    SELECT
        o.order_id,
        o.customer_id,
        substr(o.created_at, 1, 10) AS order_day,
        o.amount_cents
    FROM orders AS o
    WHERE o.status = :status
      AND o.created_at >= :start_ts
      AND o.created_at <  :end_ts
      AND NOT EXISTS (
          SELECT 1
          FROM blocked_customers AS b
          WHERE b.customer_id = o.customer_id
      )
      AND EXISTS (
          SELECT 1
          FROM order_events AS e
          WHERE e.order_id = o.order_id
            AND e.event_type = :required_event
      )
)
SELECT
    customer_id,
    order_id,
    order_day,
    amount_cents,
    SUM(amount_cents) OVER (
        PARTITION BY customer_id
        ORDER BY order_day, order_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_cents
FROM eligible_orders
ORDER BY customer_id, order_day, order_id;
"""

params = {
    "status": "paid",
    "start_ts": "2026-03-01T00:00:00Z",
    "end_ts": "2026-04-01T00:00:00Z",
    "required_event": "delivered",
}

print("=== AFTER: EXPLAIN QUERY PLAN ===")
for row in conn.execute("EXPLAIN QUERY PLAN " + optimized_sql, params):
    print(" ", row)
t0 = time.perf_counter()
opt_rows = conn.execute(optimized_sql, params).fetchall()
print(f"AFTER rows: {len(opt_rows)}, elapsed: {(time.perf_counter()-t0)*1000:.2f} ms\n")

# Verify RANGE vs ROWS difference on customer_id = 42 (has 2 orders on 2026-03-15)
verify_frame_sql = """
WITH eligible_orders AS (
    SELECT o.order_id, o.customer_id, substr(o.created_at, 1, 10) AS order_day, o.amount_cents
    FROM orders o
    WHERE o.status = :status
      AND o.created_at >= :start_ts
      AND o.created_at <  :end_ts
      AND NOT EXISTS (SELECT 1 FROM blocked_customers b WHERE b.customer_id = o.customer_id)
      AND EXISTS (SELECT 1 FROM order_events e WHERE e.order_id = o.order_id AND e.event_type = :required_event)
)
SELECT
    order_id,
    order_day,
    amount_cents,
    SUM(amount_cents) OVER (PARTITION BY customer_id ORDER BY order_day) AS buggy_range_sum,
    SUM(amount_cents) OVER (
        PARTITION BY customer_id ORDER BY order_day, order_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS exact_rows_sum
FROM eligible_orders
WHERE customer_id = 42
ORDER BY order_day, order_id;
"""
print("=== Customer 42: Default RANGE vs Explicit ROWS ===")
for row in conn.execute(verify_frame_sql, params):
    print(" ", row)
```

### Observed Output Breakdown

- **BEFORE Plan:** `SCAN e` (full 80k-row scan of `order_events`), `LIST SUBQUERY` + `SCAN blocked_customers`, unnecessary join to `customers` (no columns used), and **0 rows returned** because `blocked_customers` contains a `NULL`.
- **AFTER Plan:** All three table accesses switch to covering index seeks:
  - `SEARCH o USING COVERING INDEX idx_orders_status_created_cust (status=? AND created_at>? AND created_at<?)`
  - `SEARCH b USING COVERING INDEX idx_blocked_customers_id (customer_id=?)`
  - `SEARCH e EXISTS USING COVERING INDEX idx_order_events_order_type (order_id=? AND event_type=?)`
- **Window Frame Proof (`customer_id = 42`):**
  - `(835, '2026-03-01', 2736)` -> `buggy_range_sum = 2736`, `exact_rows_sum = 2736`
  - `(833, '2026-03-15', 2710)` -> `buggy_range_sum = 8169` *(incorrectly adds peer order 834)*, `exact_rows_sum = 5446` *(2736 + 2710)*
  - `(834, '2026-03-15', 2723)` -> `buggy_range_sum = 8169`, `exact_rows_sum = 8169`

---

## 2. Equivalent PostgreSQL 15–17 Production Implementation

In PostgreSQL 15–17, use native `TIMESTAMPTZ`, partial covering indexes (`WHERE` + `INCLUDE`) to minimize index size and write amplification, and `CREATE INDEX CONCURRENTLY` to avoid write locks.

```sql
-- 1. Production DDL (non-blocking, minimal footprint)
CREATE INDEX CONCURRENTLY idx_orders_paid_created_cover
    ON orders (created_at, customer_id)
    INCLUDE (order_id, amount_cents)
    WHERE status = 'paid';

CREATE INDEX CONCURRENTLY idx_order_events_delivered_order
    ON order_events (order_id)
    WHERE event_type = 'delivered';

CREATE INDEX CONCURRENTLY idx_blocked_customers_id
    ON blocked_customers (customer_id)
    WHERE customer_id IS NOT NULL;

ANALYZE orders;
ANALYZE order_events;
ANALYZE blocked_customers;
```

```sql
-- 2. Inspect actual execution plan and buffer touches
EXPLAIN (ANALYZE, BUFFERS)
WITH eligible_orders AS (
    SELECT
        o.order_id,
        o.customer_id,
        (o.created_at AT TIME ZONE 'UTC')::date AS order_day,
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
    order_day,
    amount_cents,
    SUM(amount_cents) OVER (
        PARTITION BY customer_id
        ORDER BY order_day, order_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_cents
FROM eligible_orders
ORDER BY customer_id, order_day, order_id;
```

### What to Verify in PostgreSQL `EXPLAIN (ANALYZE, BUFFERS)`
1. `orders` uses **Index Only Scan** on `idx_orders_paid_created_cover` with low `Heap Fetches` (run `VACUUM orders;` if `Heap Fetches` is high).
2. `blocked_customers` executes as a **Hash Anti Join** or **Nested Loop Anti Join** (never scanning the full table repeatedly).
3. `order_events` executes as an **Index Only Scan** Semi Join on `idx_order_events_delivered_order`, eliminating the 3x fan-out.
4. `Sort` uses `quicksort Memory` (not `external merge Disk`), and `Buffers: temp written` is absent.
5. **Rollback plan:** If write-latency regressions appear on `orders`, drop the index non-blockingly with `DROP INDEX CONCURRENTLY idx_orders_paid_created_cover;`.
