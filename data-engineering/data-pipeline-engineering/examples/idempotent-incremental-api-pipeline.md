# Worked Example: Idempotent Incremental API Pipeline (Python + SQLite / PostgreSQL)

This runnable, zero-dependency Python 3.11+ example demonstrates every core pattern of production incremental API ingestion:
1. **Cursor (keyset) pagination** over `(updated_at, order_id)` — immune to offset drift.
2. **Rate-limit (`429 Retry-After`) and transient (`503`) resilience** using exponential backoff with **full jitter** and explicit timeouts.
3. **Lookback window** (`24h`) to capture late-arriving updates safely.
4. **Boundary validation & dead-letter quarantine table** with a bad-row circuit breaker.
5. **Staging table -> deduplication -> atomic idempotent upsert + atomic watermark update** in one transaction (`STRICT` SQLite tables in WAL mode).
6. **Isolated backfill mode** (`mode="backfill"`) that never rewinds the live watermark.
7. **Automated verification suite** proving 2x-run idempotency, late-arrival handling, stale-replay protection, and row reconciliation.

---

## 1. Runnable End-to-End Python Implementation

Save as `incremental_orders_pipeline.py` and execute with `python3 incremental_orders_pipeline.py`:

```python
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable


RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
ALLOWED_STATUSES = frozenset({"pending", "paid", "shipped", "refunded", "cancelled"})


def parse_iso_utc(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp missing timezone: {ts}")
    return dt.astimezone(timezone.utc)


def fmt_iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class PageResponse:
    status: int
    items: list[dict[str, Any]]
    next_cursor: str | None
    retry_after_s: float | None = None


class SimulatedOrdersAPI:
    """Deterministic mock API exercising cursor pagination, 429/503 retries,
    duplicate/late updates, and a malformed record."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = sorted(
            records,
            key=lambda r: (r.get("_server_ts", r.get("updated_at", "")), str(r.get("order_id", ""))),
        )
        self.calls = 0
        self._injected_429 = False
        self._injected_503 = False

    def fetch_page(
        self,
        *,
        updated_since: str,
        updated_before: str,
        cursor: str | None,
        page_size: int = 2,
        timeout_s: float = 10.0,
    ) -> PageResponse:
        assert timeout_s > 0
        self.calls += 1

        # Inject one 429 with Retry-After and one 503 to verify retry behavior
        if not self._injected_429 and self.calls == 2:
            self._injected_429 = True
            return PageResponse(status=429, items=[], next_cursor=None, retry_after_s=0.05)
        if not self._injected_503 and self.calls == 4:
            self._injected_503 = True
            return PageResponse(status=503, items=[], next_cursor=None)

        # Filter half-open window [updated_since, updated_before)
        eligible = [
            r for r in self._records
            if updated_since <= r.get("_server_ts", r.get("updated_at", "")) < updated_before
        ]

        # Keyset cursor is "updated_at|order_id"
        if cursor is not None:
            c_ts, c_id = cursor.split("|", 1)
            eligible = [
                r for r in eligible
                if (r.get("_server_ts", r.get("updated_at", "")), str(r.get("order_id", ""))) > (c_ts, c_id)
            ]

        batch = eligible[:page_size]
        next_cursor: str | None = None
        if len(eligible) > page_size:
            last = batch[-1]
            next_cursor = f"{last.get('_server_ts', last.get('updated_at', ''))}|{last.get('order_id', '')}"

        # Strip internal simulation key before returning API JSON
        clean_batch = [{k: v for k, v in r.items() if k != "_server_ts"} for r in batch]
        return PageResponse(status=200, items=clean_batch, next_cursor=next_cursor)


def fetch_with_full_jitter(
    fn: Callable[[], PageResponse],
    *,
    max_attempts: int = 5,
    base_delay_s: float = 0.02,
    cap_delay_s: float = 1.0,
    rng: random.Random | None = None,
) -> PageResponse:
    rng = rng or random.Random()
    for attempt in range(max_attempts):
        resp = fn()
        if 200 <= resp.status < 300:
            return resp
        if resp.status not in RETRYABLE_STATUS or attempt == max_attempts - 1:
            raise RuntimeError(f"API request failed permanently with HTTP {resp.status}")
        exp_cap = min(cap_delay_s, base_delay_s * (2 ** attempt))
        sleep_s = resp.retry_after_s if resp.retry_after_s is not None else rng.uniform(0.0, exp_cap)
        time.sleep(min(sleep_s, cap_delay_s))
    raise AssertionError("Unreachable")


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS orders (
            order_id      TEXT PRIMARY KEY,
            customer_id   TEXT NOT NULL,
            status        TEXT NOT NULL,
            amount_cents  INTEGER NOT NULL,
            updated_at    TEXT NOT NULL,
            _source       TEXT NOT NULL,
            _run_id       TEXT NOT NULL,
            _ingested_at  TEXT NOT NULL
        ) STRICT;

        CREATE TABLE IF NOT EXISTS pipeline_watermarks (
            pipeline_name TEXT PRIMARY KEY,
            watermark_ts  TEXT NOT NULL,
            updated_at    TEXT NOT NULL
        ) STRICT;

        CREATE TABLE IF NOT EXISTS pipeline_quarantine (
            quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT,
            pipeline_name TEXT NOT NULL,
            run_id        TEXT NOT NULL,
            source_pk     TEXT,
            error_code    TEXT NOT NULL,
            error_detail  TEXT NOT NULL,
            raw_payload   TEXT NOT NULL,
            ingested_at   TEXT NOT NULL
        ) STRICT;
        """
    )


def validate_record(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, tuple[str, str] | None]:
    order_id = raw.get("order_id")
    customer_id = raw.get("customer_id")
    status = raw.get("status")
    amount = raw.get("amount_cents")
    updated_at = raw.get("updated_at")

    if not isinstance(order_id, str) or not order_id.strip():
        return None, ("MISSING_PK", "order_id must be a non-empty string")
    if not isinstance(customer_id, str) or not customer_id.strip():
        return None, ("MISSING_CUSTOMER", "customer_id must be a non-empty string")
    if status not in ALLOWED_STATUSES:
        return None, ("INVALID_STATUS", f"Unexpected status={status!r}")
    if not isinstance(amount, int) or isinstance(amount, bool) or amount < 0:
        return None, ("INVALID_AMOUNT", f"amount_cents must be non-negative int, got {amount!r}")
    try:
        normalized_ts = fmt_iso_utc(parse_iso_utc(str(updated_at)))
    except Exception as exc:
        return None, ("INVALID_TIMESTAMP", str(exc))

    return {
        "order_id": order_id,
        "customer_id": customer_id,
        "status": status,
        "amount_cents": amount,
        "updated_at": normalized_ts,
    }, None


def run_pipeline(
    conn: sqlite3.Connection,
    api: SimulatedOrdersAPI,
    *,
    pipeline_name: str = "orders_api",
    window_end: datetime,
    mode: str = "incremental",  # "incremental" | "backfill"
    backfill_start: datetime | None = None,
    lookback_hours: int = 24,
    max_quarantine_ratio: float = 0.25,
) -> dict[str, Any]:
    run_id = str(uuid.uuid4())
    ingested_at = fmt_iso_utc(datetime.now(timezone.utc))

    # 1. Resolve half-open extraction window [start_ts, end_ts)
    if mode == "backfill":
        if backfill_start is None:
            raise ValueError("backfill_start is required when mode='backfill'")
        extract_start = backfill_start
    elif mode == "incremental":
        row = conn.execute(
            "SELECT watermark_ts FROM pipeline_watermarks WHERE pipeline_name = ?",
            (pipeline_name,),
        ).fetchone()
        if row is None:
            extract_start = window_end - timedelta(days=30)
        else:
            extract_start = parse_iso_utc(row[0]) - timedelta(hours=lookback_hours)
    else:
        raise ValueError(f"Unsupported mode={mode!r}")

    start_iso = fmt_iso_utc(extract_start)
    end_iso = fmt_iso_utc(window_end)

    # 2. Extract all pages via cursor pagination with jittered retries
    extracted: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        page = fetch_with_full_jitter(
            lambda c=cursor: api.fetch_page(
                updated_since=start_iso,
                updated_before=end_iso,
                cursor=c,
                page_size=2,
                timeout_s=10.0,
            )
        )
        extracted.extend(page.items)
        if page.next_cursor is None:
            break
        cursor = page.next_cursor

    # 3. Validate boundary records and split valid vs. quarantine
    valid_rows: list[dict[str, Any]] = []
    bad_rows: list[tuple[str | None, str, str, str]] = []
    for raw in extracted:
        clean, err = validate_record(raw)
        if err is not None:
            bad_rows.append((
                str(raw.get("order_id")) if raw.get("order_id") is not None else None,
                err[0],
                err[1],
                json.dumps(raw, sort_keys=True),
            ))
        else:
            assert clean is not None
            valid_rows.append(clean)

    # Circuit breaker: abort without committing if error rate signals upstream outage
    if extracted and (len(bad_rows) / len(extracted)) > max_quarantine_ratio:
        raise RuntimeError(
            f"Quarantine circuit breaker tripped: {len(bad_rows)}/{len(extracted)} bad rows"
        )

    # 4. Atomic transaction: stage -> deduplicate -> idempotent upsert -> quarantine -> watermark
    conn.execute("BEGIN IMMEDIATE;")
    try:
        conn.execute("DROP TABLE IF EXISTS temp.stg_orders;")
        conn.execute(
            """
            CREATE TEMP TABLE stg_orders (
                seq_no        INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id      TEXT NOT NULL,
                customer_id   TEXT NOT NULL,
                status        TEXT NOT NULL,
                amount_cents  INTEGER NOT NULL,
                updated_at    TEXT NOT NULL
            ) STRICT;
            """
        )

        conn.executemany(
            """
            INSERT INTO temp.stg_orders (order_id, customer_id, status, amount_cents, updated_at)
            VALUES (:order_id, :customer_id, :status, :amount_cents, :updated_at)
            """,
            valid_rows,
        )

        # Deduplicate staging batch keeping newest (updated_at, seq_no) and guard target against stale replays
        conn.execute(
            """
            WITH ranked AS (
                SELECT
                    order_id, customer_id, status, amount_cents, updated_at,
                    ROW_NUMBER() OVER (
                        PARTITION BY order_id
                        ORDER BY updated_at DESC, seq_no DESC
                    ) AS rn
                FROM temp.stg_orders
            )
            INSERT INTO orders (
                order_id, customer_id, status, amount_cents, updated_at,
                _source, _run_id, _ingested_at
            )
            SELECT
                order_id, customer_id, status, amount_cents, updated_at,
                ?, ?, ?
            FROM ranked
            WHERE rn = 1
            ON CONFLICT(order_id) DO UPDATE SET
                customer_id  = excluded.customer_id,
                status       = excluded.status,
                amount_cents = excluded.amount_cents,
                updated_at   = excluded.updated_at,
                _source      = excluded._source,
                _run_id      = excluded._run_id,
                _ingested_at = excluded._ingested_at
            WHERE excluded.updated_at >= orders.updated_at;
            """,
            (pipeline_name, run_id, ingested_at),
        )

        if bad_rows:
            conn.executemany(
                """
                INSERT INTO pipeline_quarantine (
                    pipeline_name, run_id, source_pk, error_code, error_detail, raw_payload, ingested_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [(pipeline_name, run_id, pk, code, detail, payload, ingested_at)
                 for pk, code, detail, payload in bad_rows],
            )

        # Advance live watermark ONLY in incremental mode and NEVER rewind
        if mode == "incremental" and valid_rows:
            batch_max_ts = max(r["updated_at"] for r in valid_rows)
            conn.execute(
                """
                INSERT INTO pipeline_watermarks (pipeline_name, watermark_ts, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(pipeline_name) DO UPDATE SET
                    watermark_ts = CASE
                        WHEN excluded.watermark_ts > pipeline_watermarks.watermark_ts
                        THEN excluded.watermark_ts
                        ELSE pipeline_watermarks.watermark_ts
                    END,
                    updated_at = excluded.updated_at;
                """,
                (pipeline_name, batch_max_ts, ingested_at),
            )

        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise

    return {
        "run_id": run_id,
        "mode": mode,
        "window": [start_iso, end_iso],
        "extracted": len(extracted),
        "valid_staged": len(valid_rows),
        "quarantined": len(bad_rows),
    }


def table_business_checksum(conn: sqlite3.Connection) -> tuple[int, str]:
    rows = conn.execute(
        """
        SELECT order_id, customer_id, status, amount_cents, updated_at
        FROM orders
        ORDER BY order_id ASC
        """
    ).fetchall()
    digest = hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()
    return len(rows), digest


def main() -> None:
    db_path = Path(":memory:")
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    init_db(conn)

    # Day 1 dataset: includes duplicate order_id within batch and 1 malformed row
    day1_records = [
        {"order_id": "ord-100", "customer_id": "c-1", "status": "pending", "amount_cents": 2500, "updated_at": "2026-06-01T10:00:00Z"},
        {"order_id": "ord-100", "customer_id": "c-1", "status": "paid",    "amount_cents": 2500, "updated_at": "2026-06-01T10:05:00Z"},
        {"order_id": "ord-101", "customer_id": "c-2", "status": "paid",    "amount_cents": 4900, "updated_at": "2026-06-01T11:00:00Z"},
        {"order_id": "ord-102", "customer_id": "c-3", "status": "paid",    "amount_cents": 1200, "updated_at": "2026-06-01T12:00:00Z"},
        {"order_id": "ord-bad", "customer_id": "c-4", "status": "paid",    "amount_cents": -50,  "updated_at": "2026-06-01T12:30:00Z"},
    ]
    api = SimulatedOrdersAPI(day1_records)
    day1_end = parse_iso_utc("2026-06-02T00:00:00Z")

    # Run 1
    m1 = run_pipeline(conn, api, window_end=day1_end, mode="incremental")
    count1, hash1 = table_business_checksum(conn)

    # Run 2 (exact replay -> must be strictly idempotent)
    m2 = run_pipeline(conn, api, window_end=day1_end, mode="incremental")
    count2, hash2 = table_business_checksum(conn)
    assert count1 == count2 == 3, f"Expected 3 valid orders, got {count1}, {count2}"
    assert hash1 == hash2, "Idempotency check failed: business checksum changed on rerun!"

    # Day 2 dataset: late-arriving update for ord-101 inside 24h lookback + stale replay for ord-100
    day2_records = day1_records + [
        {"order_id": "ord-101", "customer_id": "c-2", "status": "shipped", "amount_cents": 4900, "updated_at": "2026-06-01T23:50:00Z"},
        {"order_id": "ord-100", "customer_id": "c-1", "status": "pending", "amount_cents": 2500, "updated_at": "2026-06-01T09:00:00Z", "_server_ts": "2026-06-02T01:00:00Z"},
        {"order_id": "ord-103", "customer_id": "c-5", "status": "paid",    "amount_cents": 8800, "updated_at": "2026-06-02T08:00:00Z"},
    ]
    api_day2 = SimulatedOrdersAPI(day2_records)
    m3 = run_pipeline(conn, api_day2, window_end=parse_iso_utc("2026-06-03T00:00:00Z"), mode="incremental")

    # Verify late arrival updated ord-101, while stale replay did NOT regress ord-100
    statuses = dict(conn.execute("SELECT order_id, status FROM orders").fetchall())
    assert statuses["ord-101"] == "shipped", f"Late arrival missed: {statuses}"
    assert statuses["ord-100"] == "paid", f"Stale replay regressed ord-100: {statuses}"
    wm_before_backfill = conn.execute(
        "SELECT watermark_ts FROM pipeline_watermarks WHERE pipeline_name = 'orders_api'"
    ).fetchone()[0]

    # Isolated historical backfill (2025) must NOT rewind live watermark
    historical_api = SimulatedOrdersAPI([
        {"order_id": "ord-001", "customer_id": "c-0", "status": "shipped", "amount_cents": 9900, "updated_at": "2025-01-15T12:00:00Z"},
    ])
    m4 = run_pipeline(
        conn,
        historical_api,
        mode="backfill",
        backfill_start=parse_iso_utc("2025-01-01T00:00:00Z"),
        window_end=parse_iso_utc("2025-02-01T00:00:00Z"),
    )
    wm_after_backfill = conn.execute(
        "SELECT watermark_ts FROM pipeline_watermarks WHERE pipeline_name = 'orders_api'"
    ).fetchone()[0]
    assert wm_after_backfill == wm_before_backfill == "2026-06-02T08:00:00Z"

    quarantine_count = conn.execute("SELECT COUNT(*) FROM pipeline_quarantine").fetchone()[0]
    print(json.dumps({
        "run1": m1,
        "run2_idempotent": m2,
        "day2_late_arrival": m3,
        "isolated_backfill": m4,
        "final_orders": table_business_checksum(conn)[0],
        "quarantined_total": quarantine_count,
        "live_watermark": wm_after_backfill,
        "status": "ALL_CHECKS_PASSED",
    }, indent=2))


if __name__ == "__main__":
    main()
```

---

## 2. Production PostgreSQL 15+ Equivalent (`COPY` + `MERGE`)

When moving from SQLite to PostgreSQL 15+, replace `executemany` + `ON CONFLICT` with bulk `COPY` into a `TEMP` staging table followed by atomic `MERGE`:

```sql
BEGIN;

CREATE TEMP TABLE stg_orders (
    order_id      TEXT NOT NULL,
    customer_id   TEXT NOT NULL,
    status        TEXT NOT NULL,
    amount_cents  BIGINT NOT NULL,
    updated_at    TIMESTAMPTZ NOT NULL
) ON COMMIT DROP;

-- Stream CSV/Parquet batch into stg_orders via psycopg cursor.copy(...)
-- COPY stg_orders FROM STDIN WITH (FORMAT csv, HEADER true);

WITH ranked AS (
    SELECT
        order_id, customer_id, status, amount_cents, updated_at,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY updated_at DESC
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
        _run_id      = current_setting('app.run_id', true),
        _ingested_at = NOW()
WHEN NOT MATCHED THEN
    INSERT (order_id, customer_id, status, amount_cents, updated_at, _source, _run_id, _ingested_at)
    VALUES (src.order_id, src.customer_id, src.status, src.amount_cents, src.updated_at,
            'orders_api', current_setting('app.run_id', true), NOW());

-- Advance watermark atomically (skipped in backfill mode)
INSERT INTO pipeline_watermarks (pipeline_name, watermark_ts, updated_at)
SELECT 'orders_api', MAX(updated_at), NOW()
FROM stg_orders
HAVING COUNT(*) > 0
ON CONFLICT (pipeline_name) DO UPDATE
SET watermark_ts = GREATEST(pipeline_watermarks.watermark_ts, EXCLUDED.watermark_ts),
    updated_at   = EXCLUDED.updated_at;

COMMIT;
```
