# Pipeline Observability, SLAs, Retries & Recovery Reference

A pipeline that exits with status `0` proves only that the process did not crash—not that data arrived on time, matched expected volume, preserved schema contracts, or stayed within latency budgets. This reference specifies the four observability pillars, failure/retry classification, sensor and XCom failure modes, structured logging/alerting contracts, and backfill recovery procedures.

---

## 1. The Four Pillars of Pipeline Observability

| Pillar | What It Measures | Key Metrics | Blind Spot If Omitted |
|---|---|---|---|
| **1. Freshness** | Data recency vs. consumer SLA | `max(event_timestamp)` lag, `now() - last_materialized_at`, SLA miss delta | Job succeeds on schedule while ingesting stale/empty upstream snapshots |
| **2. Volume** | Completeness & sudden drops/spikes | `row_count`, `byte_size`, partition count, % delta vs. 14-day same-weekday median | Silent partial API truncation, empty upstream file, or duplicate double-load |
| **3. Schema & Quality** | Structural & semantic contract integrity | Column additions/removals, dtype drift, null-rate spikes, PK uniqueness (delegate assertions to `data-quality-and-validation`) | Broken downstream BI dashboards or NaN-corrupted ML feature tables |
| **4. Execution Health** | Operational stability & resource drift | Task duration p50/p95, queue wait time, retry rate, failure rate, peak RSS, DAG parse latency | Gradual slowdown that breaches SLA weeks later, or silent retry storms hiding degraded APIs |

### Freshness, Volume & Execution Alert Matrix

| Signal | Measurement Query / Point | Warning (Sev3 — Ticket/Slack) | Critical (Sev1/Sev2 — Page/Urgent) | Deduplication Key |
|---|---|---|---|---|
| **Freshness SLA lag** | `NOW() - MAX(loaded_at)` or `MAX(event_ts)` check | > 75% of SLA window elapsed with run still incomplete | SLA deadline breached (`lag > max_allowed_lag`) | `(pipeline_id, dataset, "freshness_sla")` |
| **Zero-row guard** | Post-stage `COUNT(*)` for active partition | N/A | `row_count == 0` on expected non-empty business day | `(pipeline_id, partition_key, "zero_rows")` |
| **Volume anomaly** | Compare `row_count` vs. trailing 14-day same-weekday median & MAD/IQR | `|z_robust| > 3.0` or > 30% drop/spike | > 60% drop or > 2.5x unexpected spike (duplicate risk) | `(pipeline_id, partition_key, "volume_anomaly")` |
| **Schema / Contract breach** | Blocking check before publish (`@asset_check` / validation task) | Additive nullable column detected | Missing required column, type break, PK duplicate, null-rate > threshold | `(pipeline_id, dataset, "schema_breach")` |
| **Duration drift** | Task `duration_sec` vs. 28-day p95 | `duration > 1.5 * p95` for 3 consecutive runs | `duration > 2.0 * p95` or `execution_timeout` hit | `(pipeline_id, task_id, "duration_drift")` |
| **Queue wait / starvation** | `task_start_ts - task_queued_ts` | Median queue wait > 5 minutes | Queue wait > 15 minutes across pool (starvation/worker outage) | `(pool_name, "queue_starvation")` |
| **Retry spike** | Total retries per run or rolling 24h | > 30% of runs requiring >= 1 retry | Final attempt exhausted (hard task failure) | `(pipeline_id, task_id, partition_key, "failure")` |

---

## 2. Failure Classification, Retries, Timeouts & Circuit Breakers

Blindly slapping `retries=10` on every task causes duplicate writes, API bans, and masked bugs. Classify every error before setting retry policies:

| Error Class | Concrete Examples | Retryable? | Recommended Policy | Required Safety Guard |
|---|---|---|---|---|
| **Transient network / infra** | TCP timeout, DNS blip, HTTP 502/503/504, spot-node preemption | **Yes** | 3–5 retries, exponential backoff + jitter (e.g., 30s -> 60s -> 120s -> 240s, cap 20m) | Operation MUST be idempotent |
| **Rate limit / throttling** | HTTP 429, warehouse concurrency limit, DB deadlock (`40P01`) | **Yes** | Honor `Retry-After` header or longer backoff + jitter; reduce pool concurrency | Cap global concurrency via pool/GCL |
| **Deterministic data / schema** | `ValueError`, Pandera/GX contract failure, SQL syntax/cast error, missing column | **No (`retries=0`)** | Fail immediately on attempt 1; quarantine bad batch; alert owner | Explicit `retry_condition_fn` or catch-and-fail-fast |
| **Auth / permissions / client 4xx** | HTTP 400/401/403/404, expired secret, invalid query parameter | **No (`retries=0`)** | Fail immediately; retrying triggers account lockouts or wastes quota | Separate auth health check from transient retries |
| **Resource exhaustion (OOM / disk)** | Exit code 137 (`SIGKILL`/OOM), `No space left on device` | **No** (unless routed to larger memory tier) | Fail fast or route once to higher-RAM queue; investigate chunking/streaming | Hard memory limits + spill-to-disk / streaming read |
| **Non-idempotent external side effect** | Unkeyed `INSERT` append, email/webhook dispatch, unkeyed payment POST | **NEVER blind-retry** | `retries=0` until idempotency key, upsert/partition-replace, or rollback hook exists | Enforce idempotency in `data-pipeline-engineering` first |

### Timeouts & Circuit Breakers

- **Task timeout (`execution_timeout` / `timeout_seconds`):** Always set `max(3 * p95_duration, 10 minutes)` so hung sockets or DB locks release worker slots instead of stalling indefinitely.
- **Sensor timeout (`timeout`):** Bound waits to the SLA horizon (e.g., 2–4 hours) with `soft_fail=False` for mandatory inputs or `soft_fail=True` only for genuinely optional feeds.
- **Circuit breakers:** When an upstream API fails across >50% of mapped shards or exceeds a consecutive failure count (e.g., 3 consecutive hourly runs), pause downstream fan-out and open one deduplicated Sev2 incident rather than firing hundreds of doomed requests.

---

## 3. Sensor Slot-Starvation & XCom Pitfalls

### 3.1 Airflow Sensor Modes Compared

Suppose a worker pool has **16 total task slots**, and **16 daily DAGs** wake at 06:00 UTC waiting for upstream S3 files via `mode="poke"`. Every slot is now held by sleeping sensors; even the upstream ETL task that produces those files sits stuck in `queued` forever (**classic worker deadlock**).

| Mode | Worker Slot Held While Waiting? | Best Use Case | Trade-Off |
|---|---|---|---|
| `mode="poke"` | **Yes — held continuously** | Sub-minute waits (< 60s) with `poke_interval=5..15` | Deadlocks worker pools if waits run minutes/hours |
| `mode="reschedule"` | **No — released between pokes** | Waits of 1–120+ minutes without deploying Triggerer | Slight scheduler overhead per reschedule tick; safe default |
| `deferrable=True` | **No — offloaded to async Triggerer** | High-concurrency waits (dozens/hundreds of sensors) | Requires healthy Airflow `triggerer` process and async-capable provider |

**Capacity rule:** Never run `mode="poke"` for waits > 60 seconds. For `mode="reschedule"` or `deferrable=True`, still assign sensors to a dedicated `sensors` pool if they invoke rate-limited APIs.

### 3.2 XCom Bloat & OOM Mechanics

- **Why passing a 500 MB DataFrame in XCom breaks Airflow:**
  1. Task serializes 500 MB into JSON/Base64/pickle in worker RAM (often 2–4x memory spike -> OOMKill exit 137).
  2. Airflow inserts the massive payload into the `xcom` table in PostgreSQL/MySQL (failing max packet/column limits or bloating WAL/indexes).
  3. Downstream tasks and the Airflow Webserver/API load the blob, spiking memory and stalling UI rendering.
- **Correct pattern:** Write Parquet/Arrow/CSV to object storage (`s3://bucket/staging/<dag_id>/<run_id>/<task_id>.parquet`) or a warehouse staging table, and return only a small dict (`{"uri": "...", "row_count": 12450, "sha256": "..."}`, `< 4 KB`).
- **Retention:** Schedule metadata DB cleanup (`airflow db clean` on 2.10 / retention policy on 3.0+) and object-storage lifecycle expiration (e.g., 14–30 days for staging artifacts).

---

## 4. Structured Logging & Actionable Alerting

### Canonical JSON Log Contract

Emit one-line JSON records from every task (and from `systemd` scripts) so logs are queryable across Datadog, Loki, CloudWatch, or `jq`:

```json
{
  "ts": "2026-12-22T06:14:22.418Z",
  "level": "INFO",
  "event": "stage_complete",
  "pipeline_id": "daily_orders_refresh",
  "run_id": "scheduled__2026-12-21T06:00:00+00:00",
  "task_id": "stage_orders",
  "partition_key": "2026-12-21",
  "attempt": 1,
  "duration_ms": 18420,
  "row_count": 12450,
  "artifact_uri": "s3://warehouse-staging/orders/dt=2026-12-21/part-000.parquet",
  "git_sha": "a1b2c3d"
}
```

### Alert Severity Tiers & Fatigue Prevention

| Tier | Trigger | Routing | Required Action |
|---|---|---|---|
| **Sev1 (Page now)** | Tier-1 customer/revenue pipeline SLA breached or data corruption published | PagerDuty / On-call phone | Immediate acknowledgement (< 15m) |
| **Sev2 (Urgent Slack/Ops)** | Hard failure after retries exhausted on business-critical daily pipeline; queue starvation | Dedicated `#data-alerts` channel | Triage during business hours / before SLA window |
| **Sev3 (Digest / Ticket)** | Volume warning, duration drift > 1.5x p95, elevated retry rate | Daily digest / Jira ticket | Scheduled maintenance; never wake on-call |

**Anti-fatigue rules:**
1. **Never alert on retry attempt 1** of a transient error—alert only on final failure or SLA risk.
2. **Deduplicate & group** using a deterministic key `(pipeline_id, partition_key, error_class)` with a cooldown/silencing window (e.g., 30–60 minutes) so 100 failed downstream tasks trigger **one** root-cause alert, not 100 pages.
3. **Every alert payload MUST contain:** `pipeline_id`, `task_id`, `partition_key` / `data_interval`, `run_id`, concise root-cause error snippet (redacted of PII/secrets), downstream business impact, direct log/UI URL, and **runbook URL**.

---

## 5. Failure Recovery & Backfill Runbook Checklist

### Pre-Flight Checklist (Before Any Clear or Backfill)

1. **Confirm `catchup=False`** on scheduled DAGs so unpausing or redeploying never unleashes years of unintended runs.
2. **Verify write idempotency** for every affected stage (partition overwrite, `DELETE + INSERT` in one transaction, or `MERGE` on natural key). If a stage appends blindly, fix idempotency first (`data-pipeline-engineering`).
3. **Trace downstream cascade:** Clearing task A with `downstream=True` re-runs B, C, and D. Confirm whether downstream consumers (e.g., email triggers, external webhooks, incremental ML feature tables) can safely replay or must be skipped/gated.
4. **Bound concurrency & blast radius:** Set `max_active_runs` (e.g., 1–3) and warehouse pool limits before launching a multi-week backfill so historical jobs do not starve live production schedules.
5. **Run a 1-partition dry-run / canary** on the oldest or most anomalous date, inspect row counts and latency, and only then launch the full range.

### Platform-Specific Backfill Commands

- **Apache Airflow 3.0+ (scheduler-managed backfill):**
  ```bash
  airflow backfill create \
    --dag-id daily_orders_refresh \
    --from-date 2026-12-01 \
    --to-date 2026-12-10 \
    --reprocess-behavior failed \
    --max-active-runs 2
  ```
- **Apache Airflow 2.10 (CLI backfill):**
  ```bash
  airflow dags backfill \
    --start-date 2026-12-01 \
    --end-date 2026-12-10 \
    --reset-dagruns \
    --max-active-runs 2 \
    daily_orders_refresh
  ```
- **Dagster 1.x (partitioned asset backfill):**
  ```bash
  dagster asset materialize \
    -m my_project.definitions \
    --select "daily_orders+" \
    --partition-range "2026-12-01...2026-12-10"
  ```
- **Prefect 3.x (bounded parameterized backfill):** Trigger deployment runs sequentially or via a concurrency-limited wrapper script passing explicit `partition_date` values from the target range rather than mutating wall-clock schedules.

### Post-Recovery Verification

- Confirm all cleared/backfilled partitions show `SUCCESS` with zero skipped quality checks.
- Re-run freshness and volume reconciliation queries across the full repaired date range (`MIN(dt)`, `MAX(dt)`, daily row counts, duplicate PK check = 0).
- Document root cause, affected partitions, and preventive action (e.g., tighter timeout, new volume guard, or switched sensor mode) in the incident log.
