---
name: pipeline-orchestration-and-observability
description: Design, implement, and troubleshoot scheduled data and ML pipelines across cron/systemd, Apache Airflow (2.10 and 3.0+), Prefect 3.x, and Dagster 1.x, plus end-to-end pipeline observability (freshness SLAs, volume anomalies, execution health, structured logging, actionable alerting, and safe backfills). Activate when selecting an orchestrator, authoring DAGs/flows/assets, fixing sensor slot starvation or XCom OOMs, designing retry/timeout policies, or planning failure recovery. Hand off core ingestion/CDC/idempotency logic to data-pipeline-engineering, schema assertion suites to data-quality-and-validation, warehouse schema design to data-modeling-and-warehousing, and online ML model drift to model-serving-and-monitoring.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-engineering
---

# Pipeline Orchestration and Observability

Select the smallest viable scheduling architecture, implement reliable dependency graphs with platform-accurate execution semantics, instrument the four pillars of pipeline observability, and build deterministic recovery and backfill procedures.

## Scope & Handoffs

- **In scope:** Minimalist Gate (`cron`/`systemd` vs. orchestrator), Apache Airflow 2.10/3.0+, Prefect 3.x, and Dagster 1.x execution semantics, task granularity, dynamic fan-out, concurrency/pools, retry/timeout/circuit-breaker design, freshness/volume/execution-health telemetry, structured logging, alert deduplication, and clear/backfill recovery.
- **Hand off to adjacent skills:**
  - `data-pipeline-engineering` for ingestion idempotency keys, CDC/watermarking, partitioning schemes, and raw-to-staged data writes.
  - `data-quality-and-validation` for Pandera, Great Expectations, or dbt schema/data-contract assertions invoked inside tasks or asset checks.
  - `data-modeling-and-warehousing` for star schemas, SCD Type 2 tables, and warehouse clustering/partitioning.
  - `python-data-science-engineering` for packaging Python task modules, typing, and vectorized transforms.
  - `model-serving-and-monitoring` for online inference latency and ML concept/feature drift monitoring.

## When to Activate

- Choosing between `cron`/`systemd` timers, Airflow, Prefect, or Dagster for a recurring pipeline.
- Authoring or refactoring DAGs, TaskFlow tasks, Prefect flows/transactions, or Dagster assets/partitions.
- Diagnosing Airflow worker slot starvation, XCom OOMs, off-by-one logical-date/data-interval bugs, zombie tasks, or scheduler lag.
- Designing retry backoff, failure classification, timeouts, pools, or backfill and clear-and-rerun procedures.
- Implementing freshness SLAs, volume anomaly checks, structured JSON logs, and low-noise alerting with runbooks.

## Prerequisites & Initial Inspection

Before writing orchestration code or proposing infrastructure, inspect the runtime environment:

1. **Check installed orchestrator & Python versions** (Airflow 2.10 vs. 3.0+ and Dagster/Prefect minor versions change imports and CLI flags):
   ```bash
   python --version
   airflow version 2>/dev/null || true
   python -c "import prefect; print('prefect', prefect.__version__)" 2>/dev/null || true
   python -c "import dagster; print('dagster', dagster.__version__)" 2>/dev/null || true
   ```
2. **Audit compute & scheduler resources:** CPU cores, RAM, disk space for staging artifacts, executor type (`LocalExecutor`, `CeleryExecutor`, `KubernetesExecutor`), worker slot count, metadata DB backend (never run production Airflow on SQLite), and existing `systemd`/`cron` units.
3. **Confirm data & operational contracts:** Target freshness SLA (e.g., data landed by 07:00 UTC), write idempotency (confirmed via `data-pipeline-engineering`), acceptable backfill window, and on-call alert channel.

## Decision-Making Framework

Always pass the **Minimalist Gate** first: if a workload is 1–3 independent scripts with no cross-job DAG dependencies, no partition backfill UI needs, and no multi-team lineage requirements, **`systemd` timer (or `cron`) + `flock` lockfile + timeout + structured JSON logs + `OnFailure=` alert hook** beats operating an orchestrator cluster.

Never assume Airflow, Prefect, and Dagster share execution semantics—their mental models differ fundamentally. Open [references/orchestrator-semantics-comparison.md](references/orchestrator-semantics-comparison.md) for the full comparison matrix, Airflow 2.10 vs. 3.0+ migration details, and sizing math.

| Platform | Best-Fit Conditions | Unsuitable When | Core Execution Semantics | Key Operational Trade-Off |
|---|---|---|---|---|
| **cron / systemd timer + `flock`** | 1–3 simple scripts, single host, low operational budget, linear execution | Multi-stage branching DAGs, partition backfills, cross-team lineage, distributed retries | Wall-clock trigger; OS process exit code; manual lockfile prevents overlap | Near-zero RAM/ops overhead, but no built-in DAG state UI or dependency backfill |
| **Apache Airflow (2.10 / 3.0+)** | Mature multi-team batch schedules, rich provider ecosystem, strict interval-based backfills | Sub-second streaming, dynamic per-row micro-tasks, tiny 1-script teams | Schedule/DAG-centric; runs at **end of data interval** (`data_interval_start`..`end`); Airflow 3.0 adds `airflow.sdk` & decoupled Task Execution API | Industry standard with strong pools/SLAs, but heaviest control plane (scheduler + webserver/API + triggerer + metadata DB) |
| **Prefect 3.x** | Dynamic Pythonic workflows, event-driven triggers, fast iteration, transactional rollback needs | Teams requiring strict SQL/asset lineage graphs as the primary abstraction | Dynamic Python `@flow`/`@task`; `transaction()` rollbacks; declarative `cache_policy`; event automations | Low friction and native Python control flow; less opinionated about data-asset partitioning than Dagster |
| **Dagster 1.x** | Asset-centric analytics/ML platforms, partitioned tables, built-in lineage & data checks | Ad-hoc imperative ops scripts unrelated to materialized data assets | Software-Defined Assets (`@asset`); partition-aware lineage; IO Managers; `@asset_check` & freshness checks | Best-in-class asset lineage and partition backfills; requires modeling pipelines around materialized assets |

## Step-by-Step Workflow

1. **Apply the Minimalist Gate:** Verify whether a hardened `systemd` timer + `flock` solves the requirement. Escalate to Airflow, Prefect, or Dagster only when dependency graphs, distributed retries, partition backfills, or lineage observability justify the operational footprint.
2. **Design Graph Granularity & Artifact Contracts:** Keep tasks at the logical stage/partition boundary (typically 1–30 minutes runtime). Avoid micro-tasks per row (scheduler overhead dominates) and 10-hour monoliths (huge failure blast radius). Pass **storage URIs/partition keys**, never raw DataFrames, between tasks.
3. **Encode Execution Semantics & Concurrency Limits:** Set `catchup=False` by default on scheduled DAGs; bind external waits to `mode="reschedule"` or `deferrable=True`; cap database/API concurrency via pools or concurrency keys; set explicit `execution_timeout` / `timeout_seconds` on every task.
4. **Classify Failures & Configure Retries:** Retry **only** transient failures on idempotent operations using exponential backoff + jitter. Fail fast (`retries=0` or explicit `retry_condition_fn`) on deterministic schema, auth, or HTTP 4xx errors. Never blind-retry non-idempotent writes without an idempotency key or transaction rollback.
5. **Instrument the Four Observability Pillars:** Measure (a) **Freshness** (data-timestamp lag vs. SLA), (b) **Volume** (row/byte counts vs. rolling baseline & zero-row guards), (c) **Schema/Quality** (blocking contract checks), and (d) **Execution Health** (duration drift, queue wait, retry spikes, failure rate). Open [references/observability-slas-and-recovery.md](references/observability-slas-and-recovery.md) for threshold matrices and alert contracts.
6. **Verify Recovery & Backfill Mechanics:** Document exact clear-and-rerun blast radius, run a dry-run backfill on a bounded historical partition, and confirm structured logs carry correlation/run IDs and alerts link to a concrete runbook.

## Technical Implementation

See [examples/orchestrated-pipeline-patterns.md](examples/orchestrated-pipeline-patterns.md) for complete, executable side-by-side implementations (including the `systemd` + `flock` minimalist baseline and full production modules).

### Apache Airflow (2.10 & 3.0+ TaskFlow, URI Passing, Reschedule Sensor)

```python
from datetime import datetime, timedelta
from pathlib import Path
try:
    from airflow.sdk import PokeReturnValue, dag, get_current_context, task  # Airflow 3.0+ Task SDK
except ImportError:
    from airflow.decorators import dag, task  # Airflow 2.10 fallback
    from airflow.operators.python import get_current_context
    from airflow.sensors.base import PokeReturnValue

@dag(
    dag_id="daily_orders_refresh",
    schedule="0 6 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 3, "retry_delay": timedelta(minutes=2), "retry_exponential_backoff": True,
                  "max_retry_delay": timedelta(minutes=20), "execution_timeout": timedelta(minutes=30)},
)
def daily_orders_refresh():
    @task.sensor(poke_interval=60, timeout=3600, mode="reschedule")
    def wait_for_landing_file() -> PokeReturnValue:
        marker = Path(f"/mnt/landing/orders/dt={get_current_context()['ds']}/_SUCCESS")
        return PokeReturnValue(is_done=marker.exists(), xcom_value=str(marker.parent))

    @task(pool="warehouse_writes", retries=2)
    def stage_and_return_uri(landing_dir: str) -> dict[str, object]:
        # Write Parquet to object storage; pass ONLY small metadata/URI via XCom (never DataFrames)
        out_uri = f"s3://warehouse-staging/orders/dt={get_current_context()['ds']}/part-000.parquet"
        return {"uri": out_uri, "source": landing_dir, "row_count": 12450, "run_id": get_current_context()["run_id"]}

    stage_and_return_uri(wait_for_landing_file())
```

### Prefect 3.x (Selective Retries, Caching, Transactional Rollback)

```python
from datetime import timedelta
from prefect import flow, task, get_run_logger
from prefect.cache_policies import INPUTS, TASK_SOURCE
from prefect.tasks import exponential_backoff
from prefect.transactions import transaction

def is_transient_error(_task, _params, state) -> bool:
    exc = state.result(raise_on_failure=False)
    return not isinstance(exc, (ValueError, KeyError, PermissionError))  # fail fast on deterministic bugs

@task(retries=3, retry_delay_seconds=exponential_backoff(backoff_factor=10),
      retry_condition_fn=is_transient_error, cache_policy=INPUTS + TASK_SOURCE,
      cache_expiration=timedelta(hours=12), timeout_seconds=600)
def stage_partition(partition_date: str) -> str:
    return f"/data/staging/orders_{partition_date}.parquet"

@stage_partition.on_rollback
def cleanup_staged_file(txn) -> None:
    get_run_logger().warning("Rolling back staged artifact for key=%s", txn.get("staged_uri"))

@flow(name="daily-orders-prefect")
def daily_orders_flow(partition_date: str) -> None:
    with transaction() as txn:
        uri = stage_partition(partition_date)
        txn.set("staged_uri", uri)
```

### Dagster 1.x (Partitioned Software-Defined Asset + Blocking Check)

```python
import dagster as dg

daily_parts = dg.DailyPartitionsDefinition(start_date="2026-01-01")

@dg.asset(partitions_def=daily_parts)
def daily_orders(context: dg.AssetExecutionContext) -> str:
    uri = f"s3://warehouse-curated/orders/dt={context.partition_key}/data.parquet"
    context.add_output_metadata({"partition": context.partition_key, "uri": uri})
    return uri

@dg.asset_check(asset=daily_orders, blocking=True)
def daily_orders_volume_ok(daily_orders: str) -> dg.AssetCheckResult:
    row_count = 12450  # replace with actual Parquet/warehouse count query
    return dg.AssetCheckResult(passed=row_count > 0, metadata={"row_count": row_count, "uri": daily_orders})
```

### Minimalist Gate (`flock` + Structured JSON Logging)

```bash
# Single-host cron/systemd guard: prevent overlap (-n), hard timeout, structured log capture
flock -n /run/lock/daily_orders.lock timeout --kill-after=30s 900s \
  /opt/venv/bin/python -m pipelines.daily_orders --log-format json
```

## Validation & Quality Assurance

Run automated checks before deploying or modifying any scheduled pipeline:

- **DAG / graph integrity & parse budget:** Verify zero import errors, zero cycles, and Airflow `DagBag` parse time `< 2s` per file (`pytest` importing DAGs/definitions and asserting `len(dagbag.import_errors) == 0`).
- **Idempotency replay test:** Execute the exact same `data_interval_start` / `partition_key` twice in staging and assert identical target row counts and checksums (zero duplicate rows).
- **Retry classification test:** Unit-test that transient errors trigger backoff retries while deterministic `ValueError`/schema/4xx errors fail on attempt 1.
- **Observability & alert smoke test:** Verify structured JSON logs contain `run_id`, `pipeline_id`, `task_id`, `partition_key`, `attempt`, and `duration_ms`, and confirm a synthetic SLA breach routes once with deduplication and a valid runbook URL.
- **Backfill dry-run:** Run a bounded 1–2 day historical backfill against staging (`airflow backfill create --dry-run` on 3.0+, or `--dry-run` / staging partition on 2.10/Dagster) before touching production ranges.

## Failure Modes & Troubleshooting

Consult [references/observability-slas-and-recovery.md](references/observability-slas-and-recovery.md) for the full diagnostic matrix, retry table, and recovery runbook checklist.

| Symptom | Root Cause | Immediate Fix & Prevention |
|---|---|---|
| All Airflow tasks stuck in `queued` while sensors run | Blocking `mode="poke"` sensors occupy every worker slot (deadlock) | Switch sensors to `mode="reschedule"` or `deferrable=True` (Triggerer); isolate sensors in a dedicated pool |
| Worker OOMKill or sluggish Airflow UI / metadata DB | Passing large DataFrames or raw payloads (>1 MB) via XCom | Write Parquet/JSON to object storage or shared disk; pass only URI + small summary metrics in XCom |
| Daily job processes "yesterday" or misses latest day | Misunderstanding Airflow interval-end execution (`logical_date` = interval start; run fires at `data_interval_end`) | Use explicit `data_interval_start` / `data_interval_end` bounds; never use `datetime.now()` for partition filters |
| Duplicate rows or double external charges after retry | Blind retries enabled on non-idempotent append/POST operations | Enforce idempotency keys / partition overwrite (`data-pipeline-engineering`) or set `retries=0` with transaction rollback |
| Endless retry loops on broken upstream schema | Generic `retries=5` catches deterministic `ValueError`/4xx/schema errors | Fail fast on non-transient errors (`retry_condition_fn` in Prefect, explicit exception handling/circuit breaker in Airflow/Dagster) |
| Team ignores real outages (alert fatigue) | Paging on every transient attempt 1 failure without deduplication | Alert only after final retry exhaustion or SLA breach; deduplicate by `(pipeline_id, partition_key, error_class)` |

## Performance & Resource Optimization

- **Zero top-level I/O in DAG files:** Airflow parses DAG files every ~30 seconds; never run DB queries, HTTP requests, or heavy pandas/PyTorch imports at module top level—defer them inside `@task` bodies.
- **Task granularity sweet spot:** Target 1–30 minute units of work. Splitting 100k rows into 100k tasks saturates the scheduler/DB; cramming 15 stages into one 10-hour task destroys partial restartability.
- **Concurrency & blast-radius bounds:** Always bound `max_active_runs`, `max_active_tasks`, Airflow `pool` slots (especially for warehouse/API quotas), Prefect concurrency limits, or Dagster tag concurrency limits; cap dynamic fan-out (`.expand()`) to prevent scheduler memory spikes.
- **Deferrable triggers over polling:** For long waits (>5 minutes) across dozens of concurrent runs, use Airflow deferrable operators (`deferrable=True` on async Triggerer) instead of worker-bound polling.

## Security, Privacy & Responsible Engineering

- **Secrets management:** Store DB credentials, API tokens, and cloud keys in dedicated secrets backends (Airflow Connections/Secrets Backend, Prefect Secret blocks, Dagster `EnvVar`/Vault)—never hardcode secrets in DAGs, default args, or XComs.
- **Zero PII in telemetry:** Never log raw customer rows, credentials, or sensitive query parameters in structured logs, XCom payloads, or Slack/PagerDuty alert messages; log row counts, hashed IDs, and partition URIs only.
- **Least-privilege execution & auditability:** Scope worker IAM/DB roles per pipeline (read-only staging vs. scoped schema write), restrict manual backfill/clear permissions in production, and record who triggered manual overrides alongside `run_id` and `git_sha`.

## Output Expectations

Every orchestration or observability deliverable produced with this skill should provide:
1. **Architecture Justification:** Explicit Minimalist Gate evaluation and rationale for the chosen platform (or why no orchestrator is needed).
2. **Runnable Pipeline Specification:** Version-checked DAG/flow/asset code with explicit schedules, partition/interval bounds, concurrency limits, timeouts, and URI-based state passing.
3. **Retry & Observability Contract:** Failure-classification policy, freshness/volume/schema/health metrics, structured log schema, and severity-tiered alert rules with deduplication keys.
4. **Recovery & Backfill Plan:** Exact CLI commands, clear-and-rerun downstream impact, and idempotency verification steps.

## References

- **[references/orchestrator-semantics-comparison.md](references/orchestrator-semantics-comparison.md)** — Open when selecting a platform, comparing Airflow 2.10 vs. 3.0+ (`airflow.sdk`, Task Execution API, backfills), Prefect 3.x transactions/caching, Dagster 1.x assets/partitions, or sizing pools and task granularity.
- **[references/observability-slas-and-recovery.md](references/observability-slas-and-recovery.md)** — Open when defining freshness/volume/schema alert thresholds, classifying transient vs. deterministic retries, diagnosing sensor starvation or XCom bloat, or writing recovery/backfill runbooks.
- **[examples/orchestrated-pipeline-patterns.md](examples/orchestrated-pipeline-patterns.md)** — Open when implementing production templates side-by-side: `systemd` + `flock` minimalist job, Airflow TaskFlow DAG, Prefect 3.x transactional flow, and Dagster 1.x partitioned `@asset` + `@asset_check`.
- **Official Documentation:** [Apache Airflow Docs](https://airflow.apache.org/docs/), [Prefect 3 Docs](https://docs.prefect.io/), [Dagster Docs](https://docs.dagster.io/), [systemd.timer Manual](https://www.freedesktop.org/software/systemd/man/systemd.timer.html).
