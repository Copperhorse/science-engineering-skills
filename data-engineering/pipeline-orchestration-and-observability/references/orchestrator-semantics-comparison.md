# Orchestrator Semantics Comparison & Selection Guide

Never assume Apache Airflow, Prefect, and Dagster share execution, scheduling, or state-passing semantics. Misapplying one platform's mental model to another causes silent off-by-one data windows, worker deadlocks, metadata database bloat, and broken backfills.

---

## 1. The Minimalist Gate: When NOT to Deploy an Orchestrator

Deploying a multi-service orchestrator (scheduler, API/webserver, triggerer, metadata DB, worker pool) introduces ongoing operational cost, upgrade risk, and failure modes. Stay on **`systemd` timers (or `cron`) + `flock` + structured JSON logging + failure hook** when ALL of the following hold:

| Criterion | Minimalist (`systemd` / `cron` + `flock`) Sufficient | Escalate to Orchestrator |
|---|---|---|
| **Job count & topology** | 1–5 mostly linear scripts; no complex fan-out/fan-in DAGs | >5 interdependent jobs, branching, dynamic mapping, or cross-team DAGs |
| **Compute footprint** | Fits on a single VM/container with predictable RAM/CPU | Needs distributed workers, heterogeneous GPU/CPU queues, or Kubernetes pod isolation |
| **Backfills & partitions** | Rare manual CLI reruns (`--date 2026-12-01`) | Frequent multi-partition historical backfills with dependency-order replay and UI tracking |
| **Observability & lineage** | Structured logs + dead-man's-switch / `OnFailure=` alert suffice | Needs centralized run history UI, cross-dataset lineage, SLA lag dashboards, or team RBAC |
| **Failure recovery** | Re-running the entire 2-minute script is cheap and idempotent | Long multi-stage jobs where restarting from failed stage N saves hours |

**Hard rule:** Never deploy a multi-node Kubernetes Airflow cluster for a single 2-minute daily Python script. Harden the single script with `flock -n`, `timeout`, idempotent writes, JSON logs, and a dead-man's-switch alert first.

---

## 2. Execution-Semantics Matrix

| Dimension | `cron` / `systemd` timer | Apache Airflow 2.10 | Apache Airflow 3.0+ | Prefect 3.x | Dagster 1.x |
|---|---|---|---|---|---|
| **Primary abstraction** | OS command / unit file | DAG of Operators / `@task` | DAG + Assets (`airflow.sdk`) | Dynamic Python `@flow` / `@task` | Software-Defined Assets (`@asset`) |
| **Scheduling model** | Wall-clock trigger | Interval-end trigger (cron/timetable) or Dataset | Interval-end / Asset-driven / Event-driven | Cron/Interval/RRule deployments & Event Automations | Schedules, Sensors, or Declarative Automation |
| **Time-window semantics** | None built-in (must pass date explicitly) | Runs at `data_interval_end`; `logical_date` = `data_interval_start` | Same interval semantics; `execution_date` removed; optional `logical_date` for manual/asset runs | Wall-clock run time + explicit flow parameters | Explicit `PartitionsDefinition` (`context.partition_key`, `partition_time_window`) |
| **Worker-to-DB coupling** | None | Tasks historically could import ORM / query metadata DB | **Decoupled:** Task Execution API over HTTP; direct MetaDB access from tasks restricted | Workers talk to Prefect Server/Cloud via REST API | Run workers report events via GraphQL/instance storage |
| **State / data passing** | Files / DB tables | XCom (metadata DB JSON/small refs) + Object Storage URIs | XCom via Task SDK + Object Storage URIs (small refs only) | Python return values + configurable Result Storage / Cache | IO Managers (load/store assets cleanly) or explicit URIs |
| **Dynamic branching** | Shell / Python `if` | `@task.branch`, `.expand()` dynamic task mapping | `@task.branch`, `.expand()` via `airflow.sdk` | Native Python `if`/`for` loops and `.submit()` | Dynamic partitions (`DynamicPartitionsDefinition`) & `@graph_asset` |
| **Transactions / rollback** | Manual in script | None native (implement idempotent staging + swap) | None native (implement idempotent staging + swap) | Native `with transaction():` + `@task.on_rollback` hooks | Asset checks (`blocking=True`) + IO Manager atomic writes |
| **Backfill mechanism** | Manual loop script | `airflow dags backfill` (local CLI scheduler loop) | `airflow backfill create` (first-class scheduler-managed DB object + UI/API) | Scripted/UI deployment runs with parameterized date ranges | First-class Partition Backfill UI/CLI with partition mapping & concurrency |
| **Minimum prod footprint** | 0 extra services (~0 MB RAM) | Scheduler + Webserver + Triggerer + Postgres (~2–4 GB+ RAM) | Scheduler + API Server + DAG Processor + Triggerer + Postgres (~2–4 GB+ RAM) | Prefect Server + Postgres + Worker (or Prefect Cloud + lightweight Worker, ~256–512 MB RAM) | Dagster Webserver + Daemon + Postgres (~1–2 GB RAM) |

---

## 3. Deep Dive: Platform-Specific Semantics & Gotchas

### 3.1 Apache Airflow 2.10 vs. 3.0+

1. **Interval-End Execution (Most Common Bug):**
   - A DAG with `schedule="0 6 * * *"` (daily at 06:00 UTC) and `start_date=datetime(2026, 1, 1)` does **not** run at `2026-01-01 06:00 UTC` for Jan 1's full day. The run covering `[2026-01-01 06:00, 2026-01-02 06:00)` triggers at `2026-01-02 06:00 UTC` with `data_interval_start = 2026-01-01T06:00:00Z` and `data_interval_end = 2026-01-02T06:00:00Z`.
   - **Rule:** Always filter source queries using `[data_interval_start, data_interval_end)` (or `ds` when aligned with midnight UTC), **never** `datetime.now()` or `CURRENT_DATE`. Using wall-clock time breaks every historical backfill and late retry.
2. **Airflow 2.10 vs. 3.0+ API & Architecture Differences:**
   - **Task SDK (`airflow.sdk`):** Airflow 3.0 moves task authoring (`dag`, `task`, `get_current_context`, `Asset`, `Variable`) into `airflow.sdk` and isolates workers behind the **Task Execution API**. Legacy code that imports `airflow.models.DagRun` or opens a SQLAlchemy session against the metadata DB inside a task fails in Airflow 3.0+.
   - **Removed deprecated parameters:** `schedule_interval` and `timetable` were unified into `schedule`; `execution_date` was removed in favor of `logical_date` and `data_interval_start`/`data_interval_end`.
   - **Backfills:** Airflow 2.10 used `airflow dags backfill -s ... -e ...` (blocking local process). Airflow 3.0 introduces `airflow backfill create --dag-id ... --from-date ... --to-date ... --reprocess-behavior ... --max-active-runs ...`, persisted as a scheduler-managed object visible in the UI.
   - **Standard providers:** Core operators/sensors (e.g., `FileSensor`, `PythonOperator`, `BashOperator`) migrated toward `airflow.providers.standard.*` in Airflow 3.x. Check installed version before importing.
3. **XCom Size Limits:**
   - XCom values serialize into the metadata database (`TEXT`/`BYTEA`/`LONGBLOB`: ~64 KB practical safety cap on MySQL `BLOB`, and severe scheduler/UI degradation above ~1 MB even on PostgreSQL).
   - **Rule:** XCom is strictly a **control-plane metadata channel** (URIs, partition keys, row counts, checksums—target `< 4 KB` per payload). Store datasets in object storage (S3/GCS/MinIO) or a staging warehouse table and pass only the URI.

### 3.2 Prefect 3.x

1. **Dynamic Python Runtime:**
   - Flows are ordinary Python functions decorated with `@flow`; branches, loops, and exception handling use standard Python without static DAG-parsing constraints.
   - Use `.submit()` with a `ThreadPoolTaskRunner` (I/O-bound) or `DaskTaskRunner`/`RayTaskRunner` (distributed compute) for parallel fan-out.
2. **Transactions & Rollbacks:**
   - Wrap multi-step side effects in `with transaction() as txn:`. Register compensating actions with `@my_task.on_rollback` (which receives `txn`). If a downstream task fails, Prefect invokes rollback hooks in reverse order—even for upstream tasks that succeeded inside the transaction block.
3. **Declarative Caching & Selective Retries:**
   - Compose `cache_policy` from `INPUTS`, `TASK_SOURCE`, and `FLOW_PARAMETERS` (`INPUTS + TASK_SOURCE`) with `cache_expiration=timedelta(...)` so re-runs skip expensive unchanged stages safely.
   - Attach `retry_condition_fn(task, parameters, state) -> bool` alongside `retry_delay_seconds=exponential_backoff(backoff_factor=...)` so deterministic validation/4xx errors fail immediately without wasting retries.

### 3.3 Dagster 1.x

1. **Asset-Centric Lineage:**
   - Instead of describing *tasks that happen to write tables*, `@asset` declares *the data asset itself* (table, Parquet partition, trained model) and derives execution order from function argument dependencies (`def downstream_asset(upstream_asset):`).
2. **Partitions & Partition Mapping:**
   - Declare `DailyPartitionsDefinition`, `HourlyPartitionsDefinition`, or `MultiPartitionsDefinition`. Dagster tracks materialization status per partition key (`context.partition_key`) and supports `TimeWindowPartitionMapping` (e.g., 7-day rolling lookback) so backfills automatically recompute the exact affected downstream windows.
3. **IO Managers vs. Explicit URIs:**
   - IO Managers separate business logic from storage serialization. Keep IO Managers clean for medium datasets, or return lightweight URI/table metadata objects when delegating heavy SQL pushdown to DuckDB/PostgreSQL/Snowflake/dbt.
4. **Built-in Quality & Freshness:**
   - Attach `@asset_check(asset=..., blocking=True)` returning `AssetCheckResult(passed=..., metadata=...)` so failed quality gates halt downstream materialization.
   - Use `build_time_partition_freshness_checks` (for time-partitioned assets) or `build_last_update_freshness_checks` (for unpartitioned assets)—verify exact freshness policy APIs against `dagster.__version__` as Dagster 1.x evolves declarative automation.

---

## 4. Task Granularity & Concurrency Sizing

### Granularity Guidelines

| Anti-Pattern | Failure Mode | Target Sweet Spot |
|---|---|---|
| **Micro-tasks** (1 task per row or tiny <5s file, e.g., 50,000 mapped tasks) | Scheduler CPU spikes, metadata DB lock contention, container startup overhead > compute time | Batch into 1–30 minute partition/shard units (e.g., 10–100 parallel shards max per stage) |
| **Monolith task** (one 6–10 hour script doing extract + transform + load + notify) | Single transient error at hour 9 discards all work; impossible to retry one stage or isolate pools | Split at durable storage boundaries (Extract/Stage -> Validate -> Transform/Merge -> Publish/Verify) |

### Concurrency Controls by Platform

- **Airflow:**
  - `pool` + `pool_slots`: Cap concurrent connections to external APIs or warehouse write queues globally across all DAGs.
  - `max_active_runs`: Set `1` for stateful/incremental DAGs where overlapping intervals could race; increase only when partition writes are proven independent.
  - `max_active_tis_per_dag` / `max_active_tis_per_dagrun`: Bound `.expand()` dynamic fan-out so one backfill does not starve unrelated DAGs.
- **Prefect 3.x:** Global concurrency limits (`prefect gcl create ...`) and `concurrency("warehouse-writes", occupy=1)` context managers; work-pool concurrency limits per worker fleet.
- **Dagster 1.x:** `op_tags={"dagster/concurrency_key": "warehouse_writes"}` paired with instance concurrency limits, plus `BackfillPolicy.single_run()` vs. `BackfillPolicy.multi_run(max_partitions_per_run=...)` for large partition backfills.

---

## 5. Platform Selection Decision Checklist

1. **Does a single VM + `systemd` timer + `flock` + JSON logs meet all SLA and recovery requirements?** If yes, stop here.
2. **Is the organization already running a healthy, staffed Airflow/Prefect/Dagster platform?** Unless the existing platform fundamentally blocks the workload (e.g., streaming), reuse it before introducing a second orchestrator.
3. **Primary abstraction is analytical tables, partitions, dbt models, and asset lineage?** Prefer **Dagster 1.x**.
4. **Primary abstraction is dynamic Python ML/API workflows, lightweight deployment, event triggers, or transactional rollback?** Prefer **Prefect 3.x**.
5. **Primary requirement is broad enterprise connector coverage, strict calendar/interval schedules, and existing team familiarity?** Prefer **Apache Airflow (2.10 or 3.0+)**.
