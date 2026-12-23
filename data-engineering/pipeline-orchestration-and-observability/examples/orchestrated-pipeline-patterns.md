# Orchestrated Pipeline Patterns: Side-by-Side Production Examples

Four concise, modern, production-grade patterns for the same daily orders warehouse refresh (`06:00 UTC`, idempotent partition overwrite, freshness & volume telemetry, safe retries, and structured logging):

1. **Minimalist Gate:** `systemd` timer + `flock` + Python stdlib JSON logger (when no orchestrator is warranted).
2. **Apache Airflow (2.10 & 3.0+):** TaskFlow DAG with URI passing (zero DataFrames in XCom), `mode="reschedule"` sensor, pool limits, and deduplicated alerting.
3. **Prefect 3.x:** Resilient `@flow` + `@task` with exponential backoff, selective `retry_condition_fn`, `cache_policy`, and `transaction()` rollback.
4. **Dagster 1.x:** Partitioned Software-Defined Assets (`@asset`), blocking `@asset_check`, and built-in time-partition freshness checks.

---

## Pattern 0: Minimalist Gate (`systemd` Timer + `flock` + JSON Logging)

Use this instead of deploying Airflow/Prefect/Dagster when you have 1–3 independent scripts running on a single host.

### `/etc/systemd/system/daily-orders.service`

```ini
[Unit]
Description=Daily Orders Warehouse Refresh
OnFailure=pipeline-alert@%n.service

[Service]
Type=oneshot
User=dataops
EnvironmentFile=/etc/dataops/orders.env
TimeoutStartSec=900
ExecStart=/usr/bin/flock -n /run/lock/daily-orders.lock \
  /opt/dataops/venv/bin/python /opt/dataops/daily_orders.py
```

### `/etc/systemd/system/daily-orders.timer`

```ini
[Unit]
Description=Run Daily Orders Refresh at 06:00 UTC

[Timer]
OnCalendar=*-*-* 06:00:00 UTC
Persistent=true
RandomizedDelaySec=15

[Install]
WantedBy=timers.target
```

### `/opt/dataops/daily_orders.py` (Stdlib Structured Logging + Volume Guard)

```python
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone


def log_json(level: str, event: str, **fields: object) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "event": event,
        "pipeline_id": "daily_orders_minimal",
        **fields,
    }
    print(json.dumps(record, default=str), flush=True)


def run(partition_date: str) -> None:
    run_id = f"systemd__{partition_date}__{uuid.uuid4().hex[:8]}"
    t0 = time.monotonic()
    log_json("INFO", "run_started", run_id=run_id, partition_key=partition_date)

    # Replace with idempotent extract -> stage -> atomic partition replace
    row_count = int(os.environ.get("SIMULATED_ROWS", "12450"))
    if row_count <= 0:
        log_json("ERROR", "volume_guard_failed", run_id=run_id, partition_key=partition_date, row_count=row_count)
        sys.exit(2)  # Non-zero triggers systemd OnFailure= alert unit

    duration_ms = int((time.monotonic() - t0) * 1000)
    log_json("INFO", "run_succeeded", run_id=run_id, partition_key=partition_date,
             row_count=row_count, duration_ms=duration_ms)


if __name__ == "__main__":
    default_date = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    run(sys.argv[1] if len(sys.argv) > 1 else default_date)
```

---

## Pattern 1: Apache Airflow (2.10 & 3.0+ TaskFlow DAG)

Highlights:
- Version-aware import (`airflow.sdk` on 3.0+, fallback to `airflow.decorators` on 2.10).
- `mode="reschedule"` sensor prevents worker slot starvation (upgrade to `deferrable=True` when running Triggerer at scale).
- Passes **URI + tiny metadata dict** via XCom—never a DataFrame.
- Uses `data_interval_start` / `data_interval_end` (never `datetime.now()`), `catchup=False`, `pool`, `execution_timeout`, exponential backoff, and deduplicated failure alerting.

```python
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    from airflow.sdk import PokeReturnValue, dag, get_current_context, task  # Airflow 3.0+
except ImportError:
    from airflow.decorators import dag, task  # Airflow 2.10
    from airflow.operators.python import get_current_context
    from airflow.sensors.base import PokeReturnValue

logger = logging.getLogger("pipeline.daily_orders")


def on_task_failure(context: dict) -> None:
    ti = context["task_instance"]
    payload = {
        "severity": "Sev2",
        "dedup_key": f"{ti.dag_id}:{context['ds']}:{ti.task_id}",
        "dag_id": ti.dag_id,
        "task_id": ti.task_id,
        "run_id": context["run_id"],
        "partition_key": context["ds"],
        "try_number": ti.try_number,
        "error": repr(context.get("exception"))[:300],
        "runbook_url": "https://internal.example.org/runbooks/daily-orders-refresh",
    }
    # Route to Slack/PagerDuty webhook via Airflow Connection/Secrets Backend (never log PII/secrets)
    logger.error(json.dumps({"event": "pipeline_alert", **payload}))


@dag(
    dag_id="daily_orders_warehouse_refresh",
    schedule="0 6 * * *",  # Fires at end of daily interval (06:00 UTC)
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    dagrun_timeout=timedelta(hours=2),
    default_args={
        "owner": "data-platform",
        "retries": 3,
        "retry_delay": timedelta(minutes=2),
        "retry_exponential_backoff": True,
        "max_retry_delay": timedelta(minutes=20),
        "execution_timeout": timedelta(minutes=30),
        "on_failure_callback": on_task_failure,
    },
    tags=["warehouse", "tier-1"],
)
def daily_orders_warehouse_refresh():
    @task.sensor(
        poke_interval=60,
        timeout=3600,
        mode="reschedule",  # Releases worker slot between pokes
        pool="sensors_pool",
    )
    def wait_for_upstream_landing() -> PokeReturnValue:
        ctx = get_current_context()
        partition_date = ctx["data_interval_start"].strftime("%Y-%m-%d")
        marker = Path(f"/mnt/landing/orders/dt={partition_date}/_SUCCESS")
        return PokeReturnValue(is_done=marker.exists(), xcom_value=str(marker.parent))

    @task(pool="warehouse_writes")
    def extract_and_stage_uri(landing_dir: str) -> dict[str, object]:
        ctx = get_current_context()
        start_iso = ctx["data_interval_start"].isoformat()
        end_iso = ctx["data_interval_end"].isoformat()
        partition_date = ctx["data_interval_start"].strftime("%Y-%m-%d")

        # Write Parquet artifact to durable storage; return ONLY small metadata via XCom
        staged_uri = f"s3://warehouse-staging/orders/dt={partition_date}/orders.parquet"
        row_count = 12450  # Computed while writing Parquet
        logger.info(
            json.dumps({
                "event": "stage_complete",
                "run_id": ctx["run_id"],
                "partition_key": partition_date,
                "window": [start_iso, end_iso],
                "landing_dir": landing_dir,
                "staged_uri": staged_uri,
                "row_count": row_count,
            })
        )
        return {"staged_uri": staged_uri, "row_count": row_count, "partition_key": partition_date}

    @task(retries=0)  # Deterministic quality breach must fail fast—do NOT blind-retry
    def check_volume_and_freshness(stage_meta: dict[str, object]) -> dict[str, object]:
        row_count = int(stage_meta["row_count"])
        if row_count <= 0:
            raise ValueError(f"Zero-row volume guard failed for partition={stage_meta['partition_key']}")
        return stage_meta

    @task(pool="warehouse_writes", retries=2)
    def publish_warehouse_partition(validated_meta: dict[str, object]) -> None:
        # Execute idempotent partition swap / MERGE from validated_meta["staged_uri"]
        ctx = get_current_context()
        logger.info(
            json.dumps({
                "event": "publish_complete",
                "run_id": ctx["run_id"],
                "partition_key": validated_meta["partition_key"],
                "row_count": validated_meta["row_count"],
            })
        )

    landing = wait_for_upstream_landing()
    staged = extract_and_stage_uri(landing)
    validated = check_volume_and_freshness(staged)
    publish_warehouse_partition(validated)


daily_orders_warehouse_refresh()
```

---

## Pattern 2: Prefect 3.x (Resilient Transactional Flow)

Highlights:
- `retry_condition_fn` fails fast on deterministic `ValueError`/`PermissionError` while retrying transient I/O errors with `exponential_backoff`.
- `cache_policy=INPUTS + TASK_SOURCE` avoids re-extracting unchanged partitions on partial reruns.
- `with transaction():` + `@stage_orders_parquet.on_rollback` cleans up temporary staged files automatically if downstream validation or publish fails.

```python
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

from prefect import flow, get_run_logger, task
from prefect.cache_policies import INPUTS, TASK_SOURCE
from prefect.tasks import exponential_backoff
from prefect.transactions import transaction


class DeterministicDataError(ValueError):
    """Schema or volume contract violation that must never be retried."""


def retry_only_transient(_task, _parameters, state) -> bool:
    exc = state.result(raise_on_failure=False)
    if isinstance(exc, (DeterministicDataError, ValueError, KeyError, PermissionError)):
        return False
    return True


@task(
    retries=3,
    retry_delay_seconds=exponential_backoff(backoff_factor=15),
    retry_condition_fn=retry_only_transient,
    cache_policy=INPUTS + TASK_SOURCE,
    cache_expiration=timedelta(hours=12),
    timeout_seconds=600,
)
def stage_orders_parquet(partition_date: str, staging_root: str = "/tmp/orders_staging") -> dict[str, object]:
    logger = get_run_logger()
    out_path = Path(staging_root) / f"dt={partition_date}" / "orders.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"PAR1_EXAMPLE_PAYLOAD")  # Replace with real Polars/DuckDB Parquet write
    meta = {"staged_uri": str(out_path), "row_count": 12450, "partition_key": partition_date}
    logger.info(json.dumps({"event": "stage_complete", **meta}))
    return meta


@stage_orders_parquet.on_rollback
def cleanup_staged_parquet(txn) -> None:
    logger = get_run_logger()
    staged_uri = txn.get("staged_uri")
    if staged_uri:
        path = Path(staged_uri)
        if path.exists():
            path.unlink()
            logger.warning(json.dumps({"event": "rollback_deleted", "staged_uri": staged_uri}))


@task(retries=0, timeout_seconds=120)
def validate_and_publish(stage_meta: dict[str, object], min_expected_rows: int = 100) -> dict[str, object]:
    logger = get_run_logger()
    row_count = int(stage_meta["row_count"])
    if row_count < min_expected_rows:
        raise DeterministicDataError(
            f"Volume anomaly: got {row_count} rows (< {min_expected_rows}) for {stage_meta['partition_key']}"
        )
    # Idempotent warehouse partition replace goes here
    logger.info(json.dumps({"event": "publish_complete", **stage_meta}))
    return stage_meta


@flow(name="daily-orders-prefect-refresh", log_prints=False)
def daily_orders_flow(partition_date: str) -> dict[str, object]:
    with transaction() as txn:
        meta = stage_orders_parquet(partition_date)
        txn.set("staged_uri", meta["staged_uri"])
        return validate_and_publish(meta)
```

---

## Pattern 3: Dagster 1.x (Partitioned `@asset` + Blocking `@asset_check` + Freshness)

Highlights:
- Explicit `DailyPartitionsDefinition` makes historical backfills first-class and partition-aware.
- `@asset_check(blocking=True)` halts downstream curated assets if volume or schema checks fail.
- `build_time_partition_freshness_checks` enforces a daily freshness deadline (`08:00 UTC`) declaratively.

```python
from __future__ import annotations

import dagster as dg

daily_partitions = dg.DailyPartitionsDefinition(start_date="2026-01-01")


@dg.asset(
    partitions_def=daily_partitions,
    op_tags={"dagster/concurrency_key": "warehouse_writes"},
    retry_policy=dg.RetryPolicy(
        max_retries=3,
        delay=30,
        backoff=dg.Backoff.EXPONENTIAL,
        jitter=dg.Jitter.PLUS_MINUS,
    ),
    description="Idempotent daily staged orders Parquet partition.",
)
def staged_daily_orders(context: dg.AssetExecutionContext) -> dict[str, object]:
    partition_key = context.partition_key
    staged_uri = f"s3://warehouse-staging/orders/dt={partition_key}/orders.parquet"
    row_count = 12450  # Replace with actual extract/write count
    context.add_output_metadata({
        "partition_key": partition_key,
        "staged_uri": dg.MetadataValue.path(staged_uri),
        "row_count": row_count,
    })
    return {"partition_key": partition_key, "staged_uri": staged_uri, "row_count": row_count}


@dg.asset_check(
    asset=staged_daily_orders,
    blocking=True,
    description="Block downstream publish if daily partition has zero rows or anomalous drop.",
)
def staged_daily_orders_volume_check(staged_daily_orders: dict[str, object]) -> dg.AssetCheckResult:
    row_count = int(staged_daily_orders["row_count"])
    passed = row_count >= 100
    return dg.AssetCheckResult(
        passed=passed,
        severity=dg.AssetCheckSeverity.ERROR,
        metadata={
            "row_count": row_count,
            "partition_key": str(staged_daily_orders["partition_key"]),
            "staged_uri": str(staged_daily_orders["staged_uri"]),
        },
    )


@dg.asset(
    partitions_def=daily_partitions,
    op_tags={"dagster/concurrency_key": "warehouse_writes"},
    description="Curated daily orders warehouse table partition.",
)
def curated_daily_orders(
    context: dg.AssetExecutionContext,
    staged_daily_orders: dict[str, object],
) -> str:
    # Execute idempotent MERGE / partition overwrite from staged_daily_orders["staged_uri"]
    table_partition = f"analytics.daily_orders@dt={context.partition_key}"
    context.add_output_metadata({
        "source_uri": str(staged_daily_orders["staged_uri"]),
        "row_count": int(staged_daily_orders["row_count"]),
    })
    return table_partition


freshness_checks = dg.build_time_partition_freshness_checks(
    assets=[curated_daily_orders],
    deadline_cron="0 8 * * *",  # Partition must materialize by 08:00 UTC daily
)

defs = dg.Definitions(
    assets=[staged_daily_orders, curated_daily_orders],
    asset_checks=[staged_daily_orders_volume_check, *freshness_checks],
)
```
