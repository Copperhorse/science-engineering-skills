---
name: data-modeling-and-warehousing
description: Design and implement analytical schemas, dimensional models, and data warehouses or lakehouses. Covers OLTP 3NF normalization vs. OLAP Kimball star and snowflake schemas, strict grain declarations, transaction/snapshot/factless fact tables, measure additivity, conformed dimensions, surrogate keys, Slowly Changing Dimensions (SCD Types 0–6), medallion layering (bronze/silver/gold), open table formats (Iceberg, Delta, Parquet), and physical partitioning vs. clustering. Activate when designing warehouse tables, migrating OLTP to analytics, tracking historical dimension changes, or fixing double-counted metrics. Hand off query tuning to sql-engineering-and-query-optimization and ingestion orchestration to data-pipeline-engineering.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-engineering
---

# Data Modeling and Warehousing

## 1. Purpose & Scope

Design durable, unambiguous analytical data models that enforce exact business grain, preserve historical accuracy, and match storage layout to query patterns. Apply Kimball dimensional modeling, relational normalization where transactional integrity is required, medallion layering, and columnar/lakehouse physical optimization without introducing speculative infrastructure.

**Explicit Handoffs & Boundaries:**
- **Query plan tuning, indexes, CTEs, window SQL optimization:** hand off to `sql-engineering-and-query-optimization`.
- **Incremental ingestion, CDC mechanics, idempotent loaders, backfills:** hand off to `data-pipeline-engineering`.
- **DAG scheduling, retries, freshness SLAs, lineage alerting:** hand off to `pipeline-orchestration-and-observability`.
- **Automated schema contracts (Pandera, GX, dbt test suites):** hand off to `data-quality-and-validation`.
- **Initial table/file profiling and anomaly discovery:** start with `data-profiling-and-eda` when source semantics are unknown.
- **ML training feature definitions and temporal leakage audits:** coordinate with `feature-engineering` and `model-validation-and-data-leakage-audit`.

## 2. When to Activate

Activate this skill when the user asks to:
- Design a star schema, snowflake schema, data mart, or medallion warehouse (raw/bronze -> intermediate/silver -> marts/gold).
- Separate transactional OLTP (3NF/BCNF) schemas from analytical OLAP models.
- Declare fact table grain, classify additive vs. semi-additive vs. non-additive measures, or resolve fan-out/chasm traps.
- Model Slowly Changing Dimensions (SCD Types 0, 1, 2, 3, 4, or 6) and point-in-time historical ("as-was" vs. "as-is") reporting joins.
- Choose between a relational database, cloud data warehouse, data lake, or open-format lakehouse (Apache Iceberg, Delta Lake, Parquet).
- Select physical partitioning keys, clustering/sort keys, or compaction strategies for large analytical tables.

## 3. Prerequisites & Initial Inspection

Before designing tables or writing DDL, inspect the operational context and source data:
1. **Target engine & version:** Check SQL dialect and engine capabilities (e.g., PostgreSQL 15–17 `MERGE` and declarative partitioning, DuckDB/Parquet, Snowflake, BigQuery, Iceberg/Delta). Run `SELECT version();` or inspect config files first.
2. **Workload & volume profile:** Measure or estimate daily row growth, table size (GB/TB), retention window, concurrency, and read vs. write ratio. Do not introduce a lakehouse or warehouse cluster if a single-node PostgreSQL or DuckDB + Parquet setup handles the workload cleanly.
3. **Source keys & mutability:** Verify primary keys, natural business key stability (can IDs be recycled?), soft-delete conventions, timezone standardization (enforce UTC), and upstream update semantics (append-only events vs. in-place mutable state).
4. **Downstream query patterns:** Identify the top 5–10 analytical questions, required filters (`date`, `tenant_id`, `region`), join dimensions, and whether historical state ("as-was" at transaction time) or current state ("as-is") is required.

## 4. Decision-Making Framework

### Architecture & Schema Selection

| Requirement / Workload | Recommended Pattern | Avoid When / Trade-off |
|---|---|---|
| High-concurrency CRUD, strict write integrity | **OLTP (3NF / BCNF)** | Slow for wide analytical scans; normalize to stop insert/update/delete anomalies. |
| BI dashboards, ad-hoc slicing, <100 TB structured SQL | **OLAP Star Schema** (Kimball) | Default analytical model; denormalized dimensions trade minor storage for fewer joins and simpler SQL. |
| Deep multi-level hierarchies, strict memory/storage ceiling | **Snowflake Schema** | Extra dimension joins hurt BI usability and query latency; normalize dimensions only when reuse or width genuinely demands it. |
| Multi-engine analytics (SQL + Spark/Polars/ML), raw + curated at TB+ scale | **Lakehouse** (Iceberg / Delta on Parquet) | Adds catalog, compaction, and vacuum ops; overkill below ~100 GB single-engine workloads. |
| Raw landing zone, immutable replay, unstructured assets | **Data Lake (Bronze)** | Never expose uncurated raw files directly to BI; promote through Silver/Gold contracts. |

### Fact Table Grain & Measure Additivity

| Fact Type | Grain Definition | Typical Measures & Additivity |
|---|---|---|
| **Transaction** | One row per atomic business event (e.g., 1 order line) | Quantities, amounts (**additive** across all dimensions); unit prices/rates (**non-additive**—never `SUM`). |
| **Periodic Snapshot** | One row per entity per fixed period (e.g., 1 SKU × warehouse × day) | Balances, inventory on hand, headcount (**semi-additive**—`SUM` across products/stores, NEVER across time). |
| **Accumulating Snapshot** | One row per lifecycle instance (e.g., 1 fulfillment order) | Milestone date keys (`ordered`, `shipped`, `delivered`) and lag durations (**updated in place** as milestones occur). |
| **Factless Fact** | One row per event or coverage pairing (no numeric measure) | Attendance, promotion eligibility; aggregate via `COUNT(*)` or `COUNT(DISTINCT key)`. |

### Slowly Changing Dimension (SCD) Selection

- **Type 0 (Retain original):** Immutable attributes (e.g., `original_signup_channel`, `birth_date`).
- **Type 1 (Overwrite):** Typo fixes or attributes where history is never needed; breaks historical "as-was" auditability.
- **Type 2 (Versioned rows — default for historical analytics):** Adds a new row with a new surrogate key, `effective_from`, `effective_to`, and `is_current`; preserves exact point-in-time joins.
- **Type 3 (Previous-value column):** One prior state only (e.g., `prior_sales_territory`); fails beyond a single transition.
- **Type 4 (Mini-dimension):** Splits rapidly changing attributes (e.g., daily credit score band) out of a large dimension to stop row explosion.
- **Type 6 (Hybrid 1+2+3):** Tracks full Type 2 versions while overwriting a `current_*` column on all historical rows for simultaneous as-was/as-is reporting.

For full normalization rules, additivity formulas, Star vs. Snowflake criteria, and SQL patterns for SCD Types 0–6, read [references/dimensional-modeling-and-scd.md](references/dimensional-modeling-and-scd.md). For OLTP/OLAP/Lakehouse architecture comparisons and physical partitioning vs. clustering rules, read [references/oltp-olap-lakehouse-and-layout.md](references/oltp-olap-lakehouse-and-layout.md).

## 5. Step-by-Step Workflow

1. **Separate Layers (Medallion):** Define `raw`/`bronze` (append-only, source-faithful), `intermediate`/`silver` (deduplicated, typed, UTC timestamps, business keys resolved), and `marts`/`gold` (dimensional star schemas and conformed marts).
2. **Choose the Business Process:** Model one operational process per fact table (orders, shipments, inventory snapshots)—never combine distinct processes into one wide table.
3. **Declare the Grain First (Non-Negotiable):** Write a one-sentence grain statement before listing columns (e.g., *"One row per order line item"*). Reject any column whose natural grain is coarser (e.g., order-header shipping cost) unless explicitly allocated to line grain or placed in a separate header fact table.
4. **Design Conformed Dimensions:** Create shared `dim_date`, `dim_customer`, `dim_product`, etc. Assign integer/bigint surrogate keys (`*_sk`), keep natural keys (`*_id`) for lineage, and insert a sentinel Unknown row (`sk = -1`) for late-arriving or missing foreign keys.
5. **Select SCD Strategy Per Attribute:** Classify each dimension attribute as Type 0, 1, 2, or mini-dimension Type 4; hash all Type 2 tracked columns deterministically (`attr_hash`) to simplify change detection.
6. **Identify Facts & Tag Additivity:** Store base additive components (`net_amount`, `cost_amount`, `quantity`) instead of pre-computed non-additive percentages (`margin_pct`); document semi-additive measures explicitly.
7. **Design Physical Layout:** Apply coarse partitioning (typically month/day on event date) only when partitions exceed ~100 MB–1 GB each; apply clustering/sort keys on high-cardinality filter and join columns (`tenant_id`, `customer_sk`, `product_sk`).
8. **Implement Idempotent DDL & Loads + Invariant Tests:** Write repeatable migrations, transactional SCD2 loads, and automated uniqueness, temporal continuity, and reconciliation checks.

## 6. Technical Implementation

Core PostgreSQL 15–17 pattern for an SCD Type 2 dimension, idempotent transactional update, and point-in-time fact join (see [examples/star-schema-and-scd2-ddl.md](examples/star-schema-and-scd2-ddl.md) for the complete executable DDL, `dim_date` generator, periodic snapshot table, and semi-additive reporting SQL):

```sql
-- 1. SCD Type 2 Dimension (half-open interval: [effective_from, effective_to))
CREATE TABLE mart.dim_customer (
    customer_sk    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id    TEXT        NOT NULL,
    tier           TEXT        NOT NULL,
    country_code   CHAR(2)     NOT NULL,
    attr_hash      CHAR(64)    NOT NULL,
    effective_from TIMESTAMPTZ NOT NULL,
    effective_to   TIMESTAMPTZ NOT NULL DEFAULT '9999-12-31 00:00:00+00',
    is_current     BOOLEAN     NOT NULL DEFAULT TRUE,
    CHECK (effective_from < effective_to)
);
CREATE UNIQUE INDEX uq_dim_customer_current
    ON mart.dim_customer (customer_id) WHERE is_current;
CREATE INDEX ix_dim_customer_pit
    ON mart.dim_customer (customer_id, effective_from, effective_to);

-- 2. Idempotent SCD Type 2 load (single transaction; safe to re-run for same batch_ts)
BEGIN;
WITH staged AS (
    SELECT customer_id, tier, country_code,
           encode(sha256(convert_to(concat_ws('|', tier, country_code), 'UTF8')), 'hex') AS attr_hash,
           updated_at AS batch_ts
    FROM stg.customers_deduped
),
expired AS (
    UPDATE mart.dim_customer d
       SET effective_to = s.batch_ts,
           is_current   = FALSE
      FROM staged s
     WHERE d.customer_id = s.customer_id
       AND d.is_current  = TRUE
       AND d.attr_hash  <> s.attr_hash
       AND s.batch_ts    > d.effective_from
    RETURNING d.customer_id
)
INSERT INTO mart.dim_customer (customer_id, tier, country_code, attr_hash, effective_from)
SELECT s.customer_id, s.tier, s.country_code, s.attr_hash, s.batch_ts
  FROM staged s
  LEFT JOIN mart.dim_customer d
    ON d.customer_id = s.customer_id AND d.is_current = TRUE
 WHERE d.customer_id IS NULL          -- brand-new customer
    OR s.customer_id IN (SELECT customer_id FROM expired); -- changed customer
COMMIT;

-- 3. Point-in-time ("as-was") surrogate key lookup when loading facts
SELECT o.order_line_id,
       COALESCE(c.customer_sk, -1) AS customer_sk
  FROM stg.order_lines o
  LEFT JOIN mart.dim_customer c
    ON c.customer_id = o.customer_id
   AND o.order_ts >= c.effective_from
   AND o.order_ts <  c.effective_to;
```

Enforce grain and referential contracts with dbt Core 1.8+ `data_tests:` YAML:

```yaml
models:
  - name: fct_order_lines
    columns:
      - name: order_line_id
        data_tests: [not_null, unique]
      - name: customer_sk
        data_tests:
          - not_null
          - relationships:
              to: ref('dim_customer')
              field: customer_sk
```

## 7. Validation & Quality Assurance

Run all four invariant checks before declaring a dimensional model ready:
1. **Grain Uniqueness:** Verify `COUNT(*) = COUNT(DISTINCT <grain_pk>)` on every fact table; zero duplicates allowed.
2. **SCD Type 2 Temporal Integrity:** Assert (a) at most one `is_current = TRUE` row per business key, (b) zero overlapping intervals (`a.effective_from < b.effective_to AND b.effective_from < a.effective_to` for `a.sk <> b.sk`), and (c) gapless continuity where `next.effective_from = prev.effective_to`.
3. **Referential & Unknown-Key Coverage:** Confirm zero orphaned foreign keys in facts and monitor the share of `-1` (Unknown/inferred) dimension keys; alert if it exceeds threshold (e.g., >0.5%).
4. **Reconciliation & Additivity Audit:** Reconcile additive fact sums (`SUM(net_amount)`) against source system control totals to exact cent precision (`NUMERIC`, never floating-point `FLOAT` for currency). Verify BI/SQL views never `SUM` semi-additive balances across time or average pre-computed ratios.

## 8. Failure Modes & Troubleshooting

| Failure Mode | Root Cause | Concrete Fix |
|---|---|---|
| **Inflated revenue / shipping totals** | Mixed grain (joining order-header amount onto order-line rows) or fan-out join across non-unique dimension keys. | Separate header vs. line facts, or allocate header costs deterministically to line grain; enforce unique PKs on dimensions. |
| **Wrong inventory / balance rollups** | Running `SUM(on_hand_qty)` across multiple snapshot dates on a periodic snapshot fact. | Restrict time aggregation to end-of-period (`LAST_VALUE` / max `date_key` per period) or `AVG`; sum only across non-time dimensions. |
| **Historical reports silently change** | Joining facts to SCD2 dimensions on `business_id` with `is_current = TRUE` instead of storing `surrogate_sk` via point-in-time range join. | Persist point-in-time `*_sk` in the fact table; join via `*_sk` for "as-was" and join via `business_id WHERE is_current` only for explicit "as-is" views. |
| **Late-arriving facts / dimensions** | Fact arrives before dimension row exists, or backdated event predates first `effective_from`. | Map to `-1` (or insert an inferred-member stub dimension row with `effective_from = '1900-01-01'`) and backfill/update `*_sk` once real attributes arrive. |
| **Small-file & metadata explosion** | Partitioning a lakehouse or warehouse table by high-cardinality keys (`user_id`, `event_hour` on small data). | Partition coarsely (month/day) targeting 128 MB–1 GB files; use clustering/sort keys for high-cardinality predicates and schedule compaction. |

## 9. Performance & Resource Optimization

- **Partitioning vs. Clustering:** Partition coarsely for retention drops (`DROP PARTITION` / partition pruning) so each partition holds meaningful data (>=100 MB–1 GB in Parquet/Iceberg/warehouse micro-partitions). Cluster/sort on 1–4 frequent filter/join keys to maximize zone-map (min/max) pruning without multiplying metadata.
- **Columnar Storage & Types:** Use integer surrogate keys (`INT`/`BIGINT`) and integer `date_key` (`YYYYMMDD`) for compact dictionary/RLE encoding and fast hash joins; use `NUMERIC(18,4)` for currency rather than `DOUBLE PRECISION`.
- **Lakehouse Hygiene:** Schedule periodic bin-packing compaction (target 128–512 MB Parquet files), Z-order / liquid clustering on multi-dimensional filters, and snapshot expiration/vacuum to control object-store bloat and query planning latency.
- **Avoid Premature Rollups:** Build pre-aggregated summary marts only when measured scan latency or compute cost exceeds SLA after proper partitioning, clustering, and star-join pruning.

## 10. Security, Privacy & Responsible Engineering

- **PII Segregation:** Keep direct identifiers (email, SSN, street address, phone) out of wide analytical dimensions; isolate them in a restricted PII lookup table/mini-dimension protected by strict RBAC, column-level masking, or tokenization.
- **GDPR / CCPA Erasure with SCD Type 2:** Never blindly `DELETE` an SCD2 customer row referenced by historical facts (breaks financial reconciliation and FKs). Instead, overwrite/tombstone PII attributes across all historical versions of that `customer_id` (or use crypto-shredding with per-subject keys) while retaining non-identifying surrogate keys and aggregate metrics.
- **Multi-Tenant Isolation:** Include `tenant_id` explicitly in fact/dimension schemas, enforce Row-Level Security (RLS) or tenant-scoped views, and audit cross-tenant join keys so natural IDs from two tenants can never collide (scope natural keys as `(tenant_id, source_id)`).
- **Secrets & Governance:** Never embed credentials in DDL, migration scripts, or dbt profiles; use environment variables or secret managers and document data lineage and retention policies.

## 11. Output Expectations

Every data-modeling deliverable should provide:
1. **Explicit Grain Declarations** for every proposed fact table and a **Bus Matrix** mapping facts to conformed dimensions.
2. **Schema & SCD Justification** explaining OLTP vs. Star/Snowflake/Lakehouse choice, measure additivity classification, and SCD type per dimension attribute.
3. **Executable DDL & Idempotent Load SQL** (exact target dialect, typed columns, surrogate keys, constraints, and SCD2 merge/update-insert logic).
4. **Physical Layout Specification** (partition key, clustering/sort keys, retention/compaction policy) grounded in measured or stated data volume.
5. **Automated Invariant Checks** (uniqueness, SCD2 temporal non-overlap, referential integrity, reconciliation totals).

## 12. References

**Bundled Reference & Example Files:**
- Open [references/dimensional-modeling-and-scd.md](references/dimensional-modeling-and-scd.md) when designing normalization boundaries, choosing fact/additivity patterns, comparing star vs. snowflake trade-offs, or implementing SCD Types 0–6 and late-arriving data.
- Open [references/oltp-olap-lakehouse-and-layout.md](references/oltp-olap-lakehouse-and-layout.md) when selecting OLTP vs. OLAP vs. Lakehouse architectures, designing medallion layers, configuring Iceberg/Delta/Parquet table maintenance, or choosing partitioning vs. clustering keys.
- Open [examples/star-schema-and-scd2-ddl.md](examples/star-schema-and-scd2-ddl.md) when you need a complete, executable PostgreSQL 15–17 star schema (transaction + periodic snapshot facts, `dim_date`, SCD2 `dim_customer`, idempotent load SQL, point-in-time joins, and invariant audit queries).

**Authoritative External Documentation:**
- Kimball Group Dimensional Modeling Techniques: https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/
- PostgreSQL Documentation (Partitioning, Constraints, `MERGE`): https://www.postgresql.org/docs/current/
- Apache Iceberg Table Specification & Partitioning: https://iceberg.apache.org/spec/
- Delta Lake Documentation: https://docs.delta.io/latest/index.html
- Apache Parquet Format Specification: https://parquet.apache.org/docs/file-format/
- dbt Core Documentation (`data_tests`, Snapshots, Marts): https://docs.getdbt.com/
