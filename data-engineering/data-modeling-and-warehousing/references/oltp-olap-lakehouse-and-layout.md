# OLTP vs. OLAP vs. Lakehouse Architecture & Physical Storage Layout

Reference guide for choosing storage paradigms, designing medallion layers, operating open table formats (Iceberg, Delta Lake, Parquet), and optimizing physical partitioning vs. clustering/sort keys.

---

## 1. OLTP vs. OLAP vs. Data Lake vs. Warehouse vs. Lakehouse

| Dimension | OLTP Database (e.g., PostgreSQL, MySQL) | Analytical Warehouse (e.g., Snowflake, BigQuery, Redshift, ClickHouse) | Data Lake (Object Store + Parquet/JSON) | Lakehouse (Iceberg / Delta Lake on Object Store) |
|---|---|---|---|---|
| **Primary Workload** | High-concurrency point lookups, inserts, updates, deletes (ms latency). | Complex aggregations, wide joins, BI dashboards (seconds). | Cheap raw storage, batch Spark/Polars ML prep, replayable archives. | Unified SQL BI + ML/feature engineering + streaming over open files. |
| **Physical Storage** | Row-oriented heap pages + B-tree indexes. | Proprietary columnar micro-partitions / managed storage. | Open files (Parquet, ORC, Avro, JSON) in S3/GCS/ADLS. | Open columnar Parquet files + transactional metadata/manifest log. |
| **Schema Governance** | Strict schema-on-write (constraints, FKs, triggers). | Strict schema-on-write (typed SQL DDL). | Schema-on-read (high drift risk without contracts). | Schema-on-write with safe schema evolution (column IDs/mapping). |
| **ACID & Concurrency** | Full row-level MVCC ACID transactions. | Table/partition-level ACID transactions. | Eventual/none across multi-file writes (partial-read risk). | Snapshot-isolated ACID via optimistic concurrency commits. |
| **Time Travel & Audit** | Requires WAL/PITR or explicit audit tables. | Built-in retention window (1–90 days typical). | Manual directory versioning. | Native immutable snapshots (`AS OF VERSION` / timestamp). |
| **Operational Overhead** | Low to moderate (vacuum, index tuning). | Very low (managed compaction/clustering); higher compute/storage lock-in. | High governance burden ("data swamp" risk). | Moderate (must schedule compaction, snapshot expiry, orphan file cleanup). |
| **When to Choose** | Transactional app state; analytics < ~50–100 GB can also stay in PG or DuckDB. | SQL-first BI teams prioritizing minimal ops over multi-engine open-file access. | Immutable Bronze landing zone and unstructured/binary assets only. | Multi-engine access (SQL + Python/Polars/Spark/ML), vendor neutrality, TB+ scale. |

### Minimalism Check Before Choosing Infrastructure
- **< 10 GB:** Single-node PostgreSQL or local DuckDB reading Parquet files is faster, cheaper, and simpler than provisioning a cloud warehouse or Spark cluster.
- **10 GB – 500 GB:** Managed PostgreSQL (with partitioning + read replica), DuckDB/MotherDuck, or a single cloud warehouse—avoid multi-tool sprawl.
- **> 500 GB or multi-engine (BI + ML + streaming):** Cloud warehouse or Iceberg/Delta lakehouse with explicit compaction and metadata lifecycle jobs.

---

## 2. Medallion Architecture (Bronze / Silver / Gold)

Medallion layering separates raw ingest stability from business semantics and BI consumption.

| Layer | Alias | Storage & Mutability | Required Transformations | Forbidden Anti-Patterns |
|---|---|---|---|---|
| **Bronze** | `raw`, `landing` | Append-only, immutable; partition by `ingested_date`. | Add ingestion metadata (`_ingested_at_utc`, `_source_file`, `_batch_id`) only; preserve raw payload intact. | Do NOT mutate/delete raw records, apply business rules, or grant BI dashboards direct access. |
| **Silver** | `staging`, `intermediate`, `conformed` | Cleaned, deduplicated, typed tables (often 3NF-like entities + event tables). | Enforce data types, UTC timestamps, primary-key deduplication, PII masking/separation, currency standardization, schema validation. | Do NOT duplicate Silver cleaning logic inside downstream Gold marts. |
| **Gold** | `marts`, `presentation` | Kimball star schemas (`dim_*`, `fct_*`), domain data marts, narrow feature/metric views. | Declare explicit grain, build SCD2 dimensions, conformed surrogate keys, business metrics, pre-aggregated rollups only where justified. | Do NOT expose wide unmodeled SELECT-* tables without declared grain or additivity docs. |

---

## 3. Open Table Formats: Parquet, Apache Iceberg & Delta Lake

### Apache Parquet Fundamentals
- **Columnar layout:** Files are split into **Row Groups** (target 128 MB–1 GB uncompressed / 64–256 MB compressed), each containing **Column Chunks** split into **Pages**.
- **Built-in Pruning:** Every row group stores `min` and `max` statistics (zone maps) plus optional dictionary and Bloom filters. Sorting data before writing Parquet makes row-group min/max ranges tight, enabling engines to skip 90%+ of row groups without reading them.
- **Limitation of bare Parquet:** No atomic multi-file commits, no concurrent write isolation, and risky rename-based directory swaps.

### Apache Iceberg vs. Delta Lake Capabilities

| Capability | Apache Iceberg | Delta Lake | Operational Note |
|---|---|---|---|
| **Metadata Architecture** | Metadata JSON -> Manifest Lists -> Manifest Files (file-level column stats & partition bounds). | `_delta_log/` sequential JSON commit files + periodic Parquet checkpoints. | Both eliminate expensive S3/GCS `LIST` calls during query planning. |
| **Schema Evolution** | Tracks columns by unique numeric **field ID** (safe rename, drop, reorder, widen `int->long`, `float->double`). | Column mapping mode (`delta.columnMapping.mode = 'name'`) enables safe rename/drop. | Never reuse dropped column names without column-ID mapping enabled. |
| **Partition Evolution** | **Hidden partitioning** (`days(order_ts)`, `bucket(16, customer_id)`) lets you change partition granularity without rewriting old data. | Partition columns are physical directories (Liquid Clustering replaces static Hive-style partitioning in modern Delta). | Hidden partitioning prevents users from accidentally bypassing partition pruning via `WHERE date(ts) = ...`. |
| **Compaction & Optimization** | `rewrite_data_files` (bin-pack or sort/Z-order) + `rewrite_manifests`. | `OPTIMIZE tbl [ZORDER BY (...)]` or `CLUSTER BY (...)` (Liquid Clustering). | Essential after streaming/micro-batch writes that create thousands of <10 MB files. |
| **Storage Cleanup** | `expire_snapshots` + `remove_orphan_files`. | `VACUUM tbl RETAIN 168 HOURS` (default 7 days). | Never vacuum below the longest active query duration or required time-travel/rollback window. |

---

## 4. Physical Layout: Partitioning vs. Clustering / Sort Keys

Choosing the wrong physical layout is the #1 driver of runaway warehouse scan costs and degraded lakehouse performance.

### Core Distinction
- **Partitioning (Coarse Physical Separation):** Splits a table into distinct physical segments/directories/tables.
  - **Best for:** Low-to-moderate cardinality time keys (`DATE_TRUNC('month', order_date)` or daily `order_date` at high volume) or large coarse `tenant_id` buckets.
  - **Primary value:** Partition pruning on time-bounded queries and instantaneous O(1) retention drops (`DROP TABLE` / `ALTER TABLE DETACH PARTITION` / metadata drop) without costly `DELETE` tombstones.
  - **Target partition size:** Aim for **>= 100 MB to 1 GB+** per partition in columnar warehouses/lakehouses (or >= a few GB in PostgreSQL declarative partitions so planner overhead stays low—avoid >1,000–5,000 active partitions in PostgreSQL).
- **Clustering / Sort Keys (Fine Intra-File Data Ordering):** Co-locates rows with similar values inside files/micro-partitions without creating separate directories or partition metadata entries.
  - **Best for:** High-cardinality filter and join keys (`customer_sk`, `product_sk`, `tenant_id`, `order_id`, `status`).
  - **Primary value:** Tightens Parquet row-group / Snowflake micro-partition / PostgreSQL BRIN min-max zone maps so scans skip irrelevant blocks cleanly.

### Decision Rules for Key Selection

| Scenario | Partition Key | Clustering / Sort Key | Why |
|---|---|---|---|
| E-commerce `fct_order_lines` (50M rows/year, ~15 GB) | `order_date` by **Month** | `(tenant_id, customer_sk, product_sk)` or `(product_sk, order_date)` | Monthly partitions keep partition count small (12/yr, ~1.2 GB each); clustering prunes customer/product lookups. |
| Clickstream events (5B rows/year, ~2 TB) | `event_date` by **Day** | `(event_type, user_id, event_ts)` | Daily partitions average ~5.5 GB each (ideal for compaction & 90-day TTL drops); sort order prunes event-type and user queries. |
| Multi-tenant SaaS ledger (500 tenants, heavy tenant isolation) | `posted_month` (NOT `tenant_id` if tenant sizes are skewed) | `(tenant_id, posted_date, account_sk)` | Partitioning by skewed `tenant_id` creates 450 tiny partitions and 5 giant ones; clustering by `tenant_id` first isolates every tenant's blocks cleanly. |
| Dimension table `dim_customer` (2M rows, ~400 MB) | **Do NOT partition** | Sort/index by `(customer_sk)` and `(customer_id, is_current)` | Dimensions are too small to benefit from partitioning; partitioning adds overhead with zero scan benefit. |

### Ordering Multiple Clustering Keys
1. Put **equality-filtered** columns (`tenant_id`, `event_type`, `status`) **before** range-filtered columns (`event_ts`, `amount`).
2. Among equality columns, order from **lower to moderate cardinality** first so secondary keys remain well-clustered within each prefix group (unless a high-cardinality key like `tenant_id` is present in 95%+ of queries—then put `tenant_id` first).
3. Cap clustering keys at **1–4 columns**. Beyond 4 columns, lexicographical sort effectiveness drops sharply; use **Z-ordering** or **Liquid Clustering** when queries filter independently on 2–3 equally important non-hierarchical columns (e.g., `lat`/`lon`, or `customer_sk` vs. `product_sk`).

### Cross-Engine Physical Layout Syntax Reference

| Engine | Partitioning | Clustering / Sorting |
|---|---|---|
| **PostgreSQL 15–17** | `PARTITION BY RANGE (order_date)` with monthly child partitions | `CREATE INDEX` (B-tree for point lookups; `BRIN` on naturally ordered append-only timestamps) + periodic `CLUSTER` if static. |
| **Apache Iceberg** | `PARTITIONED BY (months(order_ts))` | `ALTER TABLE t WRITE ORDERED BY (tenant_id, product_sk)` |
| **Delta Lake** | `PARTITIONED BY (order_month)` (legacy) or **Liquid Clustering** | `CLUSTER BY (order_date, tenant_id, product_sk)` + `OPTIMIZE` |
| **BigQuery** | `PARTITION BY DATE_TRUNC(order_date, MONTH)` | `CLUSTER BY tenant_id, product_sk, customer_sk` (max 4 columns) |
| **Snowflake** | Automatic micro-partitions (~16 MB compressed) | `CLUSTER BY (DATE_TRUNC('MONTH', order_date), tenant_id, product_sk)` (only on multi-TB tables with measured pruning issues) |
| **DuckDB + Parquet** | Hive-partitioned output (`PARTITION_BY (order_month)`) | `COPY (SELECT * FROM tbl ORDER BY tenant_id, product_sk) TO ... (FORMAT PARQUET, ROW_GROUP_SIZE 1000000)` |

---

## 5. Sizing & Anti-Pattern Checklist

- **Small-File Trap:** Streaming 1-minute micro-batches into daily partitions creates 1,440 files/day. Always run scheduled compaction to merge files to 128–512 MB.
- **Over-Partitioning Trap:** Partitioning a 5 GB table by `(event_date, country, device_type)` creates thousands of <50 KB files, causing metadata listing and file-open latency to dominate query time.
- **Expression-Defeated Pruning:** Writing `WHERE EXTRACT(YEAR FROM order_date) = 2026` disables partition pruning on most engines. Always use sargable half-open range predicates: `WHERE order_date >= DATE '2026-01-01' AND order_date < DATE '2027-01-01'`.
- **Float Currency Trap:** Never store financial amounts as `FLOAT`/`DOUBLE`; IEEE-754 rounding errors break cent-level reconciliation against accounting ledgers. Always use fixed-point `NUMERIC(18, 4)` (or integer minor units like `amount_cents BIGINT`).
