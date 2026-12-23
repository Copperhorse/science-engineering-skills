# Dimensional Modeling, Normalization & Slowly Changing Dimensions

Deep reference for relational normalization boundaries, Kimball dimensional modeling, fact additivity, star vs. snowflake trade-offs, and SCD Types 0–6 implementation patterns.

---

## 1. Relational Normalization (1NF–BCNF) & Controlled Denormalization

OLTP databases normalize data to eliminate **insertion, update, and deletion anomalies** under concurrent writes.

| Normal Form | Formal Rule | Concrete Violation Example | When Controlled Denormalization Is Justified |
|---|---|---|---|
| **1NF** | Atomic column values; no repeating groups or multi-valued arrays masquerading as keys. | `order_items = "SKU1:2,SKU2:1"` stored in one text column. | Rarely violated in SQL; only for opaque JSON/struct payloads in Bronze landing or semi-structured logs. |
| **2NF** | In 1NF, and every non-key attribute depends on the **entire** composite primary key (no partial dependency). | `(order_id, product_id)` table storing `product_name` (depends only on `product_id`). | Acceptable in OLAP **dimension tables** or immutable event snapshots where historical capture beats write normalization. |
| **3NF** | In 2NF, and no non-key attribute depends transitively on another non-key attribute (`PK -> A -> B`). | `orders(order_id, customer_id, customer_city)` where `customer_city` depends on `customer_id`. | Standard denormalization target in **Kimball Star Schemas**: collapsing `product -> subcategory -> category -> department` into `dim_product` eliminates 3 runtime joins per BI query. |
| **BCNF** | Every determinant is a candidate key (stricter 3NF for overlapping composite candidate keys). | `(student_id, subject) -> instructor`, while `instructor -> subject`. | Enforce in high-integrity OLTP core entities; rarely needed in read-only analytical marts. |

**Rule of Thumb:** Normalize transactional systems (OLTP) to 3NF/BCNF; denormalize analytical dimensions (OLAP) deliberately in Gold/Mart layers while enforcing a single source of truth in Silver/Intermediate models.

---

## 2. Fact Table Taxonomy & Grain Rules

Every fact table MUST declare its **grain** before adding columns. Never mix two grains (e.g., order header and order line) in the same fact table.

| Fact Table Type | Grain Pattern | Row Update Semantics | Typical Volume & Partitioning | Example Use Cases |
|---|---|---|---|---|
| **Transaction Fact** | One row per discrete atomic event (`order_line_id`, `click_id`, `payment_id`). | Insert-only (append); reversals modeled as offsetting rows, not silent deletes. | Highest volume; partition by event date (day/month). | E-commerce order lines, POS receipts, ledger postings, ad impressions. |
| **Periodic Snapshot Fact** | One row per entity per fixed calendar interval (`product_sk`, `warehouse_sk`, `snapshot_date_key`). | Insert one full slice per period; idempotent overwrite per partition on re-run. | Predictable (`entities × periods`); partition by `snapshot_date_key`. | Daily inventory balances, monthly bank account balances, monthly SaaS MRR snapshots. |
| **Accumulating Snapshot Fact** | One row per workflow/lifecycle entity (`shipment_id`, `loan_application_id`). | **Updated in place** as milestone dates (`ordered`, `packed`, `shipped`, `delivered`) and lag metrics fill in. | Moderate (1 row per lifecycle); partition by creation date. | Order fulfillment funnel, insurance claim lifecycle, hiring pipeline stages. |
| **Factless Fact** | One row per event or coverage pair (only foreign keys + optional constant `1`). | Insert-only (event) or periodic snapshot (coverage). | Varies; partition by event/effective date. | Student attendance, product-on-promotion eligibility, user feature-flag assignments. |

### Handling Multi-Grain Business Processes (Header vs. Line)
When a business process has both order-level amounts (e.g., `shipping_fee`, `order_coupon_discount`) and line-level amounts (`line_subtotal`, `quantity`):
- **Option A (Two Fact Tables — cleanest):** Create `fct_orders` (grain: 1 row per order) for header-level metrics and `fct_order_lines` (grain: 1 row per order line) for line-level metrics. Combine in BI via conformed dimensions (`dim_date`, `dim_customer`).
- **Option B (Deterministic Allocation — single fact):** Allocate `shipping_fee` down to line grain using an explicit, auditable rule (e.g., pro-rata by `line_gross_amount / order_gross_amount` with penny remainder assigned to the last line) so `SUM(allocated_shipping_fee)` equals the exact order header total. Never copy unallocated header amounts onto every line row!

---

## 3. Measure Additivity Matrix

| Additivity Class | Safe Operations | Unsafe Operations (Trap!) | Modeling & SQL Pattern |
|---|---|---|---|
| **Additive** | `SUM`, `AVG`, `MIN`, `MAX` across **all** dimensions (time, product, geography, customer). | Summing across mixed grains or fan-out joins. | Store atomic monetary/quantity amounts (`quantity`, `net_revenue`, `cogs`) in exact decimal (`NUMERIC`). |
| **Semi-Additive** | `SUM` across non-time dimensions (e.g., total inventory across all warehouses on a given day); `AVG` or `LAST_VALUE` across time. | **`SUM` across time** (summing Jan 1 + Jan 2 + Jan 3 inventory balances produces nonsense). | Tag column as semi-additive in schema metadata. Aggregate over time using end-of-period snapshot (`WHERE date_key = period_end_date_key`), `ROW_NUMBER()` per period, or daily average (`AVG`). |
| **Non-Additive** | Weighted/recomputed ratios from summed components (`SUM(margin) / NULLIF(SUM(revenue), 0)`). | **`SUM` or unweighted `AVG` of ratios/prices** (`AVG(unit_price)` or `AVG(margin_pct)` across uneven order sizes). | Store additive numerator and denominator (`gross_profit`, `net_revenue`, `line_total`, `quantity`); compute `unit_price` and `margin_pct` *after* aggregation. |

---

## 4. Dimension Patterns & Conformed Bus Matrix

### Essential Dimension Types
- **Conformed Dimensions:** Identical keys, column names, and definitions shared across multiple fact tables (`dim_date`, `dim_customer`, `dim_product`). Enables drill-across queries (e.g., comparing `fct_order_lines` revenue against `fct_inventory_daily_snapshot` stockouts by `product_sk` and `date_key`).
- **Surrogate Keys (`*_sk`) vs. Natural/Business Keys (`*_id`):**
  - Use warehouse-owned integer/bigint surrogate keys (`GENERATED ALWAYS AS IDENTITY` or deterministic hash keys in distributed/dbt setups) for joins.
  - Surrogate keys decouple the warehouse from source-system key recycling, multi-source collisions, composite keys, and SCD Type 2 multi-version rows.
  - Always retain the natural business key (`customer_id`) and source system identifier (`source_system`) as attributes for debugging and lineage.
- **Date Dimension (`dim_date`):** Pre-populated calendar table with integer smart key `YYYYMMDD` (e.g., `20261222`) plus `full_date`, `iso_week`, `fiscal_year`, `fiscal_quarter`, `is_weekend`, `is_holiday`. Using `YYYYMMDD` allows readable range partitioning without joining `dim_date` just to prune partitions.
- **Role-Playing Dimensions:** A single physical `dim_date` referenced multiple times from one fact table (`order_date_key`, `ship_date_key`, `delivery_date_key`), exposed in BI via aliased views (`dim_order_date`, `dim_ship_date`).
- **Degenerate Dimensions:** High-cardinality operational identifiers with no remaining descriptive attributes (e.g., `order_number`, `invoice_number`). Store directly on the fact table instead of creating a 1:1 bloated dimension table.
- **Junk Dimensions:** Consolidate 3–8 unrelated low-cardinality flags/indicators (`is_gift`, `payment_method`, `shipping_tier`, `promo_applied`) into one compact `dim_order_flags` table instead of polluting the fact table with sparse text columns.
- **Bridge Tables (Many-to-Many):** When one fact row maps to multiple dimension members (e.g., one medical claim with multiple diagnosis codes, or one account owned by multiple customers), introduce a bridge table `(group_key, member_sk, weighting_factor)` where `SUM(weighting_factor) = 1.0` per group to avoid double counting.

### Enterprise Bus Matrix Example

| Business Process (Fact Table) | Grain | `dim_date` | `dim_customer` | `dim_product` | `dim_warehouse` | `dim_channel` |
|---|---|:---:|:---:|:---:|:---:|:---:|
| `fct_order_lines` (Transaction) | 1 row / order line | X | X | X | X | X |
| `fct_orders` (Transaction) | 1 row / order | X | X | | | X |
| `fct_inventory_daily_snapshot` (Snapshot) | 1 row / SKU × warehouse × day | X | | X | X | |
| `fct_fulfillment_lifecycle` (Accumulating) | 1 row / shipment | X (role-play) | X | | X | |

---

## 5. Star Schema vs. Snowflake Schema

| Criterion | Star Schema (Default Choice) | Snowflake Schema (Normalized Dimensions) |
|---|---|---|
| **Structure** | Central fact table joined directly (1 hop) to flat, denormalized dimensions. | Dimensions split into sub-dimensions (`dim_product -> dim_subcategory -> dim_category`). |
| **Query Complexity & BI Tooling** | Simple SQL; 1-hop joins; native sweet spot for Power BI, Tableau, Looker, DuckDB, and LLM text-to-SQL. | Multi-hop joins increase SQL verbosity, join-order sensitivity, and risk of fan-out mistakes. |
| **Query Performance** | Faster hash/broadcast joins on columnar engines; fewer shuffle stages. | Extra join hops add CPU/shuffle overhead unless the engine performs aggressive join elimination. |
| **Storage Footprint** | Slightly larger dimensions (negligible on columnar storage due to dictionary/RLE compression). | Marginally smaller dimensions; rarely noticeable because fact tables represent 90–99% of bytes. |
| **When Justified** | **Use by default** for 90%+ of analytical marts. | Justified only when a sub-dimension is independently updated at high frequency, shared at a coarser grain by another fact table (e.g., `fct_category_budget` joining to `dim_category`), or constrained by strict in-memory BI limits. |

---

## 6. Slowly Changing Dimensions (SCD) Types 0–6

| SCD Type | Mechanism | History Preserved? | Storage Overhead | Query Ergonomics | Best Use Case |
|---|---|---|---|---|---|
| **Type 0** | Reject updates; keep original value forever. | Original only | None | Trivial | Immutable facts (`original_acquisition_channel`, `account_opened_date`). |
| **Type 1** | `UPDATE` attribute in place; overwrite old value. | None (destroys history) | None | Trivial ("as-is" only) | Spelling/data-entry corrections, attributes never analyzed historically. |
| **Type 2** | Expire current row (`effective_to = ts`, `is_current = FALSE`) and `INSERT` new version with new `*_sk`. | **Full point-in-time history** | Moderate (1 row per change) | Clean via `fact.*_sk = dim.*_sk` ("as-was") | Customer tier/segment, employee department, product pricing tier, store region. |
| **Type 3** | Add `prior_<attr>` and `effective_date` columns on the same row. | 1 prior value only | Tiny (extra columns) | Easy side-by-side comparison | Annual sales territory realignment where only "old vs. new" is needed. |
| **Type 4** | Move fast-changing attributes to a separate **mini-dimension** (banded/bucketed), linked directly from the fact table. | Snapshot at fact time via mini-dim FK | Low (bounded combinations) | Extra FK on fact table | Rapidly changing demographics, credit score bands, daily engagement scores on 50M+ customer dims. |
| **Type 6** | Hybrid 1 + 2 + 3: Type 2 versioned rows + `historical_<attr>` + `current_<attr>` overwritten across all versions (Type 1). | Full history + instant current view | Moderate + extra update fan-out | Single join supports both "as-was" and "as-is" | Executive reporting requiring both historical attribution and restated current hierarchy simultaneously. |

### SCD Type 2 Engineering Rules
1. **Use half-open time intervals `[effective_from, effective_to)`:** Join facts with `event_ts >= effective_from AND event_ts < effective_to`. Half-open intervals eliminate boundary ambiguity and millisecond overlap bugs that occur with `BETWEEN` (`effective_to = next_from - 1 second`).
2. **Sentinel end timestamp vs. `NULL`:** Prefer a deterministic high-date sentinel (`'9999-12-31 00:00:00+00'`) combined with `is_current BOOLEAN` so range predicates `event_ts < effective_to` work without `COALESCE` (which breaks index/zone-map pushdown).
3. **Hash-diff change detection:** Compute a deterministic hash (e.g., SHA-256 over `concat_ws('|', COALESCE(col1, '__NULL__'), ...)` using a collision-safe sentinel or JSON serialization `to_jsonb(...)`) across all Type 2 columns. This handles `NULL` transitions cleanly and avoids sprawling multi-column `IS DISTINCT FROM` clauses.
4. **Type 1 + Type 2 in the same dimension:** If `email` is Type 1 (overwrite) and `tier` is Type 2 (versioned), exclude `email` from `attr_hash`. Update `email` across all rows for that `customer_id` (or only `is_current = TRUE` depending on privacy policy), and version only when `attr_hash` changes.

### Late-Arriving Dimensions & Late-Arriving Facts
- **Late-arriving dimension (fact arrives before dimension exists):**
  1. Option 1 (Simple): Map missing `customer_id` to sentinel `customer_sk = -1` (`'Unknown'`) and reprocess the fact partition once the dimension arrives.
  2. Option 2 (Inferred Member — preferred for streaming/near-real-time): Insert an inferred stub row into `dim_customer` with the real `customer_id`, `is_inferred = TRUE`, default `'Unknown'` attributes, and `effective_from = '1900-01-01 00:00:00+00'`. Link the fact to this real `customer_sk`. When the actual dimension record arrives, perform a **Type 1 overwrite** on the inferred row (`is_inferred = FALSE`) so the fact's `customer_sk` automatically resolves without rewriting historical facts.
- **Late-arriving fact (backdated transaction arrives days/weeks late):**
  - Never blindly assign the dimension's current `is_current = TRUE` surrogate key! Perform a range lookup against `[effective_from, effective_to)` using the fact's business `event_ts`. If `event_ts` predates the earliest known version of the dimension, either link to the earliest version (if attributes were static since inception) or to `-1` and flag for audit.

### Compact SQL Sketches for SCD Type 3, Type 4, and Type 6

```sql
-- SCD Type 3: preserve single prior territory alongside current territory
UPDATE mart.dim_sales_rep d
   SET prior_territory       = d.current_territory,
       current_territory     = s.territory,
       territory_changed_at  = s.batch_ts
  FROM stg.sales_reps s
 WHERE d.rep_id = s.rep_id
   AND d.current_territory IS DISTINCT FROM s.territory;

-- SCD Type 4: banded mini-dimension joined directly from fact table
CREATE TABLE mart.dim_customer_profile_mini (
    profile_mini_sk INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    age_band        TEXT NOT NULL,     -- e.g., '25-34'
    income_band     TEXT NOT NULL,     -- e.g., '100k-150k'
    credit_tier     TEXT NOT NULL,     -- e.g., 'Prime'
    UNIQUE (age_band, income_band, credit_tier)
);

-- SCD Type 6: after inserting new Type 2 version, backfill current_tier across all versions
UPDATE mart.dim_customer d
   SET current_tier = s.tier
  FROM stg.customers_deduped s
 WHERE d.customer_id = s.customer_id
   AND d.current_tier IS DISTINCT FROM s.tier;
```
