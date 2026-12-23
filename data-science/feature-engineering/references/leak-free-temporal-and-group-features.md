# Leak-Free Temporal & Group Feature Engineering

Use this reference whenever engineering features across ordered timestamps, entity histories (customers, merchants, devices, sensors), or grouped tables. Temporal and group leakage is the single most common cause of silent offline-to-production collapse.

---

## 1. Anatomy of Temporal & Group Leakage

Every feature $f_i(t)$ attached to an event at prediction timestamp $t$ must depend **solely** on information observable at or before $t$ (strictly $< t$ for same-stream history):

1. **Current-Row Lookahead:** Including the current event's value or label in its own rolling mean/sum (`rolling(7).mean()` without `.shift(1)` or `closed="left"`).
2. **Simultaneous-Timestamp Contamination:** Two events for the same entity share exact timestamp $t$; a window using `<= t` leaks the sibling event's attributes or outcome.
3. **Future-Boundary Normalization:** Computing per-entity z-scores `(x - entity_mean) / entity_std` across the entire dataset (using future events to normalize past events).
4. **Delayed Label Maturity Leakage:** Computing historical entity target rates (e.g., "customer past 30-day chargeback rate") using recent transactions whose chargeback outcome is only reported $\Delta_{\text{label}}$ days later (e.g., 30–60 days). At prediction time $t$, outcomes from $(t - \Delta_{\text{label}}, t]$ are **unknown**.
5. **Cross-Split Entity Contamination:** Computing group aggregates (e.g., merchant median basket size) across train + test combined, or leaking entity statistics across `GroupKFold` folds.

---

## 2. Point-in-Time Joins (`merge_asof` & SQL `LATERAL`)

When joining an event table (`events` at `event_ts`) to a slowly changing state or reference table (`account_state` at `updated_ts`), never use an unguarded key-only join (which attaches the *latest* state from the future).

### 2.1 pandas `merge_asof` (Strict Backward Point-in-Time Join)
```python
import pandas as pd

# Both DataFrames MUST be sorted ascending by the join key (timestamp)
events = events.sort_values("event_ts").reset_index(drop=True)
account_state = account_state.sort_values("updated_ts").reset_index(drop=True)

joined = pd.merge_asof(
    events,
    account_state,
    left_on="event_ts",
    right_on="updated_ts",
    by="account_id",
    direction="backward",          # Only records with updated_ts <= event_ts
    allow_exact_matches=False,     # Strict updated_ts < event_ts (prevents same-ts race)
    tolerance=pd.Timedelta("30D"), # Guard against stale state older than 30 days
)
```
- Use `allow_exact_matches=False` unless upstream ETL guarantees `updated_ts` was strictly committed before `event_ts` is scored.
- Always emit a staleness feature: `state_age_hours = (event_ts - updated_ts).dt.total_seconds() / 3600.0`.

### 2.2 Polars Lazy `join_asof` (Large Datasets)
```python
import polars as pl

joined = (
    events_lf.sort("event_ts")
    .join_asof(
        account_state_lf.sort("updated_ts"),
        left_on="event_ts",
        right_on="updated_ts",
        by="account_id",
        strategy="backward",
        tolerance="30d",
    )
    .collect()
)
```
*(In Polars, filter `pl.col("updated_ts") < pl.col("event_ts")` or subtract 1 microsecond from lookup keys if strict inequality is needed when exact timestamps occur.)*

### 2.3 PostgreSQL Point-in-Time `LATERAL` Join
```sql
SELECT
    e.event_id,
    e.account_id,
    e.event_ts,
    s.credit_limit,
    EXTRACT(EPOCH FROM (e.event_ts - s.updated_ts)) / 3600.0 AS state_age_hours
FROM events e
LEFT JOIN LATERAL (
    SELECT credit_limit, updated_ts
    FROM account_state s
    WHERE s.account_id = e.account_id
      AND s.updated_ts < e.event_ts
      AND s.updated_ts >= e.event_ts - INTERVAL '30 days'
    ORDER BY s.updated_ts DESC
    LIMIT 1
) s ON TRUE;
```
*(Index `(account_id, updated_ts DESC)` on `account_state` for index-only backward scans.)*

---

## 3. Strictly Lagged Rolling & Expanding Windows

### 3.1 Event-Count Windows (`.shift(1)` Mandatory)
When aggregating the last $K$ prior events per entity:
```python
def add_lagged_count_windows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["customer_id", "event_ts", "event_id"]).copy()
    grp = out.groupby("customer_id", sort=False)["amount"]

    # Shift by 1 BEFORE rolling/expanding so row t never sees amount[t]
    out["prev_5_mean_amt"] = grp.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    out["prev_5_std_amt"] = grp.transform(lambda s: s.shift(1).rolling(5, min_periods=2).std())
    out["prior_expanding_mean_amt"] = grp.transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    out["prior_event_count"] = out.groupby("customer_id", sort=False).cumcount()
    return out
```
- Always include a deterministic tie-breaker (`event_id`) in `sort_values` so ordering is repeatable.
- Always pair rolling means/stds with `prior_event_count` (or rolling count) so the model distinguishes "low mean from 100 events" from "noisy mean from 1 cold-start event".

### 3.2 Time-Based Windows (`closed="left"`) & Simultaneous Timestamp Guard
For calendar windows (e.g., "sum of spend in the prior 7 days"):
```python
def add_time_window_spend(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["customer_id", "event_ts", "event_id"]).copy()
    # closed="left" evaluates strictly on [t - 7D, t), excluding timestamp t itself
    rolled = (
        out.set_index("event_ts")
        .groupby("customer_id", sort=False)["amount"]
        .rolling("7D", closed="left")
        .agg(["sum", "count"])
        .reset_index()
    )
    out["spend_7d_prior"] = rolled["sum"].fillna(0.0).to_numpy()
    out["tx_count_7d_prior"] = rolled["count"].fillna(0.0).to_numpy()
    return out
```
- **Simultaneous Timestamps:** Because `closed="left"` excludes the exact right endpoint $t$, two events with identical timestamp $t$ for the same customer will *neither* see each other—safe against intra-timestamp leakage! However, verify index alignment when duplicate `(customer_id, event_ts)` pairs exist by assigning `.to_numpy()` only after identical sorting on `["customer_id", "event_ts", "event_id"]` (or pre-aggregating to unique timestamps before merging back).

### 3.3 SQL Window Equivalents
```sql
SELECT
    event_id,
    customer_id,
    event_ts,
    amount,
    -- Strictly prior 5 events
    AVG(amount) OVER (
        PARTITION BY customer_id
        ORDER BY event_ts, event_id
        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
    ) AS prev_5_mean_amt,
    -- Strictly prior 7 days excluding exact timestamp t (PostgreSQL RANGE)
    COALESCE(SUM(amount) OVER (
        PARTITION BY customer_id
        ORDER BY event_ts
        RANGE BETWEEN INTERVAL '7 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
    ), 0) AS spend_7d_prior
FROM transactions;
```

---

## 4. Target-Conditioned Entity History & Label Maturity Delay

When encoding historical outcomes for an entity (e.g., merchant historical fraud rate, customer historical default rate), **never** use standard `.shift(1)` if the label is not known immediately at `event_ts`!

### 4.1 The Label Maturity Rule
Suppose fraud/chargeback labels take up to $\Delta_{\text{label}} = 30\text{ days}$ to confirm (`outcome_known_ts = event_ts + 30D`, or the actual dispute timestamp). At scoring time $t$, an entity's historical fraud rate may only aggregate events $j$ satisfying:
$$\text{outcome\_known\_ts}_j < t$$

### 4.2 Smoothed Point-in-Time Historical Target Rate
Combine the maturity constraint with empirical Bayes smoothing so new entities shrink cleanly to the **training-period prior** $\bar{y}_{\text{prior}}$:
$$\text{entity\_hist\_rate}(e, t) = \frac{\sum_{j \in \mathcal{H}(e, t)} y_j + m \cdot \bar{y}_{\text{prior}}}{|\mathcal{H}(e, t)| + m}$$
where $\mathcal{H}(e, t) = \{j : \text{entity}_j = e \text{ and } \text{outcome\_known\_ts}_j < t\}$, and $\bar{y}_{\text{prior}}$ is computed strictly on the training split (never on future validation/test rows).

```python
import numpy as np
import pandas as pd

def add_matured_entity_target_rate(
    df: pd.DataFrame,
    entity_col: str,
    event_ts_col: str,
    outcome_known_ts_col: str,
    target_col: str,
    prior_rate: float,
    smoothing_m: float = 20.0,
) -> pd.DataFrame:
    """Compute smoothed historical target rate using only outcomes matured strictly before event_ts."""
    out = df.sort_values(event_ts_col).copy()
    # Build cumulative matured outcomes ordered by outcome_known_ts
    matured = (
        out[[entity_col, outcome_known_ts_col, target_col]]
        .dropna(subset=[outcome_known_ts_col, target_col])
        .sort_values([entity_col, outcome_known_ts_col])
        .copy()
    )
    # Collapse duplicate outcome_known_ts per entity so merge_asof sees complete totals
    matured = (
        matured.groupby([entity_col, outcome_known_ts_col], as_index=False)[target_col]
        .agg(pos_add="sum", cnt_add="count")
        .sort_values([entity_col, outcome_known_ts_col])
    )
    matured["cum_pos"] = matured.groupby(entity_col, sort=False)["pos_add"].cumsum()
    matured["cum_cnt"] = matured.groupby(entity_col, sort=False)["cnt_add"].cumsum()

    matured = matured.rename(columns={outcome_known_ts_col: "_matured_ts"})

    merged = pd.merge_asof(
        out.sort_values(event_ts_col),
        matured[[entity_col, "_matured_ts", "cum_pos", "cum_cnt"]].sort_values("_matured_ts"),
        left_on=event_ts_col,
        right_on="_matured_ts",
        by=entity_col,
        direction="backward",
        allow_exact_matches=False,
    )
    cum_pos = merged["cum_pos"].fillna(0.0)
    cum_cnt = merged["cum_cnt"].fillna(0.0)
    merged[f"{entity_col}_matured_rate"] = (cum_pos + smoothing_m * prior_rate) / (cum_cnt + smoothing_m)
    merged[f"{entity_col}_matured_cnt"] = cum_cnt
    return merged.drop(columns=["_matured_ts", "cum_pos", "cum_cnt"])
```

---

## 5. Out-of-Fold Non-Temporal Group Aggregations

For non-temporal datasets (or cross-sectional features like `zip_code_median_income` computed from raw tabular rows without timestamps):
- **Never** compute group aggregates on `concat([X_train, X_val])`.
- Fit the group aggregation lookup table (`X_train.groupby(group_col)[num_col].agg(["mean", "median", "count"])`) strictly inside a custom `BaseEstimator, TransformerMixin` fit on `X_train`, then `.map()` onto `X_val`/`X_test` with a training-global fallback for unseen groups.
- For **target** aggregations across groups in non-temporal data, use `sklearn.preprocessing.TargetEncoder(smooth="auto", cv=5)` inside the `Pipeline`, and use `GroupKFold` in outer CV if groups must not overlap between train and validation.

---

## 6. Leakage Verification: The Future-Perturbation Test

Automate this falsifiable test in `pytest` for every temporal feature function:

```python
import numpy as np
import pandas as pd

def assert_no_temporal_lookahead(
    df: pd.DataFrame,
    feature_fn,
    ts_col: str,
    cutoff_ts: pd.Timestamp,
    value_cols: list[str],
    feature_cols: list[str],
) -> None:
    """Assert that corrupting all rows with ts > cutoff_ts does not alter features for ts <= cutoff_ts."""
    baseline = feature_fn(df.copy())

    perturbed_input = df.copy()
    future_mask = perturbed_input[ts_col] > cutoff_ts
    for col in value_cols:
        if pd.api.types.is_numeric_dtype(perturbed_input[col]):
            perturbed_input.loc[future_mask, col] = 9.99e6
        else:
            perturbed_input.loc[future_mask, col] = "__FUTURE_CORRUPT__"
    perturbed = feature_fn(perturbed_input)

    past_base = baseline.loc[baseline[ts_col] <= cutoff_ts, feature_cols].reset_index(drop=True)
    past_pert = perturbed.loc[perturbed[ts_col] <= cutoff_ts, feature_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(past_base, past_pert, check_exact=False, rtol=1e-12, atol=1e-12)
```

**Also test same-timestamp leakage:** Perturb the current row's target (and sibling rows at identical timestamp $t_0$) and verify historical features at $t_0$ remain unchanged.

---

## 7. Train/Serving Parity Checklist

Before moving engineered temporal/group features toward production:
- [ ] Every rolling window length (`7D`, `last 5 events`) matches what the online feature store or SQL view can materialize within the serving latency SLA.
- [ ] Cold-start entities (count = 0) receive explicit default indicators or smoothed priors identical between training and inference.
- [ ] Timezone conversion to UTC occurs identically in offline batch SQL/Python and online request handlers.
- [ ] Label maturity lag $\Delta_{\text{label}}$ matches real-world ingestion delay, not optimistic retrospective backfill timestamps.
