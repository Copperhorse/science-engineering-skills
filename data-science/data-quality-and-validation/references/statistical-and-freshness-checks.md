# Statistical Assertions, Freshness SLAs & Alert Fatigue Control

Use this reference when adding volume anomaly bounds, distribution drift checks, or freshness/completeness SLAs to a validation suite.

---

## 1. Why p-Values Alone Fail in Production Data Validation

Standard hypothesis tests (two-sample KS, chi-square, t-test) test whether two samples come from *identically* equal distributions. With large batch sizes ($N > 50{,}000$), trivial shifts (e.g., mean price moving by \$0.02) yield $p < 10^{-10}$, causing constant false alarms.

**Rule:** Always gate production statistical checks on **effect-size metrics** (PSI, KS statistic $D$, Jensen-Shannon divergence, standardized mean/quantile shift) with a **minimum sample size** ($N \ge 200$ per window), rather than raw $p$-values.

---

## 2. Distribution Shift Metrics & Practical Thresholds

### Population Stability Index (PSI) — Continuous (Binned) & Categorical

For baseline bin proportions $p_i$ and current batch proportions $q_i$ (clipped to $\epsilon = 10^{-6}$ to prevent $\ln(0)$):

$$\text{PSI} = \sum_{i=1}^{k} (q_i - p_i) \ln\left(\frac{q_i}{p_i}\right)$$

- **Binning:** Fit quantile edges (typically 10 deciles) strictly on the **baseline/reference** dataset and reuse those exact bin edges on incoming batches; include explicit out-of-range bins (`-inf` to min, max to `+inf`) and a dedicated `MISSING` bin.
- **Standard heuristic bands** (calibrate per domain against historical non-incident batches):
  - `PSI < 0.10`: Normal variation (`PASS`)
  - `0.10 <= PSI < 0.25`: Moderate shift (`WARN` — investigate)
  - `PSI >= 0.25`: Major shift (`WARN` or `FAIL` for high-stakes ML features)

### Two-Sample Kolmogorov-Smirnov (KS) Statistic $D$ — Continuous Features

$$D = \sup_x |F_{\text{ref}}(x) - F_{\text{cur}}(x)| \in [0, 1]$$

- Use `scipy.stats.ks_2samp(ref, cur).statistic` (the effect size $D$, representing max vertical CDF gap), not `pvalue < 0.05` alone.
- Typical guardrails: `D > 0.10` (`WARN`), `D > 0.20` (`ALERT`), requiring $N_{\text{ref}}, N_{\text{cur}} \ge 200$.
- **Limitation:** KS is most sensitive near the median and less sensitive in extreme tails; pair with `p01` / `p99` quantile bounds when outliers matter.

### Jensen-Shannon Divergence (JSD) / Total Variation Distance (TVD) — Categoricals

- **TVD** $= \frac{1}{2} \sum_c |q_c - p_c| \in [0, 1]$ has an immediate operational interpretation: the fraction of probability mass that moved across categories.
- **Unseen-category check:** Track `unseen_mass = sum(q_c for c not in baseline_categories)`. Alert if `unseen_mass > 0.01` (1% of rows) even if overall TVD is small.

### Minimal Verified Python Implementation (NumPy / SciPy)

```python
import numpy as np
from scipy.stats import ks_2samp

def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> float:
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) < 200 or len(cur) < 200:
        raise ValueError("Insufficient sample size for reliable PSI (need >= 200 non-null rows each).")
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    p = np.clip(ref_counts / ref_counts.sum(), eps, 1.0)
    q = np.clip(cur_counts / cur_counts.sum(), eps, 1.0)
    return float(np.sum((q - p) * np.log(q / p)))

def numeric_drift_summary(ref: np.ndarray, cur: np.ndarray) -> dict[str, float]:
    ref_clean = ref[~np.isnan(ref)]
    cur_clean = cur[~np.isnan(cur)]
    ks_res = ks_2samp(ref_clean, cur_clean)
    return {
        "psi": compute_psi(ref_clean, cur_clean),
        "ks_stat": float(ks_res.statistic),
        "ref_null_rate": float(np.isnan(ref).mean()),
        "cur_null_rate": float(np.isnan(cur).mean()),
        "p99_ratio": float(np.quantile(cur_clean, 0.99) / max(abs(np.quantile(ref_clean, 0.99)), 1e-9)),
    }
```

---

## 3. Row-Count & Volume Anomaly Bounds

Raw mean/std z-scores break down when daily volume has weekly seasonality (weekday vs. weekend) or occasional backfill spikes.

### Robust Modified Z-Score (MAD-Based)

Compare today's row count $x_t$ against a **same-day-of-week** trailing window (e.g., last 8 Mondays, or last 28 days for non-seasonal streams):

$$M_t = \frac{0.6745 \cdot (x_t - \text{median}(x_{\text{hist}}))}{\text{MAD}(x_{\text{hist}})}$$

where $\text{MAD} = \text{median}(|x_i - \text{median}(x_{\text{hist}})|)$.

- Guard against `MAD == 0` (e.g., fixed-size reference tables) by adding a floor `max(MAD, 0.05 * median)` or using percentage-deviation bounds (`abs(x_t - med) / med > 0.25`).
- Always enforce an **absolute floor** (`row_count >= min_expected_rows`, e.g., `> 0`) as a hard `error` check, independent of the trailing statistical band—otherwise a multi-day outage drags the rolling baseline down to zero and silences future alerts.

```python
import numpy as np

def check_volume_anomaly(
    current_count: int,
    history_counts: list[int],
    min_absolute_rows: int = 1,
    warn_z: float = 3.0,
    error_z: float = 5.0,
) -> dict:
    if current_count < min_absolute_rows:
        return {"status": "FAIL", "reason": "below_min_absolute_rows", "current": current_count}
    if len(history_counts) < 7:
        return {"status": "PASS", "reason": "warmup_window", "current": current_count}
    arr = np.asarray(history_counts, dtype=float)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = max(mad, 0.05 * max(med, 1.0))
    mod_z = 0.6745 * (current_count - med) / scale
    status = "FAIL" if abs(mod_z) >= error_z else ("WARN" if abs(mod_z) >= warn_z else "PASS")
    return {"status": status, "modified_z": round(mod_z, 3), "median": med, "current": current_count}
```

---

## 4. Freshness & Completeness SLAs

Always distinguish **two timestamps** to pinpoint whether an incident is an upstream producer outage or a pipeline delay:

1. **Event-time lag (`NOW_UTC - MAX(event_ts_utc)`):** Measures how old the freshest business event is. High lag + fresh ingestion timestamp means the *producer stopped emitting events* (or clocks are skewed).
2. **Ingestion-time lag (`NOW_UTC - MAX(ingested_at_utc)`):** Measures how long since the pipeline successfully loaded data. High lag means the *ingestion job is stuck or failing*.
3. **Future-timestamp check (`MAX(event_ts_utc) > NOW_UTC + INTERVAL '5 minutes'`):** Catches timezone conversion bugs (e.g., local UTC+5 stored as naive and treated as UTC) and client clock skew.
4. **Partition completeness:** Verify every expected partition key (e.g., all 24 hourly partitions for yesterday, or all active regional shards) is present and non-empty before downstream daily rollups run.

### SQL Freshness & Future-Clock Gate

```sql
SELECT
    COUNT(*) AS row_count,
    MAX(ordered_at_utc) AS max_event_ts,
    MAX(ingested_at_utc) AS max_ingested_ts,
    EXTRACT(EPOCH FROM (CURRENT_TIMESTAMP - MAX(ordered_at_utc))) / 60.0 AS event_lag_minutes,
    EXTRACT(EPOCH FROM (CURRENT_TIMESTAMP - MAX(ingested_at_utc))) / 60.0 AS ingest_lag_minutes,
    COUNT(*) FILTER (WHERE ordered_at_utc > CURRENT_TIMESTAMP + INTERVAL '5 minutes') AS future_rows
FROM raw_orders
WHERE order_date_utc >= CURRENT_DATE - INTERVAL '2 days';
```

### dbt Core Source Freshness (`models/sources.yml`)

```yaml
version: 2
sources:
  - name: raw_ecommerce
    loaded_at_field: ingested_at_utc
    freshness:
      warn_after: {count: 90, period: minute}
      error_after: {count: 4, period: hour}
    tables:
      - name: orders
        filter: "order_date_utc >= CURRENT_DATE - INTERVAL '2 days'"
```

Run via `dbt source freshness` prior to `dbt build`.

---

## 5. Preventing Alert Fatigue

| Anti-Pattern | Failure Mode | Concrete Fix |
|---|---|---|
| Testing 100 columns with `p < 0.05` every hour | Multiple testing guarantees ~5 false positives per hour even under zero drift | Restrict alerts to critical contract columns; use effect-size bounds (PSI / TVD / MAD z-score) instead of $p$-values. |
| Single-batch paging on soft drift | Transient flash sales or holiday spikes wake engineers at 3 AM | Require **hysteresis** (e.g., 2 consecutive breaching windows) or route soft drift to `WARN` digest rather than paging. |
| Static row-count thresholds on growing business | Thresholds go stale within months as traffic grows 2x | Use rolling same-day-of-week median + MAD bounds paired with a hard non-zero floor. |
| Re-alerting on historical partitions | One bad partition from 3 days ago fires alerts every run indefinitely | Scope validation to the active incremental partition / lookback watermark (`order_date_utc >= CURRENT_DATE - 2`). |
| Uncalibrated thresholds | Guessed bounds (`PSI > 0.05`) fire constantly on day 1 | Backtest every statistical rule across the last 30–90 days of known-good historical batches before enabling alerts. |
