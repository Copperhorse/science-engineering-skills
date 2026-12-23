# EDA Visualization Selection & Scalable Plotting Guide

Exploratory plots exist to expose structure, anomalies, multimodality, gaps, and subgroup shifts that summary statistics hide (e.g., Anscombe's Quartet and Datasaurus Dozen). Choose chart encodings by variable type, sample size, and perceptual accuracy—never by aesthetic novelty.

---

## 1. Chart Selection Matrix

| Variable Combination | Primary Recommended Charts | When to Prefer Each Variant | Avoid / Watch Out For |
|---|---|---|---|
| **1 Continuous** | **Histogram + Rug**, **ECDF**, **Box + Strip** | Use **Histogram** (Freedman-Diaconis bin width $h = 2\,\mathrm{IQR}\cdot n^{-1/3}$) to inspect modality/gaps; use **ECDF** for exact quantiles with zero binning sensitivity and clean multi-group overlays. | **KDE alone** hides sample size, bleeds density below hard bounds (e.g., negative density for strictly positive durations), and oversmooths spikes/censoring. |
| **1 Categorical (low card., $\le 20$)** | **Sorted Horizontal Bar Chart** | Sort bars by frequency (or natural ordinal order if ordered); annotate exact counts and percentages. | Pie charts and donut charts (area/angle comparisons are inaccurate); alphabetical sorting hides rank structure. |
| **1 Categorical (high card., $> 20$)** | **Top-$K$ + "Other" Bar** + **Rank-Frequency (log-log) Plot** | Show top 15–20 categories plus aggregated `"Other (N categories)"` bar; pair with cumulative coverage curve to expose long-tail concentration. | Plotting 100+ unreadable category bars or silently hiding `"Other"` mass. |
| **1 Continuous × 1 Categorical** | **Box + Jittered Strip** ($n \le 2{,}000$), **Violin + Inner Quartiles** ($n > 2{,}000$), **Faceted Histograms / Overlaid ECDFs** | Boxplot alone hides bimodality and sample sizes—always pair with raw points (small $n$), violin density (large $n$), and per-group $n$ labels. | Bar charts of group means with $\pm 1\,\text{SD}$ error bars (dynamite plots) hide skew, multimodality, and outliers. |
| **2 Continuous ($n \le 10{,}000$)** | **Scatter Plot** with `alpha`, **Scatter + Marginal Histograms** | Add LOWESS or binned median + IQR ribbon to distinguish trend from noise without assuming linearity. | Solid opaque markers (`alpha=1.0`) causing overplotting that obscures dense cores. |
| **2 Continuous ($n > 10{,}000$)** | **Hexbin / 2D Histogram** (log color scale), **Contour Density**, **Binned Quantile Ribbon** | Pre-aggregate into bins or quantiles before rendering; log-scale bin counts so sparse outliers remain visible alongside dense clusters. | Feeding raw $10^5\text{–}10^7$ points into `plt.scatter` (slow, huge vector files, solid ink blob). |
| **2 Categorical** | **Row-Normalized Heatmap** or **Stacked Bar with $n$ Labels**, **Standardized Residual Heatmap** | Show row-normalized proportions $P(Y \mid X)$ alongside raw counts; plot Pearson residuals $(O - E)/\sqrt{E}$ to highlight over/under-represented cells. | Raw-count heatmaps when marginal sizes differ by orders of magnitude (big categories drown out small ones). |
| **Time Series (1+ Continuous × Time)** | **Line Plot (breaks on gaps)**, **Rolling Quantile Band (p10/p50/p90)**, **Seasonal Subseries** | Break lines across missing intervals (do not silently draw straight chords over outages); overlay raw points when sampling is irregular. | Dual y-axes with independent scales (arbitrary visual crossings); cropping y-axis dramatically without explicit callout. |
| **Missingness Structure** | **Missingness Rate Bar** + **Co-occurrence Heatmap** + **Missingness-Over-Time Line** | Order columns by missingness rate or hierarchical clustering to expose synchronized upstream join failures. | Inspecting overall missingness without stratifying by time or source system. |
| **Multivariate ($3+$ vars)** | **Clustered Correlation Heatmap** (Spearman & Pearson), **Small Multiples (Facets)**, **Pairplot on Sample** | Use small multiples (shared axes!) for subgroup comparisons; annotate sample size per facet. | Encoding $> 4$ aesthetics simultaneously (color + shape + size + hue + opacity) or 3D perspective plots. |

---

## 2. Perceptual Pitfalls & Honest Design Rules

1. **Zero baseline for length encodings:** Bar charts encode magnitude by length and **must** start at 0. Line charts and scatter plots encode position and may zoom the y-axis, provided the zoomed range is obvious and labeled.
2. **Never use dual y-axes for comparison:** Changing the relative scaling of two y-axes can fabricate or erase apparent intersections and correlations. Use stacked vertically aligned subplots with a shared x-axis instead.
3. **Colorblind-safe, perceptually uniform palettes:**
   - Sequential numeric magnitude: `viridis`, `cividis`, `magma`, `Blues`.
   - Diverging around a meaningful zero/midpoint (correlations, residuals, deltas): `RdBu_r`, `coolwarm`, explicitly centered via `TwoSlopeNorm(vcenter=0)` or `vmin=-1, vmax=1`.
   - Categorical ($\le 8$ distinct hues): Okabe-Ito or `tab10`; beyond 8 categories, use faceting or top-$K$ grouping.
   - **Never** use rainbow/jet colormaps (false visual boundaries and broken luminance monotonicity).
4. **Log-scale honesty:** When applying log transforms to heavy-tailed positive variables, handle zeros explicitly (plot $P(X=0)$ in a separate annotation/panel and log-plot $X > 0$, rather than silently dropping zeros or distorting small values with arbitrary `+1` offsets without noting it).
5. **Show uncertainty and sample size:** Every group chart or stratified proportion must disclose $n$ (e.g., `Enterprise (n=412)` vs. `Trial (n=18,900)`) so small-sample spikes are not misread as stable patterns.
6. **Subgroup & Simpson's paradox guard:** Always facet key scatter or bar charts by time period or major cohort before concluding a global trend holds uniformly.

---

## 3. Scalable Visualization for 1M+ Rows

Never pass millions of raw rows directly into matplotlib or seaborn. Separate **data aggregation** (Polars/DuckDB) from **rendering** (matplotlib).

### Pattern 1: Pre-Aggregate Histograms, ECDFs, and 2D Bins in Polars / DuckDB
Compute bin edges and counts out-of-core, then plot only the compact bin table (typically 50–2,500 rows):

```python
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# Pre-aggregate a 2D density grid on a large Parquet file via Polars LazyFrame
lf = pl.scan_parquet("events.parquet").select(["session_sec", "revenue_usd"]).drop_nulls()

# Compute robust bounds (p01..p99) first so extreme outliers do not collapse all bins
bounds = lf.select([
    pl.col("session_sec").quantile(0.01).alias("x_lo"),
    pl.col("session_sec").quantile(0.99).alias("x_hi"),
    pl.col("revenue_usd").quantile(0.01).alias("y_lo"),
    pl.col("revenue_usd").quantile(0.99).alias("y_hi"),
]).collect()

x_lo, x_hi = bounds["x_lo"][0], bounds["x_hi"][0]
y_lo, y_hi = bounds["y_lo"][0], bounds["y_hi"][0]
n_bins = 60

grid = (
    lf.filter(
        pl.col("session_sec").is_between(x_lo, x_hi)
        & pl.col("revenue_usd").is_between(y_lo, y_hi)
    )
    .with_columns([
        (((pl.col("session_sec") - x_lo) / (x_hi - x_lo + 1e-12)) * n_bins)
        .floor().clip(0, n_bins - 1).cast(pl.Int32).alias("bx"),
        (((pl.col("revenue_usd") - y_lo) / (y_hi - y_lo + 1e-12)) * n_bins)
        .floor().clip(0, n_bins - 1).cast(pl.Int32).alias("by"),
    ])
    .group_by(["bx", "by"])
    .len()
    .collect()
)

mat = np.zeros((n_bins, n_bins), dtype=np.float64)
mat[grid["by"].to_numpy(), grid["bx"].to_numpy()] = grid["len"].to_numpy()

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(
    np.log1p(mat),
    origin="lower",
    aspect="auto",
    extent=[x_lo, x_hi, y_lo, y_hi],
    cmap="viridis",
)
fig.colorbar(im, ax=ax, label="log(1 + row count)")
ax.set_xlabel("Session Duration (sec, clipped p01–p99)")
ax.set_ylabel("Revenue (USD, clipped p01–p99)")
ax.set_title("2D Density (Out-of-Core Pre-Aggregated)")
fig.tight_layout()
fig.savefig("eda_2d_density.png", dpi=150)
plt.close(fig)  # Prevent memory leaks in batch EDA scripts
```

### Pattern 2: Deterministic Stratified Sampling + Explicit Captioning
When inspecting individual records (e.g., scatter plots with rare positive class overlay):
- Keep **100% of the rare minority class** (if $\le 20{,}000$ rows) and draw a **deterministic random sample** (e.g., $20{,}000$ rows, fixed seed) of the majority class.
- Always state the exact sampling rule in the plot subtitle (e.g., `"All 1,840 fraud rows + 20,000 sampled non-fraud rows (seed=42); density not to class scale"`).

### Pattern 3: Memory-Safe Batch Rendering
- Always call `plt.close(fig)` after saving figures in loops; unclosed matplotlib figures accumulate RAM rapidly.
- Use `rasterized=True` on scatter/mesh artists when exporting vector formats (`.pdf`/`.svg`) so files stay kilobytes instead of hundreds of megabytes.
- Set `matplotlib.use("Agg")` in headless/CLI environments before importing `pyplot`.
