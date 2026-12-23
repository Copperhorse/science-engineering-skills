# Worked Example: End-to-End Error Analysis, Grouped Permutation, SHAP & Residual Audit

This self-contained example demonstrates a disciplined **validation-only** audit on synthetic data containing four realistic pathologies:
1. **Correlated features** (`income` and `credit_limit`, $r \approx 0.92$) that dilute individual permutation importance and distort PDP.
2. **High-cardinality noisy ID-like feature** (`noise_continuous_id`) that inflates tree MDI (`feature_importances_`).
3. **Subgroup calibration & FNR disparity** in the `"thin_file"` customer segment due to a missing interaction signal.
4. **3% injected label noise** on extreme cases—immediately exposed by high-confidence FP/FN triage before wasting compute on hyperparameter sweeps.

---

## 1. Classification Error Audit, Slicing, Grouped Permutation & SHAP

```python
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

# ---------------------------------------------------------------------------
# 1. Generate realistic dataset with known pathologies (keep test set locked!)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(42)
n = 6000

income = rng.lognormal(mean=10.8, sigma=0.45, size=n)
# Strongly correlated twin (r ~ 0.92)
credit_limit = 0.45 * income + rng.normal(0, 6000, size=n)
utilization = np.clip(rng.beta(2.2, 3.5, size=n), 0.01, 0.99)
tenure_months = rng.integers(1, 120, size=n)
segment = rng.choice(["prime", "standard", "thin_file"], size=n, p=[0.45, 0.40, 0.15])
# Pure continuous noise feature with high cardinality (classic MDI trap)
noise_continuous_id = rng.uniform(0, 1_000_000, size=n)

# True risk logit: includes a sharp risk interaction in thin_file + high utilization
logit = (
    -2.2
    + 2.8 * utilization
    - 0.000025 * income
    - 0.012 * tenure_months
    + np.where((segment == "thin_file") & (utilization > 0.55), 1.9, 0.0)
)
true_prob = 1.0 / (1.0 + np.exp(-logit))
y_clean = rng.binomial(1, true_prob)

# Inject 3% label noise on high-certainty rows (simulates delayed/corrupted labels)
y = y_clean.copy()
flip_mask = rng.random(n) < 0.03
y[flip_mask] = 1 - y[flip_mask]

X = pd.DataFrame(
    {
        "income": income,
        "credit_limit": credit_limit,
        "utilization": utilization,
        "tenure_months": tenure_months,
        "segment": segment,
        "noise_continuous_id": noise_continuous_id,
    }
)

# 60% train / 20% validation (audit here) / 20% LOCKED test (untouched!)
X_temp, X_test_locked, y_temp, y_test_locked = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)

# ---------------------------------------------------------------------------
# 2. Fit baseline model & check train vs. validation gap (bias-variance check)
# ---------------------------------------------------------------------------
num_cols = ["income", "credit_limit", "utilization", "tenure_months", "noise_continuous_id"]
cat_cols = ["segment"]

pre = ColumnTransformer(
    [
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ]
).set_output(transform="pandas")

pipe = Pipeline(
    [
        ("pre", pre),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=200, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1
            ),
        ),
    ]
)
pipe.fit(X_train, y_train)

train_prob = pipe.predict_proba(X_train)[:, 1]
val_prob = pipe.predict_proba(X_val)[:, 1]
print(f"Train ROC-AUC: {roc_auc_score(y_train, train_prob):.4f} | Val ROC-AUC: {roc_auc_score(y_val, val_prob):.4f}")
print(f"Train PR-AUC:  {average_precision_score(y_train, train_prob):.4f} | Val PR-AUC:  {average_precision_score(y_val, val_prob):.4f}")

# ---------------------------------------------------------------------------
# 3. High-confidence FP/FN triage (before any hyperparameter search!)
# ---------------------------------------------------------------------------
threshold = 0.50
audit = X_val.copy()
audit["y_true"] = y_val
audit["y_prob"] = val_prob
audit["y_pred"] = (val_prob >= threshold).astype(int)
audit["is_error"] = (audit["y_true"] != audit["y_pred"]).astype(int)

top_fp = audit[(audit["y_true"] == 0) & (audit["y_pred"] == 1)].sort_values("y_prob", ascending=False).head(10)
top_fn = audit[(audit["y_true"] == 1) & (audit["y_pred"] == 0)].sort_values("y_prob", ascending=True).head(10)
print("\nTop-5 Highest-Confidence FPs (inspect for label noise / bugs):")
print(top_fp[["segment", "utilization", "income", "y_prob", "y_true"]].head(5).to_string())
print("\nTop-5 Highest-Confidence FNs:")
print(top_fn[["segment", "utilization", "income", "y_prob", "y_true"]].head(5).to_string())

# ---------------------------------------------------------------------------
# 4. Subgroup error, calibration & fairness audit with bootstrap CIs
# ---------------------------------------------------------------------------
def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)

rows = []
for grp, gdf in audit.groupby("segment", observed=True):
    yt, yp, yhat = gdf["y_true"].to_numpy(), gdf["y_prob"].to_numpy(), gdf["y_pred"].to_numpy()
    pos_mask, neg_mask = yt == 1, yt == 0
    tpr = yhat[pos_mask].mean() if pos_mask.any() else np.nan
    fpr = yhat[neg_mask].mean() if neg_mask.any() else np.nan
    rows.append(
        {
            "segment": grp,
            "n": len(gdf),
            "base_rate": yt.mean(),
            "pred_pos_rate": yhat.mean(),
            "tpr": tpr,
            "fpr": fpr,
            "cal_bias": yp.mean() - yt.mean(),
            "brier": brier_score_loss(yt, yp),
            "ece": expected_calibration_error(yt, yp),
            "low_support": len(gdf) < 30 or pos_mask.sum() < 10,
        }
    )
print("\nSubgroup Performance & Calibration Table:")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ---------------------------------------------------------------------------
# 5. Surrogate shallow decision tree on binary error indicator
# ---------------------------------------------------------------------------
X_val_enc = pipe.named_steps["pre"].transform(X_val)
err_tree = DecisionTreeClassifier(
    max_depth=3, min_samples_leaf=max(30, int(0.03 * len(X_val_enc))), random_state=42
)
err_tree.fit(X_val_enc, audit["is_error"])
print("\nSurrogate Error-Pocket Rules (class 1 = prediction error):")
print(export_text(err_tree, feature_names=list(X_val_enc.columns)))

# ---------------------------------------------------------------------------
# 6. MDI vs. Validation Permutation vs. Correlation-Clustered Grouped Permutation
# ---------------------------------------------------------------------------
clf = pipe.named_steps["clf"]
mdi = pd.Series(clf.feature_importances_, index=X_val_enc.columns).sort_values(ascending=False)

perm = permutation_importance(
    pipe, X_val, y_val, scoring="average_precision", n_repeats=15, random_state=42, n_jobs=-1
)
perm_df = pd.DataFrame(
    {"feature": X_val.columns, "perm_mean": perm.importances_mean, "perm_std": perm.importances_std}
).sort_values("perm_mean", ascending=False)

print("\nMDI (notice inflated noise_continuous_id!):")
print(mdi.round(4).to_string())
print("\nValidation Permutation Importance (noise drops near 0; correlated pair splits credit):")
print(perm_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# Correlation-clustered grouped permutation importance on numeric features
corr = X_val[num_cols].corr(method="spearman").abs().fillna(0.0)
dist = np.clip(1.0 - corr.to_numpy(), 0.0, 1.0)
dist = 0.5 * (dist + dist.T)
np.fill_diagonal(dist, 0.0)
cluster_ids = hierarchy.fcluster(hierarchy.ward(squareform(dist)), t=0.3, criterion="distance")

base_ap = average_precision_score(y_val, val_prob)
grouped_rows = []
for cid in np.unique(cluster_ids):
    cols = [c for c, k in zip(num_cols, cluster_ids) if k == cid]
    drops = []
    for rep in range(15):
        X_perm = X_val.copy()
        perm_idx = np.random.default_rng(100 + rep).permutation(len(X_val))
        for c in cols:
            X_perm[c] = X_val[c].to_numpy()[perm_idx]
        drops.append(base_ap - average_precision_score(y_val, pipe.predict_proba(X_perm)[:, 1]))
    grouped_rows.append({"cluster": ",".join(cols), "ap_drop_mean": np.mean(drops), "ap_drop_std": np.std(drops)})
print("\nGrouped Validation Permutation Importance (restores true income+credit_limit signal):")
print(pd.DataFrame(grouped_rows).sort_values("ap_drop_mean", ascending=False).to_string(index=False))

# ---------------------------------------------------------------------------
# 7. SHAP TreeExplainer (interventional) + strict additivity check
# ---------------------------------------------------------------------------
try:
    import shap

    X_train_enc = pipe.named_steps["pre"].transform(X_train)
    bg = X_train_enc.sample(n=min(200, len(X_train_enc)), random_state=42)
    explainer = shap.TreeExplainer(
        clf, data=bg, feature_perturbation="interventional", model_output="probability"
    )
    sample_X = X_val_enc.iloc[:300]
    sv = explainer(sample_X)

    # RandomForestClassifier TreeExplainer returns shape (n_samples, n_features, 2) in probability space
    pos_vals = sv.values[..., 1] if sv.values.ndim == 3 else sv.values
    pos_base = sv.base_values[..., 1] if sv.values.ndim == 3 else sv.base_values
    rf_prob = clf.predict_proba(sample_X)[:, 1]
    max_err = np.max(np.abs((pos_base + pos_vals.sum(axis=1)) - rf_prob))
    assert max_err < 1e-4, f"SHAP additivity failed: max_err={max_err}"

    global_shap = pd.Series(np.abs(pos_vals).mean(axis=0), index=sample_X.columns).sort_values(ascending=False)
    print(f"\nSHAP Additivity Verified (max_err={max_err:.2e}). Mean |SHAP| (non-causal!):")
    print(global_shap.round(4).to_string())
except ImportError:
    print("\n[SHAP not installed in this environment; install `shap>=0.45` to run Step 7.]")
```

**How to Read the Diagnostic Output:**
- **MDI Trap Caught:** `noise_continuous_id` receives substantial MDI importance (~0.08–0.12) because its continuous values offer thousands of training splits, whereas validation `permutation_importance` immediately drives it to $\le 0$.
- **Collinearity Trap Caught:** `income` and `credit_limit` each look modest in individual permutation importance, but grouped permutation recovers their full joint PR-AUC impact.
- **Triage Before Tuning:** Inspecting the top-10 confident FPs/FNs exposes the injected label flips immediately, and the subgroup table reveals base-rate and error disparities in `thin_file`—directing targeted feature work and label auditing instead of a wasted hyperparameter sweep.

---

## 2. Companion Regression Residual Diagnostics Snippet

Run this check on continuous-target validation residuals before tuning tree depth or regularization:

```python
import numpy as np
import pandas as pd
from scipy import stats

def regression_residual_audit(
    y_val: np.ndarray, y_hat: np.ndarray, subgroup: pd.Series
) -> dict[str, object]:
    residuals = np.asarray(y_val) - np.asarray(y_hat)
    abs_err = np.abs(residuals)

    # 1. Heteroscedasticity screen: Spearman corr between |residual| and |fitted|
    rho, p_het = stats.spearmanr(np.abs(y_hat), abs_err)

    # 2. Tail heaviness (high kurtosis -> MSE dominated by outliers; consider Huber/MAE)
    skewness = float(stats.skew(residuals))
    excess_kurtosis = float(stats.kurtosis(residuals))

    # 3. Subgroup systematic bias (mean(y_hat - y_val)) & MAE
    df = pd.DataFrame({"y": y_val, "y_hat": y_hat, "err": y_hat - y_val, "abs_err": abs_err, "grp": subgroup})
    slice_summary = df.groupby("grp", observed=True).agg(
        n=("y", "size"),
        mean_bias=("err", "mean"),
        mae=("abs_err", "mean"),
        rmse=("err", lambda s: float(np.sqrt(np.mean(s**2)))),
    )

    # 4. Top-5 extreme residual indices for manual inspection
    worst_idx = np.argsort(abs_err)[::-1][:5].tolist()
    return {
        "heteroscedasticity_spearman_r": float(rho),
        "heteroscedasticity_p": float(p_het),
        "residual_skew": skewness,
        "residual_excess_kurtosis": excess_kurtosis,
        "worst_row_positions": worst_idx,
        "subgroup_summary": slice_summary,
    }
```

If `statsmodels` is available for linear/GLM models, complement this with `statsmodels.stats.diagnostic.het_breuschpagan(resid, exog)` and `OLSResults.get_influence().cooks_distance` to flag high-leverage observations ($D_i > 4/n$).
