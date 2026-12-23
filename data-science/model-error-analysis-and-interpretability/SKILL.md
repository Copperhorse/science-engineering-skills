---
name: model-error-analysis-and-interpretability
description: Diagnoses where and why ML models fail before hyperparameter tuning, and audits feature attributions and subgroup fairness rigorously. Covers high-confidence FP/FN triage, subgroup/quantile/temporal error slicing, error clustering, regression residual diagnostics (heteroscedasticity, leverage, Q-Q, subgroup bias), bias-variance learning curves, MDI caveats, validation and grouped permutation importance, SHAP (Tree/Linear/KernelExplainer, interventional vs. tree-path-dependent, SHAP != causal effect), PDP/ICE vs. ALE under correlation, and subgroup calibration and fairness impossibility tradeoffs. Activate after baseline evaluation or before deployment; hand off metric/threshold tuning to model-evaluation-and-threshold-optimization, leakage checks to model-validation-and-data-leakage-audit, and causal interventions to experimental-design-and-causal-inference.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-science
---

# Model Error Analysis & Interpretability

## Purpose & Scope

Diagnose **where** and **why** trained classification or regression models fail on held-out validation data—and explain model behavior honestly—*before* spending compute on blind hyperparameter sweeps or promoting models to production.

**Scope Boundaries & Handoffs:**
- **Upstream:** Ensure uncontaminated splits via `model-validation-and-data-leakage-audit` and baseline metrics, probability calibration, and operating thresholds via `model-evaluation-and-threshold-optimization` first.
- **Downstream / Adjacent:** Hand off new representations or leak-free encodings discovered during error analysis to `feature-engineering`; model tuning/pipelines to `scikit-learn-model-development`; temporal autocorrelation/regime modeling to `time-series-analysis-and-forecasting`; interventional policy questions ("what happens if we change feature $X$?") to `experimental-design-and-causal-inference`; final promotion audits to `scientific-methodology-reviewer`.

---

## When to Activate

- A model's aggregate validation score plateaus and the team is tempted to run a large hyperparameter search without knowing the failure modes.
- Stakeholders ask which features drive predictions, why specific high-stakes decisions occurred, or whether the model relies on shortcuts/proxies.
- Regression predictions show systematic bias across value ranges, heavy tail errors, or unequal variance.
- Preparing a people-impacting model (credit, hiring, healthcare, pricing, risk) for deployment where subgroup error disparities and calibration gaps must be audited.
- Post-deployment monitoring flags performance degradation on specific cohorts, time windows, or input regimes.

---

## Prerequisites & Initial Inspection

Before computing attributions or slicing errors, inspect the environment and audit invariants:

1. **Runtime & library versions:** Verify installed versions (`python -c "import sklearn, numpy, pandas, scipy; print(sklearn.__version__, numpy.__version__)"` and check whether `shap` and `statsmodels` are installed). Never invoke deprecated APIs.
2. **Partition discipline:** Perform all iterative error analysis strictly on **out-of-fold or validation** predictions. Keep the final held-out test set locked until all data, feature, and model revisions are frozen.
3. **Artifact & schema check:** Confirm availability of raw validation features `X_val` (pre-encoding for readable slicing), true targets `y_val`, predicted probabilities/scores `y_prob` (or continuous `y_hat`), operating threshold, subgroup metadata, and timestamps/entity IDs.
4. **Collinearity & support check:** Compute the feature correlation matrix (Spearman/Pearson and Cramér's V / association) and subgroup row counts up front. High collinearity ($|r| > 0.7$) invalidates naive MDI, ungrouped permutation importance, and PDP; slices with $n < 30$ produce noisy rate estimates.
5. **Compute budget:** Check CPU cores and RAM before choosing explainers (`TreeExplainer` vs. `KernelExplainer`) or bootstrap/permutation repeat counts.

---

## Decision-Making Framework

Select diagnostic and interpretability methods based on data structure and decision goal. For mathematical details and correlation pitfalls, open [references/interpretability-methods-and-pitfalls.md](references/interpretability-methods-and-pitfalls.md). For slicing taxonomies and fairness math, open [references/error-slicing-and-fairness-audits.md](references/error-slicing-and-fairness-audits.md).

| Method | Best Used For | Unsuitable / Misleading When | Primary Alternative / Mitigation |
|---|---|---|---|
| **High-Confidence Error Triage** | Ranking top FP/FN by confidence or loss to expose label noise, missing features, or bugs | Evaluated on training data (memorized errors) or ignoring asymmetric FP/FN business costs | Out-of-fold cost-weighted loss triage + manual review of top 50–100 rows |
| **Error Slicing & Surrogate Tree** | Exposing subgroup, quantile, temporal, or multi-feature interaction failure pockets | Tiny slices ($n < 30$) without CIs or multiple-testing control | Gate by minimum support, report Wilson/bootstrap CIs, apply FDR control |
| **Learning Curves** | Separating underfitting (high bias), overfitting (high variance), and Bayes/label noise | Time-series data split randomly instead of expanding temporal windows | Temporal expanding-window learning curves; inspect train–val gap first |
| **Tree MDI (`feature_importances_`)** | Quick sanity check of split usage *only* on uncorrelated, same-scale features | Continuous vs. binary mix, high-cardinality features, or measuring generalization | Validation `permutation_importance` or grouped permutation importance |
| **Validation Permutation Importance** | Model-agnostic generalization impact on held-out validation data | Strongly correlated feature pairs ($|r| > 0.7$): importance splits/drops toward 0 | Hierarchical correlation-clustered **grouped** permutation importance |
| **SHAP (`TreeExplainer` / `LinearExplainer`)** | Consistent local attributions and global interaction summaries for tree/linear models | Interpreted as **causal levers** or used with default `KernelExplainer` on large tables | State interventional vs. tree-path-dependent semantics; hand off causal Qs |
| **PDP vs. ICE vs. ALE** | Visualizing marginal feature–prediction shape | Correlated features (PDP averages over impossible OOD combinations) | Plot **ICE** for heterogeneity and **ALE** for correlated features |

---

## Step-by-Step Workflow

Execute this sequence on **validation / out-of-fold** data before launching another hyperparameter sweep:

1. **Lock Validation Scope & Compute Bias-Variance Baseline:**
   - Compare train vs. validation metrics and generate learning curves (`sklearn.model_selection.learning_curve` with the project's true CV splitter).
   - *Branch point:* High train error + high val error $\rightarrow$ high bias (missing features, under-parameterized model, or noisy labels). Near-zero train error + high val error $\rightarrow$ high variance (overfitting, leakage, or insufficient data).
2. **Triage Highest-Confidence Errors (Classification) or Extreme Residuals (Regression):**
   - **Classification:** Extract top-K highest-confidence False Positives (`y=0`, highest `y_prob`) and False Negatives (`y=1`, lowest `y_prob`). Classify each into an explicit taxonomy: *label noise*, *missing feature*, *data/parsing bug*, *OOD/rare regime*, or *irreducible ambiguity*.
   - **Regression:** Inspect residuals $r_i = y_i - \hat{y}_i$ vs. fitted $\hat{y}_i$, scale-location ($\sqrt{|r_i|}$ vs. $\hat{y}_i$), Q-Q plots, subgroup mean bias ($\text{mean}(\hat{y}-y)$), and high-leverage/Cook's distance outliers.
   - *Gate:* If $>20\%$ of top-confidence errors are label errors or pipeline bugs, halt model tuning and fix data/labels first.
3. **Slice Errors Systematically & Cluster Failure Modes:**
   - Compute primary metrics + uncertainty intervals across business segments, feature quantiles, temporal cohorts, missingness counts, and input lengths.
   - Fit a shallow surrogate decision tree (`max_depth=3`, `min_samples_leaf=max(30, int(0.02*n))`) predicting binary error `is_error` (or squared residual) to uncover multi-feature failure pockets. Cluster error rows (or their SHAP vectors) to separate distinct failure mechanisms.
4. **Audit Collinearity Before Running Feature Attribution:**
   - Compute pairwise correlations (`abs(corr)`) and cluster features with distance $1 - |r|$. Never interpret single-feature permutation importance or PDP without checking whether a feature has a near-duplicate.
5. **Compute Global & Local Attributions with Explicit Semantics:**
   - Run validation `permutation_importance` (`n_repeats >= 10`) AND grouped permutation importance across correlated clusters.
   - Compute SHAP values with the specialized explainer (`TreeExplainer` or `LinearExplainer`), explicitly documenting whether `feature_perturbation` is `"tree_path_dependent"` or `"interventional"` (with background sample). Inspect local waterfall/force explanations specifically on the top-K failure cases from Step 2.
   - Plot ICE curves alongside PDP, or compute ALE when features are correlated.
6. **Audit Subgroup Calibration & Fairness Tradeoffs:**
   - For every relevant subgroup with adequate support, report sample size, base rate, positive prediction rate, TPR, FPR, PPV, Brier score, and ECE with confidence intervals.
   - Document mathematical tradeoffs (e.g., unequal base rates prevent simultaneous calibration and equalized odds) rather than silently optimizing one criterion.
7. **Produce a Ranked Remediation Backlog:**
   - Convert findings into concrete next steps ordered by expected ROI: (a) label/data bug fixes, (b) targeted features (`feature-engineering`), (c) loss/calibration/threshold adjustments (`model-evaluation-and-threshold-optimization`), (d) capacity/regularization tuning (`scikit-learn-model-development`), or (e) causal experiment design (`experimental-design-and-causal-inference`).

---

## Technical Implementation

See [examples/error-analysis-and-shap.md](examples/error-analysis-and-shap.md) for a complete, runnable end-to-end script including synthetic pathologies, grouped permutation importance, SHAP verification, and regression diagnostics.

### High-Confidence Error Triage & Surrogate Error Tree

```python
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

def extract_top_errors(
    X_val: pd.DataFrame, y_val: pd.Series, y_prob: np.ndarray, threshold: float = 0.5, k: int = 25
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = X_val.copy()
    df["y_true"] = np.asarray(y_val)
    df["y_prob"] = np.asarray(y_prob)
    df["y_pred"] = (df["y_prob"] >= threshold).astype(int)
    df["is_error"] = (df["y_true"] != df["y_pred"]).astype(int)

    top_fp = df[(df["y_true"] == 0) & (df["y_pred"] == 1)].sort_values("y_prob", ascending=False).head(k)
    top_fn = df[(df["y_true"] == 1) & (df["y_pred"] == 0)].sort_values("y_prob", ascending=True).head(k)
    return top_fp, top_fn

def fit_error_surrogate(X_encoded: pd.DataFrame, is_error: np.ndarray) -> str:
    min_leaf = max(30, int(0.02 * len(X_encoded)))
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=min_leaf, random_state=42)
    tree.fit(X_encoded, is_error)
    return export_text(tree, feature_names=list(X_encoded.columns))
```

### Validation Permutation Importance & SHAP Additivity Check

```python
import shap
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.inspection import permutation_importance

# 1. Validation permutation importance (never fit on train!)
perm = permutation_importance(
    pipeline, X_val, y_val, scoring="average_precision", n_repeats=15, random_state=42, n_jobs=-1
)

# 2. Cluster correlated numeric features before interpreting permutation drops
corr = X_val.select_dtypes("number").corr(method="spearman").abs().fillna(0.0)
dist = np.clip(1.0 - corr.to_numpy(), 0.0, 1.0)
dist = 0.5 * (dist + dist.T)
np.fill_diagonal(dist, 0.0)
linkage = hierarchy.ward(squareform(dist))
clusters = hierarchy.fcluster(linkage, t=0.3, criterion="distance")  # |r| >= ~0.7 grouped

# 3. TreeExplainer with explicit interventional background & additivity verification
rng = np.random.default_rng(42)
bg_idx = rng.choice(len(X_train_t), size=min(200, len(X_train_t)), replace=False)
explainer = shap.TreeExplainer(
    tree_model, data=X_train_t[bg_idx], feature_perturbation="interventional", model_output="probability"
)
sv = explainer(X_val_t[:500])  # shap.Explanation object
# Verify local accuracy on positive class (binary classifiers may return 2D or 3D values)
vals = sv.values[..., 1] if sv.values.ndim == 3 else sv.values
base = sv.base_values[..., 1] if sv.values.ndim == 3 else sv.base_values
raw_pred = tree_model.predict_proba(X_val_t[:500])[:, 1]
assert np.allclose(base + vals.sum(axis=1), raw_pred, atol=1e-4)
```

*(Note: Default `TreeExplainer` outputs log-odds/raw margins for GBDTs unless `model_output="probability"` is set with interventional background; match `raw_pred` to `decision_function` or `predict_proba` accordingly.)*

---

## Validation & Quality Assurance

Run these concrete verification checks before trusting or presenting any diagnostic report:

- **Zero test-set leakage:** Confirm every slice metric, surrogate tree, permutation run, and SHAP explanation used validation or out-of-fold rows only.
- **SHAP additivity & output-space check:** Assert `base_values + shap_values.sum(axis=1)` equals the model's exact output space (log-odds vs. probability vs. raw regression prediction) within `1e-4`.
- **Statistical support gating:** Flag any subgroup with $n < 30$ (or $< 10$ positive events) as underpowered; attach Wilson or bootstrap 95% CIs to all subgroup error and fairness gaps.
- **Permutation stability:** Verify `importances_mean` exceeds `2 * importances_std` across `n_repeats >= 10` before ranking a feature as genuinely informative.
- **Causal sanity check:** Review every narrative conclusion to ensure no attribution claim uses causal verbs ("increasing $X$ will reduce churn by $Y$") without an experimental or causal identification design.

---

## Failure Modes & Troubleshooting

| Symptom | Root Cause | Diagnostic / Fix |
|---|---|---|
| Random ID or high-cardinality continuous feature ranks #1 in `feature_importances_` | Tree MDI bias toward many split points + in-sample memorization | Recompute validation `permutation_importance`; noisy IDs drop to $\le 0$. |
| Known critical feature scores ~0 in permutation importance | Highly correlated twin ($|r| > 0.85$) compensates when one column is shuffled | Inspect Spearman correlation matrix; run **grouped** permutation across correlated clusters. |
| PDP shows bizarre non-monotonic jumps at extreme feature values | PDP marginalizes over impossible OOD combinations of correlated features | Inspect joint scatter/density; replace PDP with **ALE** and **ICE** curves. |
| `KernelExplainer` hangs or exhausts RAM | $O(N_{\text{explain}} \cdot N_{\text{bg}} \cdot 2^M)$ evaluation cost | Use `TreeExplainer`/`LinearExplainer`, or summarize background with `shap.kmeans(X_bg, 50)` and cap rows to $\le 200$. |
| Subgroup FPR gap looks huge (+18%) then flips sign on next fold | Small subgroup count ($n < 30$) + multiple-slice data dredging | Enforce minimum support, compute bootstrap CIs, and control FDR across slices. |
| 500-trial Optuna sweep gains $< 0.002$ AUC | Irreducible label noise or missing domain feature, not hyperparameter suboptimality | Inspect top-50 confident FP/FN rows; audit ground-truth labels and upstream features first. |

---

## Performance & Resource Optimization

- **Explainer selection:** Prefer `TreeExplainer` (fast C++ polynomial time $O(TLD^2)$ for path-dependent) or `LinearExplainer` ($O(NM)$) over `KernelExplainer`. For neural nets, use gradient-based explainers (`GradientExplainer` / Integrated Gradients) on small batches rather than `KernelExplainer`.
- **Background & sample sizing:** For interventional SHAP, cap background data at 100–500 representative training rows (`shap.sample` or `shap.kmeans`). For global summaries on datasets $> 50{,}000$ rows, stratify-subsample 2,000–5,000 validation rows (preserving error/rare-class strata) rather than explaining every row.
- **Permutation parallelism:** Set `max_samples=min(10_000, len(X_val))` and `n_jobs=-1` in `permutation_importance`; cache preprocessed validation matrices when testing multiple models on CPU-constrained machines.

---

## Security, Privacy & Responsible Engineering

- **PII redaction in error logs:** Strip names, emails, SSNs, raw text identifiers, and exact addresses before exporting top-K error tables or local SHAP waterfall artifacts to reports or tickets.
- **Proxy discrimination:** Dropping a protected attribute (`race`, `gender`, `age`) does **not** guarantee fairness when correlated proxies (`zip_code`, `device_type`, `tenure`) remain. Audit subgroup disparities using protected attributes strictly for governance/testing where legally permitted.
- **Fairness impossibility transparency:** Document which fairness criterion (calibration within groups vs. equalized odds vs. demographic parity) aligns with domain harms and explicitly state the mathematical tradeoffs when base rates differ.
- **Safe deserialization & explanation leakage:** Never `pickle.load` untrusted model artifacts during an audit; avoid exposing raw individual-level SHAP explanations publicly where they can leak training-set membership or sensitive inputs.

---

## Output Expectations

Every error-analysis and interpretability engagement must deliver:

1. **Bias-Variance Diagnosis:** Train vs. validation metrics, learning-curve verdict, and whether more data, more capacity, or cleaner labels are indicated.
2. **High-Confidence Error Taxonomy:** Quantified breakdown of top-K FP/FN (or extreme regression residuals) by root-cause category (label noise, missing signal, data bug, OOD).
3. **Subgroup Performance & Calibration Table:** Slice-level metrics (`n`, base rate, primary metric, TPR/FPR/PPV or MAE/Mean Bias, Brier/ECE) with 95% CIs and explicit low-support flags.
4. **Validated Attribution Report:** Validation permutation importance (individual + correlated clusters), SHAP global & local failure-case explanations with explicit perturbation mode, and ALE/ICE plots—accompanied by an explicit **non-causal disclaimer**.
5. **Prioritized Remediation Plan & Limitations:** Concrete next actions ordered by impact, plus explicit disclosure of sample-size limits, unmeasured confounders, and test-set lock status.

---

## References

- Open [references/interpretability-methods-and-pitfalls.md](references/interpretability-methods-and-pitfalls.md) when selecting attribution methods, resolving correlated-feature distortions (MDI, grouped permutation, interventional vs. path-dependent SHAP, PDP vs. ICE vs. ALE), or explaining why SHAP is non-causal.
- Open [references/error-slicing-and-fairness-audits.md](references/error-slicing-and-fairness-audits.md) when designing an FP/FN triage taxonomy, running regression residual diagnostics, building subgroup calibration tables, or navigating fairness impossibility tradeoffs.
- Open [examples/error-analysis-and-shap.md](examples/error-analysis-and-shap.md) when you need a complete, executable Python audit template covering high-confidence error extraction, subgroup slicing, grouped permutation importance, SHAP verification, and residual diagnostics.
- Official documentation:
  - scikit-learn Inspection (Permutation Importance & Partial Dependence): https://scikit-learn.org/stable/inspection.html
  - scikit-learn Learning Curves: https://scikit-learn.org/stable/modules/learning_curve.html
  - SHAP Official Documentation: https://shap.readthedocs.io/en/latest/
  - statsmodels Diagnostics: https://www.statsmodels.org/stable/
  - SciPy Statistical & Clustering Tools: https://docs.scipy.org/doc/scipy/
  - Causal Identification Reference (Hernán & Robins, *What If*): https://miguelhernan.org/whatifbook
