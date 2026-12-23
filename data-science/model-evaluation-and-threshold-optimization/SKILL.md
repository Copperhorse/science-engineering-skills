---
name: model-evaluation-and-threshold-optimization
description: Evaluates classification, regression, clustering, and ranking models rigorously, calibrates predicted probabilities, and optimizes operating thresholds under asymmetric costs or capacity constraints. Covers PR-AUC vs ROC-AUC under class imbalance, MCC, balanced accuracy, F-beta, confusion matrices, proper scoring rules (Log Loss, Brier decomposition), MAE/RMSE/R2/WAPE/pinball loss, Silhouette/ARI/NMI, NDCG@K, ECE, reliability diagrams, Platt vs isotonic calibration (CalibratedClassifierCV), and validation-scoped threshold optimization (Bayes cost-optimal, TunedThresholdClassifierCV, Top-K capacity). Activate when choosing metrics, auditing calibration, or tuning decision thresholds; hand off split/leakage audits to model-validation-and-data-leakage-audit and error/SHAP diagnostics to model-error-analysis-and-interpretability.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-science
---

# Model Evaluation & Threshold Optimization

## Purpose & Scope

Quantify out-of-sample model performance with domain-aligned metrics, verify and repair probability calibration, and select operational decision thresholds strictly on validation/calibration data—never on the held-out test set.

**Scope Boundaries & Handoffs:**
- **Upstream:** Ensure task framing, target definition, and naive baselines are fixed via `ml-problem-framing-and-baselines`; split strategy and leakage clearance are verified via `model-validation-and-data-leakage-audit`; estimators are trained via `scikit-learn-model-development` or `pytorch-model-development`.
- **Downstream / Adjacent:** Hand off residual/subgroup/SHAP root-cause analysis to `model-error-analysis-and-interpretability`; full IR/RAG retrieval benchmarking and reranking to `retrieval-evaluation-and-reranking`; generative LLM faithfulness/judge evaluation to `llm-evaluation-and-benchmarking`; formal inference/multiple-testing design to `statistical-analysis`; production drift monitoring to `model-serving-and-monitoring`; final audit of claims and baseline fairness to `scientific-methodology-reviewer`.

---

## When to Activate

- Selecting primary and diagnostic evaluation metrics for imbalanced classification, multiclass, regression, quantile, clustering, or ranking problems.
- Diagnosing why high ROC-AUC or high accuracy masks poor operational precision or high financial loss.
- Assessing probability calibration (reliability diagrams, ECE, Brier decomposition, Log Loss) and fitting Platt/sigmoid or isotonic calibrators without leakage.
- Converting continuous risk scores into binary or multi-tier actions using a cost matrix ($C_{FP}, C_{FN}$), $F_\beta$ / MCC sweep, or fixed review-capacity Top-$K$ budget.
- Computing bootstrap confidence intervals and running a single-shot locked test-set evaluation.

---

## Prerequisites & Initial Inspection

Inspect task metadata, split discipline, decision economics, and local packages before writing evaluation code:

1. **Split Inventory:** Confirm disjoint `train`, `val` (or CV folds), optional dedicated `cal`, and a strictly locked `test` split. Stop and hand off to `model-validation-and-data-leakage-audit` if entity/temporal leakage is suspected.
2. **Target & Prevalence:** Compute positive class prevalence $\pi = P(Y=1)$ (binary/multiclass) or target range, zero-mass, and tail skew (regression). Record whether `class_weight` or resampling altered the training prior.
3. **Decision Economics:** Obtain false-positive cost $C_{FP}$, false-negative cost $C_{FN}$ (or full utility matrix $C_{TP}, C_{TN}, C_{FP}, C_{FN}$), or operational capacity limit $K$ alerts per period.
4. **Score Semantics:** Verify whether model outputs are calibrated probabilities, raw logits/margins (`decision_function`), or uncalibrated tree/SVM scores.
5. **Runtime Versions:** Check installed library versions (`TunedThresholdClassifierCV` requires `scikit-learn >= 1.5`; `FrozenEstimator` requires `>= 1.6`; `root_mean_squared_error` requires `>= 1.4`):

```python
import numpy as np, scipy, sklearn
print(f"numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
```

---

## Decision-Making Framework

### 1. Metric Selection by Task & Data Regime

Open [references/metrics-formulas-and-pitfalls.md](references/metrics-formulas-and-pitfalls.md) when you need exact formulas, proper-scoring decompositions, multiclass averaging rules, or edge-case math.

| Task / Regime | Primary Metrics | Diagnostic Metrics | Avoid / Watch-Outs |
|---|---|---|---|
| **Imbalanced Binary** ($\pi < 0.15$) | PR-AUC (`average_precision_score`), Expected Cost, MCC | ROC-AUC, Brier Score, Log Loss, ECE, Confusion Matrix | Avoid Accuracy (majority dummy scores $1-\pi$); ROC-AUC looks inflated when $N \gg P$ |
| **Balanced Binary / Multiclass** | Log Loss, ROC-AUC (OvR), Macro/Weighted $F_1$, MCC | Balanced Accuracy, per-class Precision/Recall, Brier | Micro-$F_1$ equals Accuracy in single-label multiclass; verify macro vs weighted intent |
| **Probability / Risk Scoring** | Log Loss, Brier Score (strictly proper) | ECE, MCE, Reliability Diagram, Brier Skill Score | Never judge probability quality by ROC-AUC alone (AUC is rank-only, blind to miscalibration) |
| **Regression (Outliers / Heavy Tails)** | MAE (median-optimal), Huber, Pinball Loss (quantiles) | RMSE, OOS $R^2$, residual quantiles | RMSE/MSE can be dominated by 1% extreme points; OOS $R^2$ can be negative |
| **Regression (Scale-Relative / Demand)** | WAPE ($\sum\|y-\hat{y}\|/\sum\|y\|$), Pinball Loss | MAE, RMSE, Bias ($\text{mean}(\hat{y}-y)$) | Avoid MAPE when $y_i = 0$ or near zero; MAPE penalizes over-prediction more than under-prediction |
| **Clustering (Unsupervised)** | Internal: Silhouette, Davies-Bouldin, Calinski-Harabasz | External (if labels exist): ARI, NMI/AMI | Internal scores assume convex/isotropic clusters and fail on density/manifold clusters |
| **Ranking / Top-$K$** | NDCG@K, Precision@K, Recall@K, MRR | Calibration of top-$K$ scores, tie rate | Hand off full retrieval/reranking evaluation to `retrieval-evaluation-and-reranking` |

### 2. Calibration & Thresholding Strategy

Open [references/calibration-and-thresholding.md](references/calibration-and-thresholding.md) before selecting a calibrator, deriving prior-shift corrections, or configuring `TunedThresholdClassifierCV`.

| Decision | Option A | Option B | Option C | Selection Rule |
|---|---|---|---|---|
| **Calibration Method** | **Sigmoid / Platt** (`method="sigmoid"`) | **Isotonic** (`method="isotonic"`) | **Prior-Shift / Temperature** | Use Sigmoid for $n_{\text{cal}} < 1000$ or sigmoidal distortion; Isotonic only when $n_{\text{cal}} \ge 1000$ and $\ge 100$ positives; Temperature scaling for multiclass NNs; analytical Bayes prior shift first if resampling/`class_weight` was used. |
| **Threshold Policy** | **Bayes Cost-Optimal** $t^* = \frac{C_{FP}}{C_{FP}+C_{FN}}$ | **Empirical Val Sweep** (`TunedThresholdClassifierCV`) | **Capacity Top-$K$** (quantile $1 - K/N$) | Use Bayes $t^*$ only *after* verifying calibration (low ECE/Brier). Use Empirical Sweep for non-linear metrics ($F_\beta$, MCC, precision floor) or finite-sample cost verification. Use Top-$K$ under hard review staffing caps. |

---

## Step-by-Step Workflow

1. **Verify Split & Baseline Benchmarks:** Compute naive baselines on `val` (prevalence-rate dummy: PR-AUC $= \pi$, ROC-AUC $= 0.50$, Brier $= \pi(1-\pi)$; median/mean predictor for regression).
2. **Evaluate Uncalibrated Discrimination & Scoring on `val`:** Compute threshold-free ranking metrics (PR-AUC, ROC-AUC) and strictly proper scores (Log Loss, Brier). Confirm the model beats the naive baseline before calibrating.
3. **Audit Probability Calibration on `val`:** Compute ECE (uniform and quantile bins) and reliability curve. Check whether `class_weight`, oversampling, or tree/SVM margins distorted probabilities.
4. **Fit Calibrators Leak-Free:**
   - Preferred with modest data: wrap the unfitted estimator in `CalibratedClassifierCV(estimator, method="sigmoid"|"isotonic", cv=5)` fit strictly on `train`, then compare raw vs sigmoid vs isotonic on `val` using Brier Score, Log Loss, and ECE.
   - With abundant data: fit calibrator on a dedicated `cal` split (`FrozenEstimator(fitted_model)` in sklearn $\ge 1.6$) and verify on `val`. **Never** fit a calibrator on training-set predictions.
5. **Optimize Decision Threshold on `val` (or OOF via CV):**
   - Under known costs: verify calibrated Bayes threshold $t^* = C_{FP}/(C_{FP}+C_{FN})$ against an empirical cost sweep on `val`.
   - Under metric/constraint targets: run `TunedThresholdClassifierCV` (CV-scoped) or a `val` sweep maximizing $F_\beta$, MCC, or recall subject to a precision/FPR floor.
   - Under hard capacity $K$: set $t_K$ to the $(1 - K/N)$ score quantile on `val` and record expected alert volume variance.
6. **Freeze Pipeline & Run Single-Shot Test Evaluation:** Lock model, calibrator, and threshold $t^*$. Evaluate **once** on `test` with stratified bootstrap 95% confidence intervals (e.g., 1,000 resamples) and raw + row-normalized confusion matrices.
7. **Hand Off for Diagnostics & Review:** Pass error slices and subgroup calibration gaps to `model-error-analysis-and-interpretability`; pass final comparisons to `scientific-methodology-reviewer`.

---

## Technical Implementation

See [examples/imbalanced-eval-and-calibration.md](examples/imbalanced-eval-and-calibration.md) for a complete, executable end-to-end script on an imbalanced dataset with bootstrap CIs and locked test reporting.

### 1. ECE, Proper Scoring, and Imbalanced Classification Summary

```python
import numpy as np
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, log_loss, matthews_corrcoef, roc_auc_score,
)

def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10, strategy: str = "quantile"
) -> float:
    """Compute ECE with uniform or equal-mass (quantile) bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = (
        np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1)))
        if strategy == "quantile"
        else np.linspace(0.0, 1.0, n_bins + 1)
    )
    bin_ids = np.digitize(y_prob, edges[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if np.any(mask):
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)

def evaluate_binary_at_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float, c_fp: float, c_fn: float
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-15, 1 - 1e-15))),
        "ece_quantile": expected_calibration_error(y_true, y_prob, strategy="quantile"),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "cost_per_1k": float((fp * c_fp + fn * c_fn) / len(y_true) * 1000.0),
    }
```

### 2. Leak-Free Calibration & Cost-Optimal Threshold Tuning (`sklearn >= 1.5`)

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import make_scorer
from sklearn.model_selection import TunedThresholdClassifierCV

# 1) Leak-free CV calibration fit strictly on X_train, y_train
base = HistGradientBoostingClassifier(random_state=42)
cal_model = CalibratedClassifierCV(base, method="sigmoid", cv=5)
cal_model.fit(X_train, y_train)

# 2) Empirical cost-minimization scorer (greater_is_better=False or negated utility)
def neg_expected_cost(y_true, y_pred, c_fp: float = 10.0, c_fn: float = 200.0) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return -(fp * c_fp + fn * c_fn) / len(y_true)

cost_scorer = make_scorer(neg_expected_cost, greater_is_better=True)

# 3) CV-scoped threshold tuning strictly inside training/validation data
tuned = TunedThresholdClassifierCV(
    cal_model, scoring=cost_scorer, cv=5, thresholds=200, random_state=42
).fit(X_train, y_train)
best_threshold = float(tuned.best_threshold_)
# Compare tuned.best_threshold_ with Bayes t* = c_fp / (c_fp + c_fn) on X_val before touching X_test
```

### 3. Regression, Clustering & Ranking Metric Essentials

```python
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
    mean_absolute_error, mean_pinball_loss, ndcg_score,
    normalized_mutual_info_score, r2_score, root_mean_squared_error, silhouette_score,
)

# Regression (use root_mean_squared_error in sklearn >= 1.4, not deprecated squared=False)
wape = float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)))
reg_metrics = {
    "mae": float(mean_absolute_error(y_true, y_pred)),
    "rmse": float(root_mean_squared_error(y_true, y_pred)),
    "r2_oos": float(r2_score(y_true, y_pred)),
    "wape": wape,
    "pinball_p90": float(mean_pinball_loss(y_true, y_pred_p90, alpha=0.90)),
}
# Clustering (use sample_size on large n to avoid O(n^2) memory blowup in silhouette_score)
sil = float(silhouette_score(X_eval, labels, sample_size=min(10_000, len(X_eval)), random_state=42))
```

---

## Validation & Quality Assurance

Run these verification checks before claiming evaluation results are valid:

- **Zero Test-Set Peeking:** Confirm `X_test, y_test` never appear in `fit()`, calibrator fitting, hyperparameter search, or threshold selection.
- **Baseline Dominance:** Verify PR-AUC $> \pi$, ROC-AUC $> 0.50$, Brier $< \pi(1-\pi)$ (positive Brier Skill Score), and OOS $R^2 > 0$.
- **Calibration Improvement Gate:** Adopt a calibrator only if it reduces Brier Score, Log Loss, or ECE on `val` without degrading PR-AUC/ROC-AUC materially (ties from isotonic step-functions can slightly drop AUC).
- **Threshold Optimality Sanity:** Confirm the chosen $t^*$ achieves strictly lower validation cost (or higher target metric) than $t = 0.50$ and the all-negative/all-positive constant policies.
- **Degeneracy Checks:** Confirm confusion matrix has non-trivial predictions (unless Bayes cost genuinely dictates zero/all alerts, which must be reported explicitly) and check predicted probability min/max/quantiles for saturation at `0` or `1`.

---

## Failure Modes & Troubleshooting

| Symptom | Root Cause | Diagnostic & Remediation |
|---|---|---|
| ROC-AUC = 0.96, yet precision at operating point is 8% | Extreme imbalance ($\pi \approx 0.01$): small FPR still yields huge FP count | Switch primary metric to PR-AUC and cost/precision@recall; inspect raw confusion counts |
| Bayes threshold $t^* = C_{FP}/(C_{FP}+C_{FN})$ performs worse than empirical sweep | Probabilities are miscalibrated or shifted by `class_weight="balanced"` / SMOTE | Plot reliability diagram, compute ECE & mean predicted probability vs $\pi$; apply prior-shift correction or `CalibratedClassifierCV` |
| Isotonic calibration lowers `train`/`cal` Brier but worsens `val` Log Loss / PR-AUC | Step-function overfitting on small $n_{\text{cal}}$ or extreme probabilities clipped to 0/1 | Switch to `method="sigmoid"` when $n_{\text{cal}} < 1000$ or minority positives $< 100$; evaluate Log Loss on `val` |
| Test metrics collapse relative to validation threshold performance | Threshold was tuned on `test`, or `val` has too few positives (high threshold variance) | Lock `test`; tune via `TunedThresholdClassifierCV` (OOF CV) and report bootstrap CIs |
| OOS $R^2$ is negative | Model predictions have higher SSE than predicting $\bar{y}_{\text{test}}$ | Inspect scale shift, outlier errors (compare MAE vs RMSE), and target leakage/drift |
| MAPE explodes to `inf` or $10^4\%$ | Actual values contain zeros or near-zero denominators | Replace MAPE with WAPE, MAE, or pinball loss; never silently drop zeros without disclosure |
| `silhouette_score` looks poor for visually clean clusters | Clusters are non-convex (e.g., DBSCAN rings/moons) or features are unscaled | Scale features appropriately; use density-based validity (DBCV) or external ARI/NMI if ground truth exists |

---

## Performance & Resource Optimization

- **Exact Vectorized Threshold Sweeps:** Sort scores once in $O(n \log n)$ and use cumulative `tp`/`fp` sums from `precision_recall_curve` or `roc_curve` to evaluate all candidate thresholds in $O(n)$ instead of calling `confusion_matrix` inside a Python loop ($O(T \cdot n)$).
- **Large-$n$ Clustering Metrics:** `silhouette_score` allocates an $O(n^2)$ pairwise distance matrix (~800 MB at $n = 10{,}000$, ~80 GB at $n = 100{,}000$). Always pass `sample_size=5000..10000` with a fixed `random_state` when $n > 10{,}000$.
- **Bootstrap Cost Control:** Compute stratified bootstrap CIs on prediction vectors `(y_true, y_prob)`—never refit the model inside the test bootstrap unless explicitly measuring training variance. Vectorize fixed-threshold confusion-matrix bootstraps; use 500–2,000 resamples on CPU (typically $< 2$ seconds for $n = 10^5$).
- **Parallel CV Calibration/Thresholding:** Use `n_jobs=-1` in `CalibratedClassifierCV` and `TunedThresholdClassifierCV` only when base estimators do not already saturate all CPU threads (avoid nested oversubscription with OpenMP/LightGBM).

---

## Security, Privacy & Responsible Engineering

- **Subgroup Calibration & Fairness Impossibility:** Overall calibration does not guarantee subgroup calibration. Before deploying thresholds on people-affecting decisions (credit, healthcare, hiring, fraud), inspect per-group calibration curves, FPR, and FNR; note that when group base rates differ, equal calibration across groups and equalized odds (equal FPR & FNR) cannot hold simultaneously except for perfect predictors.
- **Anti-Cherry-Picking Governance:** Log every evaluated threshold, calibrator, and metric on `val`—never retroactively change the primary metric or cost matrix after observing `test`.
- **PII & Artifact Hygiene:** Never emit raw user IDs, names, or sensitive attributes into confusion-matrix or calibration diagnostic artifacts. When loading serialized models for evaluation, avoid untrusted `pickle`/`joblib` artifacts from external sources; verify checksums and provenance.

---

## Output Expectations

Every evaluation deliverable must include:
1. **Evaluation Scorecard:** Primary and diagnostic metrics on `val` and single-shot locked `test` alongside the naive baseline and 95% bootstrap confidence intervals.
2. **Calibration Report:** Pre- vs post-calibration Brier Score, Log Loss, ECE (quantile + uniform), mean predicted probability vs true prevalence $\pi$, and binned reliability table.
3. **Operating-Point Specification:** Selected threshold $t^*$, selection method (Bayes cost / empirical sweep / Top-$K$), raw and row-normalized confusion matrices, expected cost per 1,000 cases (or alert volume), and comparison vs $t = 0.50$.
4. **Limitations & Uncertainty Statement:** Sample size of minority positives in `val`/`test`, sensitivity to cost-ratio assumptions ($C_{FN}/C_{FP}$), calibration drift caveats under future prior shift, and any unverified subgroup disparities.

---

## References

- **Local Deep Dives:**
  - [references/metrics-formulas-and-pitfalls.md](references/metrics-formulas-and-pitfalls.md) — Open for exact mathematical formulas, ROC-AUC vs PR-AUC proofs, Brier decomposition, regression/clustering/ranking edge cases.
  - [references/calibration-and-thresholding.md](references/calibration-and-thresholding.md) — Open for Platt vs isotonic sample-size rules, ECE computation, prior-shift recalibration, Bayes threshold derivation, and `TunedThresholdClassifierCV`.
  - [examples/imbalanced-eval-and-calibration.md](examples/imbalanced-eval-and-calibration.md) — Open for a complete executable imbalanced evaluation, calibration, cost-thresholding, and bootstrap CI script.
- **Official Documentation & Literature:**
  - scikit-learn Metrics & Scoring: https://scikit-learn.org/stable/modules/model_evaluation.html
  - scikit-learn Probability Calibration: https://scikit-learn.org/stable/modules/calibration.html
  - scikit-learn Threshold Tuning (`TunedThresholdClassifierCV`): https://scikit-learn.org/stable/modules/classification_threshold.html
  - Saito, T. & Rehmsmeier, M. (2015), *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*, PLOS ONE.
  - Hastie, T., Tibshirani, R., & Friedman, J., *The Elements of Statistical Learning*: https://hastie.su.domains/ElemStatLearn/
