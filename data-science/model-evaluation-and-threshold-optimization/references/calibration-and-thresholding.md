# Probability Calibration & Decision Threshold Optimization

This reference details why ML models become miscalibrated, how to quantify calibration error, how to choose and fit calibrators without data leakage, and how to derive or tune decision thresholds under cost matrices or capacity caps.

---

## 1. Why Models Are Miscalibrated

Even high-AUC classifiers routinely output distorted probabilities:

| Model Family / Setup | Typical Calibration Failure | Reliability Diagram Signature |
|---|---|---|
| **Random Forests / Bagged Trees** | Leaf averaging + variance pushes scores away from `0` and `1` | S-shaped curve: under-confident (too high near 0, too low near 1) |
| **SVMs / AdaBoost / Unregularized GBDTs** | Margin-based or boosting pushes scores toward extremes | Inverted-S curve: over-confident (predicted 0.95 actually 0.75) |
| **Naive Bayes** | Correlated features double-count log-likelihood ratios | Extreme inverted-S: scores piled near `0` and `1` |
| **Deep Neural Networks** | Over-parameterization + cross-entropy overfitting | Over-confident (especially on OOD or rare classes) |
| **Resampling (SMOTE / Undersampling) or `class_weight="balanced"`** | Alters effective training prior $\pi_{\text{train}} \ne \pi_{\text{true}}$ | Uniform upward shift across all bins (mean $\hat{p} \gg \pi_{\text{true}}$) |

### Analytical Prior-Shift Recalibration Formula
When a calibrated classifier was trained under altered prior $\pi_{\text{train}}$ (e.g., 1:1 downsampling or `class_weight="balanced"`) but deployed under true prior $\pi_{\text{true}}$, Bayes' rule gives the exact odds correction:
$$\text{odds}_{\text{true}} = \frac{\hat{p}_{\text{train}}}{1 - \hat{p}_{\text{train}}} \cdot \frac{\pi_{\text{true}} / (1 - \pi_{\text{true}})}{\pi_{\text{train}} / (1 - \pi_{\text{train}})}, \qquad \hat{p}_{\text{adj}} = \frac{\text{odds}_{\text{true}}}{1 + \text{odds}_{\text{true}}}$$
Apply this adjustment (or avoid resampling in favor of threshold tuning!) whenever probabilities must reflect true population risk.

---

## 2. Calibration Diagnostics: Reliability Diagrams & ECE

### Reliability Diagrams (`calibration_curve`)
Partition predicted probabilities into $B$ bins (typically $B = 10$ or $15$) and plot mean predicted probability $\text{conf}(B_m)$ on the x-axis against empirical positive fraction $\text{acc}(B_m)$ on the y-axis. Perfect calibration lies on the diagonal $y = x$.
- **`strategy="uniform"`:** Fixed width $[0, 0.1), [0.1, 0.2), \dots$ — intuitive, but under 1% prevalence 95% of samples collapse into bin 0 while bins $[0.5, 1.0]$ hold only a handful of noisy points.
- **`strategy="quantile"` (equal-mass / adaptive):** Each bin holds $\approx N/B$ samples. **Essential for imbalanced datasets** because it resolves calibration inside the densely populated low-probability region $[0, 0.10]$ where cost-optimal thresholds usually live.

### Expected Calibration Error (ECE) & Maximum Calibration Error (MCE)
$$\text{ECE} = \sum_{m=1}^B \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|, \qquad \text{MCE} = \max_{m \in \{1,\dots,B\}} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
- **Caveats:** ECE depends on bin count $B$ and binning strategy; a model that predicts constant $\hat{p}_i = \pi$ achieves $\text{ECE} = 0$ with zero predictive skill! Always report ECE **together** with Brier Score, Log Loss, and PR-AUC.
- **Imbalanced check:** Also report the global calibration ratio $\text{mean}(\hat{p}) / \pi$ (calibration-in-the-large; ideal $= 1.0$) and calibration slope (logistic regression of $y$ on $\text{logit}(\hat{p})$; ideal slope $= 1.0$, intercept $= 0.0$).

---

## 3. Calibrator Selection & Leak-Free Fitting

### Method Comparison & Sample-Size Rules

| Method | Functional Form | Parameters | Min Calibration Data Rule of Thumb | Strengths & Risks |
|---|---|---|---|---|
| **Platt / Sigmoid Scaling** (`method="sigmoid"`) | $\hat{p}_{\text{cal}} = \frac{1}{1 + \exp(a f(x) + b)}$ | 2 ($a, b$) | $n_{\text{cal}} \ge 100$ (with $\ge 20$ positives) | Low variance; preserves strict rank ordering when $a < 0$; fails if distortion is strongly non-sigmoidal |
| **Isotonic Regression** (`method="isotonic"`) | Non-parametric monotonic step function (PAVA) | $O(\text{steps})$ | $n_{\text{cal}} \ge 1{,}000$–$2{,}000$ **and** $\ge 100$–$200$ positives | Fixes arbitrary monotonic distortion; **overfits on small sets**, creates score ties (slightly lowering ROC/PR-AUC), and can output exact `0.0`/`1.0` |
| **Temperature Scaling** (multiclass NNs) | $\text{softmax}(\mathbf{z} / T),\; T > 0$ | 1 ($T$) | $n_{\text{cal}} \ge 200$ | Preserves argmax predictions exactly; simple L-BFGS optimization minimizing NLL on validation logits |

### Leak-Free Fitting Patterns in `scikit-learn`

**Rule:** Never fit a calibrator on the same rows used to fit the base model—training predictions are over-optimistic (especially for trees/GBDTs), causing the calibrator to learn the wrong mapping and degrade out-of-sample probabilities.

1. **Cross-Validated Calibration (Recommended default — no extra data loss):**
   ```python
   from sklearn.calibration import CalibratedClassifierCV
   cal = CalibratedClassifierCV(estimator=base_estimator, method="sigmoid", cv=5, ensemble=True)
   cal.fit(X_train, y_train)
   ```
   Fits $K$ (base model + calibrator) pairs on internal CV folds of `X_train` and averages their calibrated predictions at inference time. Leaves `X_val` completely untouched for comparing calibrators and tuning thresholds.

2. **Dedicated Calibration Split (Abundant data or pre-trained external model):**
   - `scikit-learn >= 1.6`: Wrap the already-fitted estimator with `FrozenEstimator`:
     ```python
     from sklearn.frozen import FrozenEstimator
     from sklearn.calibration import CalibratedClassifierCV
     cal = CalibratedClassifierCV(FrozenEstimator(fitted_base), method="isotonic")
     cal.fit(X_cal, y_cal)
     ```
   - `scikit-learn <= 1.5`: Use `CalibratedClassifierCV(fitted_base, method="isotonic", cv="prefit").fit(X_cal, y_cal)` (deprecated in 1.6).

---

## 4. Decision Threshold Optimization

### 4.1 Bayes-Optimal Cost-Matrix Derivation
Let the cost of predicting $\hat{y} \in \{0, 1\}$ when true label is $y \in \{0, 1\}$ be $C(\hat{y}, y)$:
- $C_{TP} = C(1, 1)$, $C_{FP} = C(1, 0)$, $C_{FN} = C(0, 1)$, $C_{TN} = C(0, 0)$.

Given true posterior probability $p = P(Y=1 \mid x)$:
- Expected cost of predicting $1$: $E[\text{Cost} \mid \hat{y}=1, x] = p \cdot C_{TP} + (1 - p) \cdot C_{FP}$
- Expected cost of predicting $0$: $E[\text{Cost} \mid \hat{y}=0, x] = p \cdot C_{FN} + (1 - p) \cdot C_{TN}$

Predict $\hat{y} = 1$ if and only if $E[\text{Cost} \mid \hat{y}=1, x] \le E[\text{Cost} \mid \hat{y}=0, x]$:
$$p(C_{FN} - C_{TP}) \ge (1 - p)(C_{FP} - C_{TN}) \iff p \ge t^* = \frac{C_{FP} - C_{TN}}{(C_{FP} - C_{TN}) + (C_{FN} - C_{TP})}$$
When correct decisions incur zero cost ($C_{TP} = C_{TN} = 0$):
$$t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$$

**Why Calibration Is Mandatory for Bayes Thresholding:**
The inequality above assumes $\hat{p}(x) = P(Y=1 \mid x)$. Suppose $C_{FP} = \$10$ and $C_{FN} = \$200$, giving $t^* = 10 / 210 \approx 0.0476$. If a model trained with `class_weight="balanced"` outputs $\hat{p} = 0.40$ when true risk is $0.02$, applying $t^* = 0.0476$ to raw scores triggers massive false-positive costs. Either **calibrate first** so $\hat{p} \approx P(Y=1 \mid x)$ or tune the threshold empirically on the uncalibrated score scale (never mix an uncalibrated score with the theoretical Bayes threshold).

### 4.2 Empirical Validation Sweep & `TunedThresholdClassifierCV` (`sklearn >= 1.5`)
Use empirical threshold tuning when:
- Optimizing non-linear metrics ($F_\beta$, MCC, Balanced Accuracy, Youden's $J$, or max Recall subject to Precision $\ge P_{\min}$).
- Verifying whether finite-sample empirical cost minimization aligns with Bayes $t^*$.

```python
from sklearn.metrics import make_scorer, fbeta_score
from sklearn.model_selection import TunedThresholdClassifierCV

# Example A: Optimize F2 (recall weighted 2x over precision) via CV inside train
f2_scorer = make_scorer(fbeta_score, beta=2.0, zero_division=0)
tuned = TunedThresholdClassifierCV(
    estimator=cal_model,
    scoring=f2_scorer,
    cv=5,
    thresholds=200,
    store_cv_results=True,
    random_state=42,
).fit(X_train, y_train)
print("OOF optimal threshold:", tuned.best_threshold_, "OOF F2:", tuned.best_score_)
```

**Fast Vectorized Validation Sweep ($O(n \log n)$):**
For large validation sets ($n > 10^5$), compute cumulative confusion counts directly from sorted scores instead of looping over thresholds:
```python
import numpy as np

def sweep_cost_thresholds(y_true: np.ndarray, y_prob: np.ndarray, c_fp: float, c_fn: float):
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    s_sorted = y_prob[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    total_pos = y_sorted.sum()
    fn = total_pos - tp
    # Keep only indices where score changes (valid unique cutoffs)
    distinct = np.r_[np.where(np.diff(s_sorted) != 0)[0], len(s_sorted) - 1]
    costs = (fp[distinct] * c_fp + fn[distinct] * c_fn) / len(y_true)
    # Also evaluate predicting all-negative (tp=0, fp=0, fn=total_pos)
    all_neg_cost = (total_pos * c_fn) / len(y_true)
    best_idx = int(np.argmin(costs))
    if all_neg_cost < costs[best_idx]:
        return 1.0, float(all_neg_cost)
    return float(s_sorted[distinct[best_idx]]), float(costs[best_idx])
```

### 4.3 Capacity-Constrained (Top-$K$) & Reject-Option Thresholds
- **Hard Operational Capacity ($K$ alerts per batch of size $N$, rate $q = K / N$):**
  - *Batch ranking mode:* Sort each live batch by score and act on the top $K$ items directly (guarantees exact capacity $K$).
  - *Streaming / real-time mode:* Set threshold $t_K = \text{quantile}(\hat{p}_{\text{val}}, 1 - q)$. Monitor live alert rate closely—score drift can cause daily volume to exceed staffing limits even if ranking stays good.
- **Two-Threshold Abstention / Triage Band ($[t_{\text{low}}, t_{\text{high}}]$):**
  - $\hat{p} \ge t_{\text{high}}$: auto-block / auto-approve positive action.
  - $t_{\text{low}} \le \hat{p} < t_{\text{high}}$: route to human review (sized to review budget).
  - $\hat{p} < t_{\text{low}}$: auto-clear.
  Optimize $(t_{\text{low}}, t_{\text{high}})$ on `val` incorporating manual review cost $C_{\text{review}}$ alongside $C_{FP}$ and $C_{FN}$.

### 4.4 The Golden Anti-Leakage Rule for Thresholds
Threshold selection is a fitted model parameter. Tuning $t$ on `X_test, y_test` produces optimistically biased test metrics—especially when minority positives are scarce ($P_{\text{test}} < 200$). Always:
1. Tune $t^*$ on `val` or via OOF CV (`TunedThresholdClassifierCV`) on `train`.
2. Freeze `(model, calibrator, t*)`.
3. Evaluate **once** on `test` and report bootstrap 95% confidence intervals.
