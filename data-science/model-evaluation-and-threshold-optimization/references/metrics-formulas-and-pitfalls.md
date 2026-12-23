# Metrics Formulas, Assumptions & Pitfalls

This reference provides exact mathematical definitions, random-baseline values, optimization targets, and failure modes across classification, probability scoring, regression, clustering, and ranking.

---

## 1. Classification Metrics (Threshold-Dependent)

Let $TP, FP, FN, TN$ denote the four cells of a binary confusion matrix with total $N = TP + FP + FN + TN$, positives $P = TP + FN$, negatives $N_- = TN + FP$, and prevalence $\pi = P / N$.

| Metric | Exact Formula | Range & Random Baseline | When to Use | When to Avoid / Failure Mode |
|---|---|---|---|---|
| **Accuracy** | $\frac{TP + TN}{N}$ | $[0, 1]$; majority dummy $= \max(\pi, 1-\pi)$ | Balanced classes with symmetric error costs | Fails under imbalance: at $\pi = 0.01$, predicting all 0s achieves $99\%$ accuracy |
| **Balanced Accuracy** | $\frac{1}{2}\left(\frac{TP}{P} + \frac{TN}{N_-}\right) = \frac{\text{TPR} + \text{TNR}}{2}$ | $[0, 1]$; random/constant $= 0.50$ | Imbalanced binary/multiclass when per-class recall matters equally | Ignores precision (FP volume); two models with identical recall can have wildly different alert loads |
| **Precision (PPV)** | $\frac{TP}{TP + FP}$ | $[0, 1]$; random $= \pi$ | High FP cost or strict alert-quality SLA (spam, manual fraud review) | Trivially gamed to $1.0$ by predicting only 1 ultra-confident positive (recall $\approx 0$) |
| **Recall (TPR / Sensitivity)** | $\frac{TP}{TP + FN}$ | $[0, 1]$; all-positive $= 1.0$ | High FN cost (disease screening, safety defects) | Trivially gamed to $1.0$ by flagging everything |
| **Specificity (TNR)** | $\frac{TN}{TN + FP} = 1 - \text{FPR}$ | $[0, 1]$ | Diagnostic testing paired with sensitivity (Youden's $J = \text{TPR} + \text{TNR} - 1$) | Looks deceptively high ($\ge 0.99$) under extreme imbalance even when $FP \gg TP$ |
| **$F_1$ Score** | $\frac{2 \cdot \text{Prec} \cdot \text{Rec}}{\text{Prec} + \text{Rec}} = \frac{2TP}{2TP + FP + FN}$ | $[0, 1]$; all-positive $= \frac{2\pi}{1+\pi}$ | Imbalanced positive-class balance when $TN$ is uninformative | Completely ignores $TN$; treats precision and recall equally regardless of real cost ratio |
| **$F_\beta$ Score** | $(1 + \beta^2)\frac{\text{Prec} \cdot \text{Rec}}{\beta^2 \cdot \text{Prec} + \text{Rec}}$ | $[0, 1]$ | Expressing relative preference for recall ($\beta > 1$) vs precision ($\beta < 1$) | Still ignores $TN$ and exact monetary cost; prefer expected cost when $C_{FP}, C_{FN}$ are known |
| **MCC** | $\frac{TP\cdot TN - FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$ | $[-1, +1]$; random/constant $= 0$ | Single balanced scalar summary sensitive to all 4 confusion cells | Undefined if any denominator factor is 0 (sklearn returns `0.0`); less directly interpretable in dollars than cost |

### Confusion Matrix Reporting Convention
Always report **both**:
1. **Raw counts** (`confusion_matrix(y_true, y_pred, labels=[0, 1])`) so operational volume (alerts per day, missed cases) is immediately visible.
2. **Row-normalized rates** (`normalize="true"` gives TNR, FPR, FNR, TPR) and optionally **column-normalized rates** (`normalize="pred"` gives NPV and Precision).

### Multiclass Averaging Rules (`macro` vs `micro` vs `weighted`)
- **`macro`**: Unweighted arithmetic mean across classes $\frac{1}{K}\sum_{k=1}^K M_k$. Sensitive to rare classes; use when every class matters equally.
- **`weighted`**: Support-weighted mean $\sum_{k=1}^K \frac{n_k}{N} M_k$. Dominated by frequent classes; hides rare-class collapse.
- **`micro`**: Pools all $TP_k, FP_k, FN_k$ globally before computing the ratio. In single-label multiclass classification, $\text{Micro-Precision} = \text{Micro-Recall} = \text{Micro-}F_1 = \text{Accuracy}$.

---

## 2. Threshold-Independent Ranking Metrics: ROC-AUC vs PR-AUC

### ROC-AUC
- **Axes:** $\text{TPR} = \frac{TP}{P}$ vs $\text{FPR} = \frac{FP}{N_-}$.
- **Probabilistic interpretation (Mann-Whitney $U$):**
  $$\text{ROC-AUC} = P\!\left(\hat{s}(X^+) > \hat{s}(X^-)\right) + \frac{1}{2} P\!\left(\hat{s}(X^+) = \hat{s}(X^-)\right)$$
- **Random baseline:** $0.50$, independent of class prevalence $\pi$.
- **Why ROC-AUC misleads under extreme imbalance (Saito & Rehmsmeier, 2015):**
  Suppose $N = 100{,}000$, $\pi = 0.005$ ($P = 500$, $N_- = 99{,}500$). Flagging $FP = 2{,}000$ negatives yields $\text{FPR} = 2{,}000 / 99{,}500 = 0.020$ (tiny move on the ROC x-axis), yet if $TP = 400$ ($\text{TPR} = 0.80$), precision is only $400 / 2{,}400 = 16.7\%$. ROC-AUC rewards rank separation across the vast negative bulk even when the top-ranked tail is flooded with false positives.
- **Calibration blindness:** Any strictly increasing monotonic transformation $g(\hat{p})$ (e.g., $\hat{p}^{10}$ or $0.001 \cdot \hat{p}$) leaves ROC-AUC completely unchanged.

### PR-AUC / Average Precision (AP)
- **Axes:** $\text{Precision} = \frac{TP}{TP + FP}$ vs $\text{Recall} = \frac{TP}{P}$.
- **Exact scikit-learn Average Precision (`average_precision_score`):**
  $$\text{AP} = \sum_{n} (R_n - R_{n-1}) P_n$$
  where $P_n$ and $R_n$ are precision and recall at the $n$-th unique threshold.
- **Random baseline:** $\pi$ (class prevalence). Therefore, **PR-AUC values cannot be compared directly across datasets with different prevalences** unless normalized against $\pi$ (or expressed as lift $\text{AP} / \pi$).
- **Avoid trapezoidal `auc(recall, precision)`:** Linear interpolation in Precision-Recall space is mathematically optimistic because precision does not vary linearly with recall between operating points (Davis & Goadrich, 2006). Always use `average_precision_score` (step-function integration).

---

## 3. Strictly Proper Scoring Rules (Probability Quality)

A scoring rule $S(p, y)$ is **strictly proper** if expected score $\mathbb{E}_{Y \sim q}[S(p, Y)]$ is uniquely optimized when the predicted probability equals the true conditional probability $p = q$.

### Log Loss (Binary / Multiclass Cross-Entropy)
$$\text{LogLoss} = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \ln \hat{p}_i + (1 - y_i) \ln(1 - \hat{p}_i) \right]$$
- **Naive baseline (constant $\hat{p}_i = \pi$):** $H(\pi) = -[\pi \ln \pi + (1-\pi)\ln(1-\pi)]$.
- **Properties:** Strongly penalizes confident wrong predictions ($\to \infty$ as $\hat{p}_i \to 0$ when $y_i = 1$). Clip predictions (e.g., `[1e-15, 1 - 1e-15]`) to prevent `inf`, and investigate *why* a model outputs exact `0.0` or `1.0` (often isotonic step-function overfitting or unregularized logistic separation).

### Brier Score & Murphy Decomposition
$$\text{BS} = \frac{1}{N} \sum_{i=1}^N (\hat{p}_i - y_i)^2$$
- **Naive baseline (constant $\hat{p}_i = \pi$):** $\text{BS}_{\text{ref}} = \pi(1 - \pi)$.
- **Brier Skill Score:** $\text{BSS} = 1 - \frac{\text{BS}}{\pi(1-\pi)}$ ($> 0$ beats constant prior; $= 1$ is perfect).
- **Murphy (1973) Decomposition** (over $K$ probability bins with count $n_k$, predicted level $f_k$, empirical positive rate $\bar{o}_k$, and global rate $\bar{o} = \pi$):
  $$\text{BS} = \underbrace{\frac{1}{N}\sum_{k=1}^K n_k (f_k - \bar{o}_k)^2}_{\text{Reliability (Calibration error, } \downarrow\text{)}} - \underbrace{\frac{1}{N}\sum_{k=1}^K n_k (\bar{o}_k - \bar{o})^2}_{\text{Resolution (Sharpness/discrimination, } \uparrow\text{)}} + \underbrace{\bar{o}(1 - \bar{o})}_{\text{Uncertainty (irreducible)}}$$
- **Insight:** A model with $\text{BS} = 0.019$ on $\pi = 0.02$ looks "small" in absolute terms, yet $\pi(1-\pi) = 0.0196$, meaning $\text{BSS} \approx 0.03$—barely above predicting a constant! Always report BSS or compare BS against $\pi(1-\pi)$.

---

## 4. Regression Metrics

Let $e_i = y_i - \hat{y}_i$ and $\bar{y}_{\text{eval}} = \frac{1}{N}\sum_{i=1}^N y_i$.

| Metric | Formula | Bayes-Optimal Point Prediction | Strengths & Pitfalls |
|---|---|---|---|
| **MAE** | $\frac{1}{N}\sum \|e_i\|$ | Conditional **median** | Robust to outliers; interpretable in target units; gradient is discontinuous at 0 |
| **MSE / RMSE** | $\text{MSE} = \frac{1}{N}\sum e_i^2$, $\text{RMSE} = \sqrt{\text{MSE}}$ | Conditional **mean** | Penalizes large errors quadratically; RMSE $\ge$ MAE (large RMSE/MAE ratio diagnoses heavy-tailed errors) |
| **OOS $R^2$** | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y}_{\text{eval}})^2}$ | Conditional **mean** | **Can be negative on validation/test!** Negative $R^2$ means the model is worse than predicting the constant evaluation mean. Note: when evaluating temporal shift, also check $R^2$ relative to $\bar{y}_{\text{train}}$ |
| **Adjusted $R^2$** | $1 - (1 - R^2)\frac{N-1}{N-p-1}$ | In-sample OLS degrees-of-freedom penalty | Useful only for in-sample linear regression diagnostics—**not** a substitute for CV/OOS $R^2$ or nonlinear models where effective $p$ is ill-defined |
| **MAPE** | $\frac{100\%}{N}\sum \left\|\frac{y_i - \hat{y}_i}{y_i}\right\|$ | Conditional **$-1$-median** (biased low) | **Explodes when $y_i = 0$**; asymmetric (under-prediction error bounded by $100\%$, over-prediction unbounded) |
| **sMAPE** | $\frac{100\%}{N}\sum \frac{2\|y_i - \hat{y}_i\|}{\|y_i\| + \|\hat{y}_i\|}$ | Bounded in $[0\%, 200\%]$ | Still undefined at $y_i = \hat{y}_i = 0$ and remains asymmetric (under-forecasting penalized more than over-forecasting) |
| **WAPE** | $\frac{\sum \|y_i - \hat{y}_i\|}{\sum \|y_i\|}$ | Volume-weighted MAE | Safe when individual $y_i = 0$ (e.g., intermittent SKU demand) as long as $\sum \|y_i\| > 0$ |
| **Pinball (Quantile) Loss** | $\frac{1}{N}\sum \max\!\big(\tau(y_i - \hat{q}_i),\, (\tau-1)(y_i - \hat{q}_i)\big)$ | Conditional **$\tau$-quantile** | Strictly consistent for quantile forecasts ($\tau = 0.5$ yields $0.5 \times \text{MAE}$); evaluate calibration via empirical coverage $P(Y \le \hat{q}_\tau) \approx \tau$ |

---

## 5. Clustering Metrics

### Internal Geometry Metrics (No Ground Truth)
- **Silhouette Coefficient:** For sample $i$, $s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, +1]$, where $a(i)$ is mean intra-cluster distance and $b(i)$ is mean distance to the nearest other cluster.
  - *Pitfalls:* $O(n^2)$ memory/time without subsampling (`sample_size`); strongly favors spherical/convex clusters (k-means) and penalizes elongated or density-based clusters (DBSCAN/HDBSCAN); meaningless if feature scales are unnormalized.
- **Davies-Bouldin Index (DBI):** Average ratio of within-cluster scatter to between-cluster centroid separation ($\downarrow$ lower is better, min $0$). Sensitive to outliers and assumes convex centroid structure.
- **Calinski-Harabasz Index (Variance Ratio):** Ratio of between-cluster dispersion to within-cluster dispersion ($\uparrow$ higher is better). Scales with $N$ and favors compact spherical clusters of similar size.

### External Metrics (Ground-Truth Labels Available)
- **Adjusted Rand Index (ARI):** Pairwise cluster agreement corrected for chance; range $[-0.5, 1.0]$, random labeling $\approx 0.0$, permutation-invariant. Preferred over raw Rand Index (which inflates with increasing $K$).
- **Normalized Mutual Information (NMI) & Adjusted Mutual Information (AMI):** Information-theoretic overlap $\in [0, 1]$. NMI increases artificially as the number of clusters $K$ grows relative to $N$; prefer **AMI** (`adjusted_mutual_info_score`) when comparing clusterings with different $K$ or small sample sizes.

---

## 6. Ranking & Top-$K$ Metrics

For a ranked list of items $1, \dots, K$ with binary or graded relevance $r_i \ge 0$:
- **Precision@K:** $\frac{1}{K}\sum_{i=1}^K \mathbb{I}[r_i > 0]$. Ignores rank order within the top $K$.
- **Recall@K:** $\frac{\sum_{i=1}^K \mathbb{I}[r_i > 0]}{\text{Total Relevant}}$. Upper-bounded by $\min(1, K / \text{Total Relevant})$.
- **MRR (Mean Reciprocal Rank):** $\frac{1}{|Q|}\sum_{q \in Q} \frac{1}{\text{rank}_q}$ where $\text{rank}_q$ is the position of the *first* relevant item. Best for navigational / single-answer search; ignores all relevant items after the first.
- **NDCG@K:**
  $$\text{DCG@K} = \sum_{i=1}^K \frac{2^{r_i} - 1}{\log_2(i + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}} \in [0, 1]$$
  Handles graded relevance and logarithmic rank discounting. Watch `ignore_ties=False` (default in `sklearn.metrics.ndcg_score`, which averages over tied scores to prevent artificial inflation from constant scores).

> For full information retrieval pipelines (golden query sets, hybrid sparse/dense fusion, RRF, cross-encoder reranking), activate `retrieval-evaluation-and-reranking`.
