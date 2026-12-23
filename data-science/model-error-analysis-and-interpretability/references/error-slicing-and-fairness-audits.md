# Error Slicing, Regression Residual Diagnostics & Fairness Audits

This reference provides repeatable playbooks for classification error triage, automated failure-mode discovery, regression residual diagnostics, and subgroup calibration & fairness auditing.

---

## 1. Classification Error Triage Playbook (Do This Before Tuning)

Blind hyperparameter tuning optimizes average loss across all rows, including mislabeled examples and broken upstream pipelines. Inspecting the **worst mistakes first** consistently yields larger gains than 500 search trials.

### 1.1 Prioritizing Rows to Inspect

Rank validation errors by **confidence / log-loss contribution** (or business cost-weighted loss):
1. **Top-K Highest-Confidence False Positives:** $y_i = 0$ with highest $\hat{p}_i$ (e.g., $\hat{p}_i > 0.90$).
2. **Top-K Highest-Confidence False Negatives:** $y_i = 1$ with lowest $\hat{p}_i$ (e.g., $\hat{p}_i < 0.10$).
3. **Near-Threshold Boundary Cases:** $|\hat{p}_i - \tau| < 0.05$ (determines whether threshold calibration vs. new signal matters).

### 1.2 Standard Error Taxonomy

Inspect 50–100 prioritized errors (or stratified samples across error clusters) and assign each row a mutually exclusive root-cause tag:

| Error Category | Typical Signature in High-Confidence Errors | Recommended Action |
|---|---|---|
| **Ground-Truth Label Noise** | Feature profile strongly matches the predicted class; manual/domain check confirms label is wrong or delayed (e.g., chargeback arrived after label cutoff). | Audit labeling pipeline, relabel validation set cleanly, consider confident-learning / robust loss; do **not** overfit capacity to chase noisy labels. |
| **Data / ETL Parsing Bug** | Sentinel values (`-999`, `1970-01-01`), unit mismatches, shifted timezone, truncated strings, or silent imputation masking real missingness. | Fix upstream ETL and lock contracts via `data-quality-and-validation`. |
| **Missing Discriminative Feature** | Human/domain expert immediately spots context absent from `X` (e.g., recent policy change, external event, velocity ratio, cross-table join). | Hand off targeted feature hypotheses to `feature-engineering`. |
| **Out-of-Distribution / Rare Regime** | Unseen category, extreme numeric value, new product tier, or post-shift time window underrepresented in training data. | Targeted data collection, domain-specific fallback rules, OOD monitoring (`model-serving-and-monitoring`). |
| **Irreducible Overlap (Bayes Error)** | Identical or near-identical feature vectors appear with both $y=0$ and $y=1$ legitimately. | Accept error floor; focus on **well-calibrated probabilities** and cost-optimal thresholds (`model-evaluation-and-threshold-optimization`). |

Quantify the share of total errors attributable to each category (e.g., *"34% of high-confidence FNs come from new accounts with missing 90-day velocity features"*). That share estimates the realistic ceiling gain of fixing each cause.

---

## 2. Systematic Error Slicing & Failure-Mode Clustering

### 2.1 Mandatory Slicing Dimensions

Never stop at aggregate AUC, F1, or RMSE. Evaluate validation metrics across:
- **Business-critical segments:** Customer tier, region, product line, channel, device class.
- **Numeric feature quantiles:** Quartiles/deciles of key continuous features (e.g., transaction size, account tenure, order value) to detect range-specific collapse.
- **Temporal cohorts:** Week/month/quarter buckets to reveal concept drift, seasonality errors, or regime shifts.
- **Missingness & input complexity:** Number of missing fields per row, text/sequence length buckets, categorical frequency buckets (head vs. long-tail vs. unseen-at-train).
- **Protected & proxy attributes:** Demographic/sensitive subgroups (where legally and ethically authorized for bias auditing) and intersectional pairs when sample sizes permit.

### 2.2 Automated Multivariate Error Discovery

Single-column slicing misses interaction failures (e.g., *"mobile users in Region B with short tenure"*). Use two lightweight, interpretable discovery techniques on validation data:

1. **Error-Indicator Surrogate Tree:**
   - Target: $e_i = \mathbb{I}(y_i \neq \hat{y}_i)$ for classification (or cost-weighted loss / squared residual $r_i^2$ for regression).
   - Model: `DecisionTreeClassifier` or `DecisionTreeRegressor` with `max_depth=3` (or `4`) and `min_samples_leaf=max(30, int(0.02 * n_val))`.
   - Extract leaf rules whose error rate exceeds the global error rate by a statistically meaningful margin (check Wilson 95% CI or two-proportion test with Benjamini-Hochberg FDR correction across leaves).
2. **SHAP-Space Error Clustering:**
   - Restrict to error rows (separately for FPs and FNs).
   - Cluster their standardized SHAP attribution vectors (rather than raw features) with K-Means ($k = 3\text{--}6$) or HDBSCAN.
   - *Why SHAP space beats raw feature space:* Raw features weigh irrelevant columns equally; SHAP vectors group errors that failed **for the same model-internal reason** (e.g., Cluster 1: high FP due to seasonal spike; Cluster 2: high FP due to missing credit history).

---

## 3. Regression Residual Diagnostics

For continuous targets $y_i$ with predictions $\hat{y}_i$ and residuals $r_i = y_i - \hat{y}_i$:

| Diagnostic Check | How to Compute | Pathology Signature | Remediation |
|---|---|---|---|
| **Residuals vs. Fitted** | Scatter / binned mean of $r_i$ against $\hat{y}_i$ | Curved trend (U-shape or S-shape) | Missing non-linearity or interaction; add splines/trees/transformations. |
| **Heteroscedasticity** | Scale-location plot ($\sqrt{|r_i|}$ vs. $\hat{y}_i$) + Breusch-Pagan (`statsmodels.stats.diagnostic.het_breuschpagan`) | Funnel shape (variance grows with $\hat{y}_i$) | Log/Box-Cox target transform, weighted least squares, quantile regression, or heteroscedastic intervals. |
| **Tail Heaviness / Normality** | Q-Q plot of standardized residuals (`scipy.stats.probplot`), skewness & excess kurtosis | Heavy S-shaped tails / extreme outliers | Switch from MSE (`squared_error`) to Huber, `absolute_error` (MAE), or Tweedie/Poisson loss if counts/skewed positive values. |
| **Subgroup & Range Bias** | Mean Error $\frac{1}{n_g}\sum_{i\in g}(\hat{y}_i - y_i)$, MAE, RMSE, and quantile errors per slice/decile | Systematic over- or under-prediction in specific slices or extreme deciles | Add missing slice-level features, recalibrate bias term, inspect censoring/truncation at boundaries. |
| **Leverage & Influential Points** | Hat diagonal $h_{ii}$ & Cook's distance $D_i$ (OLS/GLM via `statsmodels` `OLSResults.get_influence()`); top-$|r_i|$ refit sensitivity for trees | Few points with $D_i > 4/n$ dominate slope or RMSE | Inspect for corrupted records vs. true rare extremes; never silently drop valid outliers without business justification. |
| **Residual Autocorrelation** | Lag-1..Lag-K ACF & Ljung-Box test (`acorr_ljungbox`) for time-ordered data | Significant autocorrelation ($p < 0.05$ with non-trivial $|\rho_k|$) | Model missed temporal dynamics; hand off to `time-series-analysis-and-forecasting`. |

*Note on MAPE:* Avoid MAPE when $y_i$ can be zero or near zero (division blow-up and asymmetric penalty favoring under-prediction); prefer MAE, RMSE, WAPE ($\sum |y_i - \hat{y}_i| / \sum |y_i|$), or Pinball/Quantile loss.

---

## 4. Subgroup Calibration & Fairness Auditing

### 4.1 Core Subgroup Metrics

Let $A \in \{a, b, \dots\}$ denote subgroup membership, $Y \in \{0, 1\}$ true outcome, $\hat{p} \in [0, 1]$ predicted probability, and $\hat{Y} = \mathbb{I}(\hat{p} \ge \tau)$ binary decision.

| Criterion | Mathematical Definition | What It Protects Against |
|---|---|---|
| **Demographic Parity (DP)** | $P(\hat{Y}=1 \mid A=a) = P(\hat{Y}=1 \mid A=b)$ (also track Disparate Impact Ratio $\frac{P(\hat{Y}=1 \mid A=a)}{P(\hat{Y}=1 \mid A=b)}$) | Unequal selection/exposure rates across groups regardless of observed base rate. |
| **Equal Opportunity (TPR Parity)** | $P(\hat{Y}=1 \mid Y=1, A=a) = P(\hat{Y}=1 \mid Y=1, A=b)$ | Denying qualified positives (FN harm) disproportionately in one group (e.g., loans, hiring, medical screening). |
| **Equalized Odds (TPR & FPR Parity)** | Equal TPR **and** equal FPR ($P(\hat{Y}=1 \mid Y=0, A=a)$) across groups | Both false-negative denial harm AND false-positive burden/punitive harm (e.g., fraud holds, criminal risk). |
| **Predictive Parity (PPV Parity)** | $P(Y=1 \mid \hat{Y}=1, A=a) = P(Y=1 \mid \hat{Y}=1, A=b)$ | A positive flag meaning different actual risk levels across groups. |
| **Calibration Within Groups** | $P(Y=1 \mid \hat{p}=p, A=a) = p\;\forall p, a$ (audit via subgroup ECE, Brier score, and `mean(y_prob) - mean(y_true)`) | Systematic probability over-/under-confidence for specific subgroups when scores feed downstream humans or expected-value decisions. |

### 4.2 The Fairness Impossibility Tradeoffs

By the Chouldechova (2017) and Kleinberg, Mullainathan & Raghavan (2017) impossibility theorems, whenever **base rates differ across groups** ($P(Y=1 \mid A=a) \neq P(Y=1 \mid A=b)$) and predictions are imperfect:

1. **Calibration Within Groups $\perp$ Equalized Odds:** A score calibrated identically across both groups *cannot* simultaneously achieve equal FPR and equal FNR across groups. For example, if Group A has a higher base rate than Group B, a calibrated score necessarily yields a higher FPR and lower FNR in Group A than in Group B.
2. **Demographic Parity $\perp$ Calibration & Equalized Odds:** Enforcing equal positive selection rates across groups with different base rates forces either group-specific thresholds (breaking single-threshold calibration) or error-rate disparities.

**Engineering Discipline:**
- Never claim a model is "fair" based on a single metric or by dropping protected columns ("fairness through unawareness" fails via correlated proxies).
- Select the primary fairness criterion **explicitly with domain/legal stakeholders** based on whether errors are assistive (favoring TPR / Equal Opportunity) or punitive (favoring FPR / Equalized Odds) or score-driven (favoring Calibration Within Groups).
- Quantify uncertainty on every disparity (e.g., 95% bootstrap CI on $\text{TPR}_a - \text{TPR}_b$ and Wilson CIs on individual slice rates) and flag slices with $n_g < 30$ or $< 10$ positive/negative cases as statistically underpowered.
- First check whether a disparity comes from **fixable data/feature gaps** (missing features or under-representation in training data for Group B) before resorting to group-specific post-processing thresholds (which may face legal constraints in regulated domains).
