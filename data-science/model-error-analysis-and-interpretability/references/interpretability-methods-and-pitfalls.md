# Interpretability Methods, Correlated-Feature Pitfalls & Bias-Variance Diagnostics

This reference provides rigorous method comparisons, mathematical definitions, failure modes under feature collinearity, and causal boundaries for model interpretability and bias-variance analysis.

---

## 1. Attribution & Effect-Visualization Comparison Matrix

| Method | Scope | Data Partition | Runtime Complexity (approx.) | Handles Correlated Features? | Core Assumptions & Pitfalls |
|---|---|---|---|---|---|
| **Tree MDI (`feature_importances_`)** | Global (tree-only) | Training set (built-in) | $O(1)$ post-fit | Poor (splits impurity arbitrarily; biased toward continuous/high-cardinality) | Measures *in-sample* split reduction, not generalization. Random IDs and continuous columns inflate artificially. |
| **Permutation Importance** | Global (model-agnostic) | Validation / OOF | $O(R \cdot M \cdot C_{\text{pred}})$ | **Poor on individual cols** (drops toward 0 for collinear twins); **Good when grouped** | Shuffling one feature creates OOD combinations when correlated; always report `mean ± std` over $R \ge 10$ repeats. |
| **Drop-Column Importance** | Global (model-agnostic) | Train + Val refit | $O(M \cdot C_{\text{fit}})$ | Poor for collinear pairs (model re-routes through twin); good for feature groups | Expensive; measures *unique* marginal information not recoverable from remaining features. |
| **SHAP `TreeExplainer` (path-dependent)** | Local + Global (trees) | Validation / OOF | $O(T L D^2)$ per row | Approximates conditional distribution along tree paths; only credits features present in splits | Fast, no background matrix needed, exact Shapley values under tree-path conditional expectation; sensitive to correlated splits. |
| **SHAP `TreeExplainer` (interventional)** | Local + Global (trees) | Val + Train background $B$ | $O(T L |B|)$ per row | True to the **model** $f(x)$, but evaluates $f$ on independent/OOD marginals | Unused features strictly get 0; can credit whichever correlated twin the tree picked; requires background subset ($|B| \approx 100\text{--}500$). |
| **SHAP `LinearExplainer`** | Local + Global (linear) | Val + Train background | $O(N M)$ (`interventional`) or covariance sampling (`correlation_dependent`) | Interventional ignores covariance; `correlation_dependent` models feature correlation | Fast and exact for GLMs/linear models; verify link/log-odds space. |
| **SHAP `KernelExplainer`** | Local + Global (agnostic) | Val + summarized background | Very slow ($O(N \cdot |B| \cdot K_{\text{samples}})$) | Marginalizes independently unless custom masker used | Last resort; summarize background via `shap.kmeans(X_bg, 50)` and limit explained rows to $\le 200$. |
| **PDP (Partial Dependence Plot)** | Global marginal shape | Validation | $O(G \cdot N \cdot C_{\text{pred}})$ | **Fails badly** — extrapolates into impossible joint regions | Averages out opposing heterogeneous effects across subgroups. |
| **ICE (Individual Conditional Expectation)** | Local curves + Global | Validation | $O(G \cdot N \cdot C_{\text{pred}})$ | Same OOD extrapolation caveat as PDP | Exposes heterogeneous interactions hidden by flat PDPs; use centered ICE (c-ICE) to compare slopes. |
| **ALE (Accumulated Local Effects)** | Global marginal shape | Validation | $O(N \cdot C_{\text{pred}})$ | **Yes** — integrates local differences strictly within conditional bins | Unbiased under correlation, fast; choice of quantile bin count $K$ trades smoothness vs. local resolution; centered to mean zero. |

---

## 2. Deep Dive: Classic Pitfalls & Mathematical Mechanics

### 2.1 Why Tree MDI Fails (and Why Validation Permutation Alone Is Not Enough)

1. **MDI High-Cardinality Bias:** At each split, a tree evaluates all candidate split thresholds. A continuous noise feature or high-cardinality categorical column offers orders of magnitude more split points than a binary feature, increasing the probability of a spurious in-sample impurity drop purely by chance. Because MDI sums training impurity reductions across all nodes, noisy high-cardinality columns routinely outrank true binary predictors.
2. **Permutation Importance Dilution Under Correlation:** Suppose $X_1$ and $X_2$ are true predictors with correlation $r = 0.95$. A regularized model or random forest shares weight across both. Permuting $X_1$ alone leaves $X_2$ intact, so validation loss degrades far less than the pair's true contribution—sometimes making *both* features look unimportant.
3. **Remedy — Correlation-Clustered Grouped Permutation Importance:**
   - Compute pairwise Spearman rank correlations $|r_{ij}|$ (or mutual information / Cramér's V for mixed types).
   - Form hierarchical clusters using distance $d_{ij} = 1 - |r_{ij}|$ with Ward or average linkage and cut at threshold $t = 0.2\text{--}0.3$ ($|r| \ge 0.7\text{--}0.8$).
   - Permute all columns in a cluster *jointly* (using the exact same row permutation vector so intra-cluster structure is broken against $Y$ while remaining realistic relative to the rest of $X$), then measure validation metric drop.
   - Report both individual and cluster-level permutation importance.

### 2.2 SHAP Semantics: Interventional vs. Tree-Path-Dependent ("True to the Model" vs. "True to the Data")

Shapley values satisfy four axioms—**Efficiency** ($\phi_0 + \sum_{j=1}^M \phi_j(x) = f(x)$), **Symmetry**, **Dummy**, and **Additivity**—for a specific value function $v(S)$ defining what it means for features $\bar{S}$ to be "missing":

- **Interventional Value Function (`feature_perturbation="interventional"`):**
  $$v_{\text{int}}(S) = \mathbb{E}_{X_{\bar{S}} \sim P(X_{\bar{S}})}\!\left[f(x_S, X_{\bar{S}})\right]$$
  - **Property:** Strictly **true to the model**. If feature $j$ never enters $f$, then $\phi_j(x) \equiv 0$.
  - **Caveat:** Breaks correlations between $S$ and $\bar{S}$, querying the model on synthetic combinations that may lie off the data manifold (where tree leaves or neural nets can behave erratically).
  - **Output space:** Supports `model_output="raw"` (log-odds/margins) and `model_output="probability"` (directly additive in probability space when background `data` is supplied).

- **Tree-Path-Dependent Approximation (`feature_perturbation="tree_path_dependent"`):**
  - Uses node sample coverage counts recorded inside the fitted trees to weight subtrees when a split feature is "missing," approximating conditional expectations without requiring an external background matrix.
  - **Property:** Fast ($O(TLD^2)$) and avoids evaluating completely unsupported off-manifold combinations far outside tree paths, though it only assigns credit to features that appear in tree splits and can differ noticeably from interventional SHAP under strong correlation.
  - **Output space:** Always explains the tree's raw additive output (log-odds for binary GBDTs, probabilities for `RandomForestClassifier` average leaf votes).

**Practical Rule:** Always state which perturbation mode, background sample size, and output space (log-odds vs. probability) were used, and assert the Efficiency/Additivity equation programmatically before interpreting plots.

### 2.3 PDP vs. ICE vs. ALE Under Correlated Features

- **Partial Dependence Plot (PDP)** for feature subset $S$ with complement $C$:
  $$\hat{f}_{S}^{\text{PDP}}(x_S) = \frac{1}{n} \sum_{i=1}^{n} \hat{f}\!\left(x_S, x_C^{(i)}\right)$$
  - *Failure mode:* If `living_area_sqft` and `num_bedrooms` are strongly correlated ($r = 0.85$), evaluating PDP at `living_area_sqft = 400` substitutes `400` into every row—including 6-bedroom mansions—averaging predictions on impossible homes.
  - *Hidden heterogeneity:* If feature $X_j$ has a $+2$ effect for Subgroup A and a $-2$ effect for Subgroup B, the PDP averages to a flat horizontal line $0$. Plotting **ICE curves** (the individual $\hat{f}(x_S, x_C^{(i)})$ lines, optionally centered at a reference point $x^*$) immediately reveals crossing/diverging slopes.

- **Accumulated Local Effects (ALE)** for 1D numeric feature $X_j$ partitioned into $K$ quantile intervals $N_j(k) = (z_{k-1,j}, z_{k,j}]$:
  $$\tilde{f}_{j}^{\text{ALE}}(x) = \sum_{k=1}^{k_j(x)} \frac{1}{n_j(k)} \sum_{i : x_j^{(i)} \in N_j(k)} \left[\hat{f}\!\left(z_{k,j}, x_{\setminus j}^{(i)}\right) - \hat{f}\!\left(z_{k-1,j}, x_{\setminus j}^{(i)}\right)\right]$$
  followed by centering $\hat{f}_{j}^{\text{ALE}}(x) = \tilde{f}_{j}^{\text{ALE}}(x) - \mathbb{E}[\tilde{f}_{j}^{\text{ALE}}(X_j)]$.
  - *Why ALE works:* Differences are computed only across each narrow quantile bin using observations whose other features $x_{\setminus j}^{(i)}$ actually occur near that value of $x_j$, eliminating OOD extrapolation.
  - *Caveat:* ALE estimates local main effects (centered at zero) and requires enough observations per bin ($n_j(k) \ge 20$); it is not directly additive across features the way Shapley values are.

---

## 3. Why SHAP $\neq$ Causal Effect

Predictive attribution explains **how the model's prediction changes given observed features**, NOT **how the real-world outcome $Y$ changes if you intervene on $X_j$** ($\mathbb{E}[Y \mid do(X_j = x)]$).

### Concrete Failure Scenarios

1. **Confounded Predictive Signal:** In customer churn, `support_tickets_30d` has a large positive SHAP value for churn probability. Telling operations to "block customers from opening support tickets to reduce churn" is absurd—underlying product frustration ($U$) causes both tickets and churn. Intervening on tickets may *increase* churn.
2. **Proxy & Correlated Features:** In credit risk, `credit_utilization` and `revolving_balance` move together. A GBDT may assign 80% of SHAP credit to `utilization` and 20% to `balance` purely due to random subsampling in tree splits. Treating SHAP magnitudes as causal policy weights produces fragile, arbitrary recommendations.
3. **Post-Treatment / Leakage Proxies:** If `discount_offered` was historically given by reps *after* a customer signaled intent to cancel, SHAP shows high `discount_offered` $\rightarrow$ higher churn risk, reversing the true causal sign of retention discounts.

**Mandatory Handoff:** Whenever a stakeholder asks *"If we change feature $X$ by $\Delta$, how much will outcome $Y$ improve?"*, stop attribution-based recommendations and hand off to `experimental-design-and-causal-inference` (randomized A/B test, DAG identification, double ML / instrumental variables, sensitivity analysis).

---

## 4. Bias-Variance Diagnosis & Learning Curve Playbook

Run learning curves using the **same leakage-free CV splitter** (stratified, group, or expanding temporal) used during validation before changing model architecture or launching hyperparameter tuning.

| Train Score | Validation Score | Train–Val Gap | Primary Diagnosis | Highest-ROI Actions |
|---|---|---|---|---|
| Poor (far from domain ceiling) | Poor (close to train) | Small | **High Bias (Underfitting)** or **High Irreducible/Label Noise** | First inspect top-K confident errors for label noise. If labels are clean: engineer domain interactions (`feature-engineering`), reduce regularization, increase model capacity. Adding more rows of identical features rarely helps. |
| Strong (near ceiling) | Substantially worse | Large | **High Variance (Overfitting)** | Add training data, increase regularization (`min_samples_leaf`, `l2_regularization`, dropout, shallower trees), prune noisy/high-cardinality features, check for duplicate/entity leakage across folds. |
| Suspiciously perfect (e.g., AUC 0.999) | Very high, then collapses in prod | Small in CV, huge in prod | **Data / Target Leakage** | Halt error analysis and trigger `model-validation-and-data-leakage-audit` immediately. Check top SHAP features for post-outcome proxies or ID memorization. |
| Improving steeply at max $N$ | Improving steeply at max $N$ | Narrowing | **Data-Limited Regime** | Acquiring more labeled examples (especially in underperforming slices) will outperform hyperparameter sweeps. |
