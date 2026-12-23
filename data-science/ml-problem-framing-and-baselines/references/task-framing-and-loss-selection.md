# Task Framing, Loss Selection, and Cost-Sensitive Decision Math

Use this reference during **Steps 3–4** of `ml-problem-framing-and-baselines` to map a business decision onto the right ML task family, surrogate loss, offline evaluation metric, and cost-sensitive decision policy.

---

## 1. End-to-End Alignment: Surrogate Loss $\to$ Offline Metric $\to$ Online KPI

Every ML problem fails when its training loss optimizes a different behavior than the business decision requires. Always write this four-link chain explicitly before coding:

1. **Online Business KPI:** The real-world quantity leadership cares about (e.g., net retained revenue after offer cost, fraud loss prevented minus customer friction cost, inventory holding + stockout cost).
2. **Decision Policy:** How model output $\hat{y}$ or $\hat{p}$ maps to an action $a \in \mathcal{A}$ (e.g., threshold $\hat{p} \ge p^*$, top-$K$ queue sorted by $\hat{p} \cdot \text{value}$, reorder quantity $q = \hat{F}^{-1}(\tau)$).
3. **Offline Evaluation Metric:** Computable on held-out validation data; must rank models in the same order as the online KPI under the actual decision policy.
4. **Training Surrogate Loss:** Differentiable (or sub-differentiable) objective minimized during training so the estimator recovers the exact distributional property the decision policy needs (mean, median, quantile, calibrated probability, or pairwise ordering).

### Comprehensive Task-to-Loss-to-Metric Alignment Matrix

| Task Family | Target Structure | What Decision Needs | Recommended Surrogate Loss | Primary Offline Metrics | Common Pitfalls & Better Alternatives |
|---|---|---|---|---|---|
| **Binary Classification (Symmetric Cost)** | $y \in \{0,1\}$, balanced | Class label | Binary cross-entropy (Log-loss) | Log-loss, Accuracy, F1 | Rarely truly symmetric in practice—always verify FP vs. FN cost |
| **Probability Estimation (Asymmetric Cost)** | $y \in \{0,1\}$ | Calibrated $\mathbb{P}(Y=1 \mid X)$ | Log-loss (strictly proper) | Log-loss, Brier score, ECE, Net Expected Value | Class-reweighting or SMOTE distorts probabilities; train unweighted or recalibrate post-hoc |
| **Multiclass Classification** | $y \in \{1,\dots,C\}$ | Calibrated simplex $\hat{p}_c$ | Categorical cross-entropy | Multi-class log-loss, Macro/Weighted F1, Cost-weighted confusion matrix | Micro-F1 hides minority class collapse; check per-class precision/recall |
| **Multilabel Classification** | $y \in \{0,1\}^C$ | Independent/correlated tag probabilities | Sum of binary cross-entropies | Macro/Micro PR-AUC, Subset 0-1, Hamming loss, Recall@K | Applying softmax forces mutual exclusivity—use independent sigmoids |
| **Continuous Regression (Light-Tailed)** | $y \in \mathbb{R}$ | Conditional mean $\mathbb{E}[Y \mid X]$ | Squared error (L2 / MSE) | RMSE, $R^2$ (with residual diagnostics) | Sensitive to extreme outliers; check skewness & heteroscedasticity |
| **Continuous Regression (Outliers / Heavy Tail)** | $y \in \mathbb{R}$ | Conditional median or robust location | L1 (MAE) or Huber ($\delta$) | MAE, Median AE, Huber loss | L2 chases rare outliers and degrades typical predictions |
| **Asymmetric Over/Under-Prediction** | $y \in \mathbb{R}$ | Conditional quantile $Q_\tau(Y \mid X)$ | Pinball / Quantile loss at $\tau$ | Pinball loss, Empirical coverage ($\hat{\tau}$ vs $\tau$), Asymmetric cost | Using point mean when stockout costs $4\times$ overstock ($\tau = 0.80$ is optimal) |
| **Count Regression** | $y \in \{0,1,2,\dots\}$ | Conditional rate $\lambda(X)$ | Poisson deviance (or Negative Binomial for overdispersion) | Mean Poisson Deviance, Calibration by decile | L2 can predict negative counts and misweights variance $\propto \mu$ |
| **Zero-Inflated Positive / Compound Risk** | $y \ge 0$, mass at 0 + right tail (e.g., claims, LTV) | $\mathbb{E}[Y \mid X]$ on non-negative scale | Tweedie deviance ($p \in (1, 2)$) or Two-stage Hurdle ($\hat{p}(Y>0) \times \hat{\mathbb{E}}[Y \mid Y>0]$) | Mean Tweedie Deviance, Gini / Lorenz curve, Decile calibration | Naive $\log(y+1)$ + $\exp(\hat{z})-1$ underestimates mean (Jensen's inequality / retransformation bias) |
| **Learning to Rank / Triage** | Relevance $r \in \{0,\dots,R\}$ or clicks per query/slate | Top-$K$ ordering within group | Pairwise (LambdaRank / RankNet) or Listwise (ListNet / LambdaMART) | NDCG@K, Precision@K, MRR, MAP@K | Pointwise MSE/Log-loss spends capacity separating rank 500 from rank 600 |
| **Forecasting (Regular & Intermittent)** | Time-indexed $y_t$ | Multi-horizon point + interval | MAE, Pinball ($\tau \in \{0.1,0.5,0.9\}$), Tweedie/Poisson for sparse demand | MASE (vs. seasonal naive), WAPE, Pinball / CRPS, Bias (%) | MAPE explodes/undefined at $y_t = 0$; always report signed bias alongside magnitude |
| **Anomaly Detection** | Rare $y=1$ (or unlabeled) | Top-$K$ alert queue | Supervised binary log-loss (if $\ge 30$–$50$ diverse labels); else Isolation Forest / density / autoencoder | Recall@Alert-Budget, Precision@K, PR-AUC on labeled audit set | Unsupervised scores are NOT probabilities; never ship without a labeled verification sample |
| **Clustering / Segmentation** | Unlabeled $X$ | Actionable discrete personas/tiers | $k$-means inertia, GMM log-likelihood, HDBSCAN stability | Downstream lift per cluster, bootstrap ARI stability, silhouette | High silhouette does not imply business usefulness; every cluster needs a distinct action |
| **Recommendation** | Implicit clicks/views or explicit ratings | Top-$K$ personalized items | BPR, WARP, sampled softmax, ALS (implicit) | Recall@K, NDCG@K, Catalog coverage, Popularity-bias audit | Always beat Global Popularity & Recency baselines; explicitly design cold-start fallback |

---

## 2. Deep Dive: Regression Loss Trade-Offs

Choosing the wrong regression loss is one of the highest-impact framing mistakes because the loss dictates *which functional of the conditional distribution* $P(Y \mid X)$ the model estimates:

| Loss Function | Formula $\ell(y, \hat{y})$ | Bayes-Optimal Prediction | Best Used For | Key Failure Mode |
|---|---|---|---|---|
| **L2 (MSE)** | $(y - \hat{y})^2$ | Conditional **Mean** $\mathbb{E}[Y \mid X]$ | Additive totals (revenue sum), Gaussian noise, symmetric quadratic cost | Single $100\times$ outlier pulls predictions globally; negative predictions on $y \ge 0$ |
| **L1 (MAE)** | $|y - \hat{y}|$ | Conditional **Median** $\text{Med}(Y \mid X)$ | Typical error minimization, outlier-heavy prices/ETAs | Under-predicts *total* aggregate sum on right-skewed targets (e.g., total claims or LTV) |
| **Huber** | $\frac{1}{2}e^2$ if $|e| \le \delta$, else $\delta(|e| - \frac{1}{2}\delta)$ | Compromise between mean and median | Mostly clean data contaminated by 1–5% extreme errors | $\delta$ must be scaled to target units; still can under-predict aggregate tail sums |
| **Pinball (Quantile $\tau$)** | $\max(\tau(y - \hat{y}), (\tau - 1)(y - \hat{y}))$ | Conditional **$\tau$-Quantile** $Q_\tau(Y \mid X)$ | Newsvendor inventory ($\tau = \frac{c_u}{c_u + c_o}$), SLA latency bounds, prediction intervals | Requires fitting separate models (or multi-quantile head) per $\tau$; check quantile crossing |
| **Poisson Deviance** | $2\left(y \ln\frac{y}{\hat{y}} - (y - \hat{y})\right)$ | Conditional **Mean** ($\hat{y} > 0$, $\text{Var} \propto \mu$) | Event counts, unit demand, click counts | Assumes variance equals mean; check overdispersion ($\text{Var} \gg \mu$) |
| **Tweedie Deviance ($1 < p < 2$)** | Compound Poisson–Gamma deviance | Conditional **Mean** ($\hat{y} > 0$, $\text{Var} \propto \mu^p$) | Insurance pure premium, customer spend, zero-inflated continuous amounts | Sensitive to power $p$ (typically grid-check $p \in \{1.1, 1.3, 1.5, 1.7, 1.9\}$); requires $y \ge 0$ |
| **Gamma Deviance ($p=2$)** | $2\left(\ln\frac{\hat{y}}{y} + \frac{y - \hat{y}}{\hat{y}}\right)$ | Conditional **Mean** (strictly positive $y > 0$, constant CV) | Claim severity given claim occurred, positive duration/spend | Fails if $y = 0$; use inside a Two-Stage Hurdle model with a binary classifier |

### Critical Warning: Log-Transform Retransformation Bias
If you fit L2 regression on $z = \log(y + c)$ and back-transform naively via $\hat{y} = \exp(\hat{z}) - c$:
- Because $\exp(\cdot)$ is strictly convex, Jensen's inequality gives $\mathbb{E}[\exp(Z) \mid X] \ge \exp(\mathbb{E}[Z \mid X])$.
- Naive exponentiation estimates the conditional **median** (for symmetric log-errors), systematically **under-predicting the mean** by roughly $\exp(\sigma^2 / 2)$ under log-normal noise (or use Duan's smearing estimator $\frac{1}{n}\sum_i \exp(\hat{e}_i)$).
- **Prefer** `TweedieRegressor` / `HistGradientBoostingRegressor(loss="poisson" | "gamma")` or a two-stage Hurdle model when the business KPI depends on unbiased **aggregate sums** (total cost, total revenue).

---

## 3. Specialized Task Framing Nuances

### Classification vs. Probability Estimation
- Almost every operational binary problem (fraud, churn, credit default, medical triage) is a **probability estimation** problem followed by a **separate decision layer**.
- Never bake arbitrary thresholds or heavy class resampling into the training data without auditing calibration: SMOTE or aggressive downsampling shifts predicted log-odds by $\ln\frac{\pi_{\text{train}}(1-\pi_{\text{true}})}{\pi_{\text{true}}(1-\pi_{\text{train}})}$, which breaks expected-value math unless recalibrated.

### Ranking (Pointwise vs. Pairwise vs. Listwise)
- **Pointwise** (predict click probability or relevance score independently): easiest baseline; works well when probabilities are calibrated and items do not compete within a tight query context.
- **Pairwise** (optimize relative order of item pairs within a group/query): better when labels are noisy or query-dependent scales vary.
- **Listwise** (directly approximate NDCG@K / MAP@K): best when top-of-slate positions carry exponentially higher value than lower positions.
- **Framing rule:** Always evaluate a pointwise logistic/ridge baseline sorted by score before building a pairwise/listwise ranker.

### Forecasting Formulation Decisions
Lock these four choices explicitly before handing off to `time-series-analysis-and-forecasting`:
1. **Horizon $H$ & Lead Time $L$:** Are you predicting $t+1$ or $t+1 \dots t+28$? What is the operational lead time before the decision takes effect?
2. **Granularity & Hierarchy:** SKU-store-day vs. category-region-week? Aggregating noisy intermittent SKUs often unlocks huge accuracy gains if the decision only needs regional totals.
3. **Intermittency:** If $>30\%$ of periods are zero, evaluate zero-inflated / Tweedie / Croston-family baselines and measure WAPE or pinball loss instead of MAPE.
4. **Multi-step Strategy:** **Direct** (one model per horizon $h$, avoids error compounding, higher compute) vs. **Recursive** (one 1-step model fed its own predictions, risks drift over long $H$) vs. **Direct-Recursive / Multi-output**.

### Clustering & Unsupervised Validation Limits
- Clustering has **no universal ground-truth loss**. Silhouette or Davies-Bouldin scores only measure geometric compactness under a chosen distance metric and feature scaling.
- Frame clustering as valid **only if** you can specify: (a) how cluster membership changes a downstream action, (b) how new records will be assigned out-of-sample, and (c) stability across bootstrap resamples (Adjusted Rand Index $\ge 0.80$).

### Anomaly Detection Regimes
1. **Supervised Rare-Class** ($\ge 30$–$50$ representative positive examples): Treat as imbalanced binary probability/ranking first—supervised models almost always outperform unsupervised detectors on known failure modes.
2. **Semi-Supervised** (abundant verified normal data, zero/few anomalies): Train density/reconstruction model on verified clean normal data only.
3. **Unsupervised** (no labels, mixed contamination): Use Isolation Forest / robust MAD/IQR z-scores strictly as a **triage queue** to collect human-reviewed labels, then transition to supervised evaluation.

### Recommendation Framing
- **Implicit vs. Explicit Feedback:** Implicit signals (clicks, plays, purchases) are abundant but lack true negatives (unobserved $\ne$ disliked) and suffer from position/exposure bias. Explicit ratings (1–5 stars) are sparse and selection-biased.
- **Cold-Start Contract:** Explicitly specify fallback policies for (a) new users (global/segment popularity + onboarding rules) and (b) new items (content metadata matching + controlled exploration).

---

## 4. Cost-Sensitive Decision Math & Capacity Constraints

### Expected Value Payoff Matrix
Define the monetary (or normalized utility) payoff of each outcome relative to a consistent baseline:

| | Actual Positive ($Y=1$) | Actual Negative ($Y=0$) |
|---|---|---|
| **Take Action ($a=1$)** | $V_{\text{TP}}$ | $V_{\text{FP}}$ |
| **Do Nothing ($a=0$)** | $V_{\text{FN}}$ | $V_{\text{TN}}$ |

For an instance with calibrated probability $p = \mathbb{P}(Y=1 \mid X)$:
- Expected value of acting: $E[V \mid a=1, X] = p \cdot V_{\text{TP}} + (1 - p) \cdot V_{\text{FP}}$
- Expected value of doing nothing: $E[V \mid a=0, X] = p \cdot V_{\text{FN}} + (1 - p) \cdot V_{\text{TN}}$

### Bayes-Optimal Probability Threshold ($p^*$)
Acting is profitable whenever $E[V \mid a=1, X] > E[V \mid a=0, X]$, which yields:
$$p^* = \frac{V_{\text{TN}} - V_{\text{FP}}}{(V_{\text{TP}} - V_{\text{FN}}) + (V_{\text{TN}} - V_{\text{FP}})} = \frac{C_{\text{FP}}}{B_{\text{TP}} + C_{\text{FP}}}$$
where $B_{\text{TP}} = V_{\text{TP}} - V_{\text{FN}}$ is the **incremental net benefit** of catching a true positive (assuming $B_{\text{TP}} > 0$) and $C_{\text{FP}} = V_{\text{TN}} - V_{\text{FP}}$ is the **incremental cost** of acting on a false positive (assuming $C_{\text{FP}} > 0$).

**Example:** Suppose a retention call costs \$15 ($C_{\text{FP}} = 15$), and catching a true churner yields an expected incremental retention gain of \$120 net of the \$15 call cost ($B_{\text{TP}} = 120$). Then:
$$p^* = \frac{15}{120 + 15} = 0.1111 \quad (11.1\%)$$
Using a default `0.50` threshold would leave massive profit on the table.

### Instance-Specific Value & Capacity-Constrained (Top-$K$) Policy
When instances have heterogeneous stakes $v_i$ (e.g., customer LTV or transaction amount $v_i$) and a fixed action capacity $K$ (e.g., max 500 agent calls/week):
1. Compute each instance's **incremental expected net value** of acting vs. not acting:
   $$\Delta EV_i = \hat{p}_i \cdot B_{\text{TP}}(v_i) - (1 - \hat{p}_i) \cdot C_{\text{FP}}(v_i)$$
2. **Filter out negative-EV candidates:** Keep only instances with $\Delta EV_i > 0$ (never waste capacity on unprofitable actions just to fill a quota).
3. **Rank by value per unit of constrained resource:** If every action uses 1 unit of capacity (e.g., 1 call), sort descending by $\Delta EV_i$ and select the top $\min(K, |\{i : \Delta EV_i > 0\}|)$. If actions consume different costs $c_i$ under total budget $B$, rank by the greedy knapsack ratio $\Delta EV_i / c_i$ (or solve a lightweight integer/linear program).

### Risk Prediction vs. Causal Uplift Warning
The formula above assumes $B_{\text{TP}}$ reflects the **incremental lift** of the intervention (e.g., $B_{\text{TP}} = \gamma \cdot \text{LTV} - c_{\text{offer}}$, where $\gamma$ is the save rate among treated churners). If treatment effectiveness $\gamma(X)$ varies strongly across customers—or if the intervention can trigger negative reactions ("sleeping dogs" who churn *because* you emailed them)—ranking purely by baseline churn risk $\hat{p}_i$ is suboptimal. In that case, flag uplift/CATE modeling and hand off to `experimental-design-and-causal-inference`.
