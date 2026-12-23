# Causal Identification & Observational Methods Reference

Formal identification assumptions, DAG rules, bias traps, quasi-experimental estimators, diagnostic tests, and sensitivity bounds for causal inference.

---

## 1. Potential Outcomes Framework (Rubin Causal Model)

For unit $i$, let $T_i \in \{0, 1\}$ denote binary treatment and $Y_i(1), Y_i(0)$ denote potential outcomes under treatment and control. Only one potential outcome is observed: $Y_i = T_i Y_i(1) + (1 - T_i) Y_i(0)$ (**Fundamental Problem of Causal Inference**).

### 1.1 Target Estimands
- **ATE (Average Treatment Effect):** $\tau_{\text{ATE}} = \mathbb{E}[Y(1) - Y(0)]$ — population-wide impact of treating everyone vs. no one.
- **ATT (Average Treatment Effect on the Treated):** $\tau_{\text{ATT}} = \mathbb{E}[Y(1) - Y(0) \mid T = 1]$ — impact among units that actually received treatment (natural estimand of DiD and treated-matched studies).
- **CATE (Conditional ATE):** $\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$ — heterogeneous treatment effect for subgroup/covariate profile $x$.
- **LATE (Local ATE / Complier Average Causal Effect):** $\mathbb{E}[Y(1) - Y(0) \mid T(1) > T(0)]$ — effect specifically among compliers shifted by an instrument $Z$ (IV / fuzzy RDD).
- **ATO (Average Treatment Effect for the Overlap Population):** Overlap-weighted estimand $\frac{\mathbb{E}[e(X)(1-e(X))\tau(X)]}{\mathbb{E}[e(X)(1-e(X))]}$ when positivity fails in the tails.

### 1.2 Core Identification Assumptions
1. **SUTVA (Stable Unit Treatment Value Assumption):**
   - *No interference:* $Y_i(t_1, \dots, t_N) = Y_i(t_i)$.
   - *Consistency / no hidden variations of treatment:* $T_i = t \implies Y_i = Y_i(t)$.
2. **Conditional Ignorability / Unconfoundedness:** $\{Y(0), Y(1)\} \perp T \mid X$. No unmeasured confounders remain after conditioning on $X$. **Untestable directly from data**—must be justified by domain knowledge, DAGs, and sensitivity analysis.
3. **Positivity / Overlap:** $0 < P(T = 1 \mid X = x) < 1$ for all $x$ in the target support. If some covariate strata have deterministic treatment ($e(x) \in \{0, 1\}$), causal effects there rely purely on model extrapolation.

---

## 2. Causal Graphs (DAGs), d-Separation & Bias Traps

### 2.1 Three Canonical Junctions & d-Separation
In a Directed Acyclic Graph (DAG), a path between $T$ and $Y$ is **blocked** by conditioning set $Z$ if and only if:
1. **Chain ($T \to M \to Y$):** Open unconditioned; **blocked** if $M \in Z$.
2. **Fork / Confounder ($T \leftarrow C \to Y$):** Open unconditioned; **blocked** if $C \in Z$.
3. **Collider ($T \to S \leftarrow Y$):** **Blocked** unconditioned; **OPENED** if $S \in Z$ or any descendant of $S$ is in $Z$.

Two nodes are **d-separated** given $Z$ if *every* undirected path between them is blocked by $Z$.

### 2.2 Backdoor & Front-Door Criteria
- **Backdoor Criterion:** Set $Z$ identifies $P(Y \mid do(T=t))$ if:
  1. No node in $Z$ is a descendant of $T$, AND
  2. $Z$ blocks every path between $T$ and $Y$ that contains an arrow *into* $T$ (backdoor paths).
  Choose a **minimal sufficient adjustment set** to maximize precision and avoid accidentally conditioning on colliders or instruments (conditioning on an instrument $Z \to T$ when unmeasured confounding exists *amplifies* bias—**Z-bias / bias amplification**).
- **Front-Door Criterion:** Even if an unmeasured confounder $U$ causes both $T$ and $Y$ ($T \leftarrow U \to Y$), the causal effect is identified if an observed mediator $M$ satisfies:
  1. $T$ affects $Y$ *only* through $M$ ($T \to M \to Y$, no direct $T \to Y$),
  2. There is no unblocked backdoor path from $T$ to $M$, and
  3. All backdoor paths from $M$ to $Y$ are blocked by $T$.
  Then $P(Y \mid do(T=t)) = \sum_m P(M=m \mid T=t) \sum_{t'} P(Y \mid M=m, T=t') P(T=t')$.

### 2.3 Classic Structural Bias Traps
- **Confounding bias:** Omitting a common cause $C$ ($T \leftarrow C \to Y$).
- **Collider bias (Berkson's paradox / Selection bias):** Conditioning on or filtering to a common effect $S$ of treatment and outcome (or their causes). Example: restricting an ad-campaign analysis to users who opened the app post-launch, or studying risk factors solely among hospitalized patients.
- **M-Bias:** Pre-treatment node $M$ sits on a collider path $T \leftarrow U_1 \to M \leftarrow U_2 \to Y$. Even though $M$ occurs *before* treatment, adjusting for $M$ opens the previously blocked backdoor path through $U_1$ and $U_2$, introducing bias where none existed.
- **Post-treatment variable adjustment bias:** Controlling for a downstream variable $M$ ($T \to M \to Y$) removes the indirect causal effect (if estimating total effect) and—worse—if an unmeasured variable $U$ affects both $M$ and $Y$ ($T \to M \leftarrow U \to Y$), conditioning on $M$ opens a collider path and biases even the direct effect!
- **Immortal time bias:** In longitudinal/observational cohort studies, defining "treated" as units who initiate treatment *at some future time $t_1 > t_0$* means they had to survive (not churn/die) during $[t_0, t_1]$ to be classified as treated. Fix: **Target Trial Emulation** (align eligibility, treatment assignment, and follow-up start $t_0$ identically across arms, or use time-varying exposure/clone-censor-weight methods).
- **Survivorship bias:** Analyzing only retained customers, active firms, or non-attrited subjects when attrition itself depends on treatment or outcome.

---

## 3. Propensity Scores, IPW, Matching & Doubly Robust AIPW

Let propensity score $e(X) = P(T=1 \mid X)$. Under conditional ignorability and positivity, $\{Y(0), Y(1)\} \perp T \mid e(X)$.

### 3.1 Estimators
- **Stabilized IPW (Hajek estimator for ATE):**
  $$w_i = \frac{T_i\,\hat{p}}{\hat{e}(X_i)} + \frac{(1 - T_i)(1 - \hat{p})}{1 - \hat{e}(X_i)}, \qquad \hat{\tau}_{\text{IPW}} = \frac{\sum_{i: T_i=1} w_i Y_i}{\sum_{i: T_i=1} w_i} - \frac{\sum_{i: T_i=0} w_i Y_i}{\sum_{i: T_i=0} w_i}$$
  For **ATT**, use $w_i = T_i + (1 - T_i)\frac{\hat{e}(X_i)}{1 - \hat{e}(X_i)}$.
- **Matching:** Nearest-neighbor with caliper (e.g., $0.2\,\text{SD}(\text{logit}(\hat{e}))$), Mahalanobis distance, or Coarsened Exact Matching (CEM). Intuitive and transparent, but discards unmatched units (often changing ATE $\to$ ATT) and can have higher variance than weighting.
- **Doubly Robust AIPW (Augmented IPW — Preferred):**
  Combine propensity model $\hat{e}(X)$ and outcome regressions $\hat{\mu}_1(X) = \widehat{\mathbb{E}}[Y\mid T=1, X]$, $\hat{\mu}_0(X) = \widehat{\mathbb{E}}[Y\mid T=0, X]$ via the influence-function pseudo-outcome:
  $$\psi_i = \left[\hat{\mu}_1(X_i) - \hat{\mu}_0(X_i)\right] + \frac{T_i\,(Y_i - \hat{\mu}_1(X_i))}{\hat{e}(X_i)} - \frac{(1 - T_i)\,(Y_i - \hat{\mu}_0(X_i))}{1 - \hat{e}(X_i)}$$
  $$\hat{\tau}_{\text{AIPW}} = \frac{1}{n}\sum_{i=1}^n \psi_i, \qquad \widehat{\text{SE}}(\hat{\tau}_{\text{AIPW}}) = \sqrt{\frac{1}{n(n-1)}\sum_{i=1}^n (\psi_i - \hat{\tau}_{\text{AIPW}})^2}$$
  **Double robustness:** Consistent if *either* $\hat{e}(X)$ or $(\hat{\mu}_0, \hat{\mu}_1)$ is correctly specified. When using flexible ML models (GBDTs, Random Forests), **always use $K$-fold cross-fitting** (predict $\hat{e}^{(-k)}(X_i)$ and $\hat{\mu}_t^{(-k)}(X_i)$ from out-of-fold models) to achieve $\sqrt{n}$-consistency (Double/Debiased ML, Chernozhukov et al. 2018).

### 3.2 Overlap & Weight Diagnostics
1. **Propensity density plot:** Inspect $\hat{e}(X)$ distribution separately for $T=1$ and $T=0$. Values piling up near $0$ or $1$ signal positivity failure.
2. **Effective Sample Size (ESS):** Within each arm, $\text{ESS}_t = \frac{(\sum_{i\in t} w_i)^2}{\sum_{i\in t} w_i^2}$. If $\text{ESS}_t \ll n_t$ (e.g., $< 30\%$ of $n_t$), a handful of units dominate the estimate.
3. **Post-weighting balance:** Recompute weighted SMD across all confounders; target $|\text{SMD}| < 0.1$.
4. **Remedy for poor overlap:** Trim extreme propensity scores (e.g., Crump rule $\hat{e}(X) \in [0.05, 0.95]$ or $[0.10, 0.90]$) OR switch to **overlap weights (ATO)** $w_1 = 1 - \hat{e}(X)$, $w_0 = \hat{e}(X)$, which achieve exact balance for logistic propensity scores and minimize asymptotic variance. **Always disclose that trimming/ATO changes the target population from ATE to the overlap subpopulation.**

---

## 4. Difference-in-Differences (DiD) & Staggered Adoption

### 4.1 Canonical 2×2 DiD
With treated group $D_i \in \{0,1\}$ and post indicator $\text{Post}_t \in \{0,1\}$:

$$Y_{it} = \alpha + \beta D_i + \gamma \text{Post}_t + \tau (D_i \times \text{Post}_t) + \varepsilon_{it}$$

$$\hat{\tau}_{\text{DiD}} = (\bar{Y}_{1,\text{post}} - \bar{Y}_{1,\text{pre}}) - (\bar{Y}_{0,\text{post}} - \bar{Y}_{0,\text{pre}})$$

**Identifying assumptions:**
- **Parallel trends:** $\mathbb{E}[Y_{i,\text{post}}(0) - Y_{i,\text{pre}}(0) \mid D_i=1] = \mathbb{E}[Y_{i,\text{post}}(0) - Y_{i,\text{pre}}(0) \mid D_i=0]$. **Scale-sensitive:** parallel trends in levels $Y$ generally contradicts parallel trends in $\log(Y)$ if baseline levels differ!
- **No anticipation:** Treatment has no causal effect before launch ($t < g_i$).
- **Stable group composition:** For repeated cross-sections, unit mix within treated/control groups does not shift over time.

### 4.2 Event-Study Pre-Trend Diagnostics
Estimate dynamic leads and lags relative to treatment onset $g_i$ (omitting $k = -1$ as reference):

$$Y_{it} = \alpha_i + \lambda_t + \sum_{k \ne -1} \tau_k\,\mathbb{1}[t - g_i = k] + \varepsilon_{it}$$

- Check both individual pre-period estimates $\hat{\tau}_{k < -1}$ and a joint Wald $F$-test of $H_0: \tau_{-K} = \dots = \tau_{-2} = 0$.
- **Roth (2022) pre-testing caveat:** Failing to reject $H_0$ does *not* prove parallel trends—low power can miss economically large linear trends, and conditioning publication on passing a pre-test introduces pre-test bias. Pair event-study plots with **Rambachan & Roth (2023) sensitivity bounds** (asking how large a post-period trend violation $\bar{M}$ could be before the CI includes zero).

### 4.3 Staggered Adoption & TWFE Negative-Weight Failure
When units adopt treatment at **different times** $g_i \in \{g_1, g_2, \dots, \infty\}$, naive Two-Way Fixed Effects (TWFE):

$$Y_{it} = \alpha_i + \lambda_t + \tau_{\text{TWFE}}\,D_{it} + \varepsilon_{it}$$

decomposes (Goodman-Bacon 2021) into a weighted average of all 2×2 comparisons—including **"forbidden comparisons"** where **already-treated units serve as controls** for late-treated units. When treatment effects evolve dynamically over time after adoption, already-treated units carry **negative weights**, which can flip the sign of $\hat{\tau}_{\text{TWFE}}$ even if every unit's true effect is positive!

**Modern heterogeneity-robust estimators:**
- **Callaway & Sant'Anna (2021):** Estimates cohort-time $\text{ATT}(g, t)$ comparing cohort $g$ strictly against never-treated or not-yet-treated units (with doubly robust covariate conditioning), then aggregates to overall or event-time ATT.
- **Sun & Abraham (2021):** Interaction-weighted event-study estimator (cohort-specific relative-time interactions averaged by cohort shares).
- **Stacked DiD:** Build clean cohort-specific event windows pairing each adoption cohort strictly with clean never-treated (or not-yet-treated) controls, then fit with cohort-by-unit and cohort-by-time fixed effects.
- **Imputation estimator (Borusyak, Jaravel & Spiess 2024):** Fit $\hat{Y}_{it}(0)$ strictly on untreated $(i,t)$ observations, then average $Y_{it} - \hat{Y}_{it}(0)$ over treated cells.

### 4.4 Panel Inference & Clustering
Serial correlation in panel residuals causes unclustered or HC3 SEs to dramatically understate uncertainty (Bertrand, Duflo & Mullainathan 2004).
- **Cluster SEs at the treatment-assignment level** (e.g., `market_id` or `state_id`, not `unit × time`).
- When the number of clusters $G < 40$ (or treated clusters $G_1 < 10$), asymptotic cluster SEs over-reject; use **wild cluster bootstrap** (Webb or Rademacher weights) or randomization inference.

---

## 5. Regression Discontinuity Design (RDD)

Treatment switches at cutoff $c$ of continuous running variable $R_i$:
- **Sharp RDD:** $T_i = \mathbb{1}[R_i \ge c]$. Estimand: $\tau_{\text{SRD}} = \lim_{r \downarrow c}\mathbb{E}[Y\mid R=r] - \lim_{r \uparrow c}\mathbb{E}[Y\mid R=r]$.
- **Fuzzy RDD:** Compliance jumps discontinuously at $c$ ($\lim_{r\downarrow c}P(T=1|R=r) - \lim_{r\uparrow c}P(T=1|R=r) \ne 0$). Estimate via local IV / Wald ratio:
  $$\tau_{\text{FRD}} = \frac{\lim_{r \downarrow c}\mathbb{E}[Y\mid R=r] - \lim_{r \uparrow c}\mathbb{E}[Y\mid R=r]}{\lim_{r \downarrow c}\mathbb{E}[T\mid R=r] - \lim_{r \uparrow c}\mathbb{E}[T\mid R=r]}$$

**Best practices & diagnostics:**
1. **Local linear regression ($p=1$) with triangular kernel** $K(u) = \max(0, 1 - |u|)$ within bandwidth $h$ (`|R - c| <= h`). Avoid high-order global polynomials ($p \ge 3$), which create boundary overfitting and noisy weights (Gelman & Imbens 2019).
2. **Bias-corrected robust inference:** Use MSE-optimal bandwidth $h_{\text{MSE}}$ with bias-corrected robust CIs (Calonico, Cattaneo & Titiunik 2014 — CCT).
3. **Manipulation test (McCrary / Cattaneo–Jansson–Ma):** Test continuity of the density $f_R(r)$ at $r = c$. Bunching just above (or below) $c$ indicates strategic sorting and invalidates RDD.
4. **Covariate continuity:** Run the exact RDD estimator on pre-treatment covariates as fake outcomes—none should jump at $c$.
5. **Robustness suite:** Bandwidth sensitivity ($0.5h, 0.75h, 1.0h, 1.5h, 2.0h$), **donut-hole RDD** (dropping units immediately adjacent to $c$ if rounding/heaping occurs), and placebo cutoffs away from $c$.
6. **External validity:** RDD estimates apply strictly to units near $R = c$; do not extrapolate to units far from the threshold without additional assumptions.

---

## 6. Instrumental Variables (IV / 2SLS)

An instrument $Z_i$ identifies the **LATE** (effect on compliers) under four assumptions:
1. **Relevance:** $\text{Cov}(Z, T) \ne 0$ (testable via first-stage partial $F$).
2. **Independence / Exogeneity:** $Z \perp \{Y(t, z), T(z)\}$ (no confounding of $Z$).
3. **Exclusion restriction:** $Z$ affects $Y$ **only** through $T$ ($Y(t, z) = Y(t)$). **Untestable**—must be argued via institutional/experimental mechanics (e.g., randomized encouragement design).
4. **Monotonicity:** No defiers ($T_i(1) \ge T_i(0)$ for all $i$).

**Two-Stage Least Squares (2SLS) & Weak-IV Diagnostics:**
- **Wald estimator (binary $Z, T$):** $\hat{\tau}_{\text{IV}} = \frac{\widehat{\text{Cov}}(Y, Z)}{\widehat{\text{Cov}}(T, Z)} = \frac{\text{ITT}_Y}{\text{ITT}_T}$.
- **First-stage strength:** Check heteroskedasticity/cluster-robust first-stage partial $F$-statistic (Kleibergen–Paap / Montiel Olea–Pflueger effective $F$).
  - $F < 10$: **Weak instrument**—2SLS is biased toward OLS, SEs are invalid, and even a tiny exclusion violation is magnified by $1/\text{Cov}(Z,T)$.
  - Lee et al. (2022) show unmodified 5% Wald $t$-tests require $F > 104.7$ for guaranteed size control; for moderate $F \in [10, 100]$, always report **Anderson–Rubin (AR) weak-IV-robust confidence intervals** or $tF$-adjusted critical values.
- **Never compute manual 2SLS SEs** by plugging first-stage $\hat{T}$ into a second-stage `sm.OLS` call—that produces **incorrect standard errors**! Always compute proper 2SLS / IV sandwich SEs (`linearmodels.iv.IV2SLS` or explicit 2SLS residual variance using true $T$, not $\hat{T}$).

---

## 7. Sensitivity Analysis & Red-Light Criteria

### 7.1 E-Value (VanderWeele & Ding 2017)
Quantifies the minimum strength of association (on the risk-ratio scale) that an unmeasured confounder $U$ would need with **both** treatment $T$ and outcome $Y$ (conditional on measured $X$) to fully explain away an observed risk ratio $\text{RR} \ge 1$:

$$E(\text{RR}) = \text{RR} + \sqrt{\text{RR}\,(\text{RR} - 1)}$$

(If $\text{RR} < 1$, replace $\text{RR}$ with $1/\text{RR}$. Also compute $E(\text{CI}_{\text{limit}})$ for the confidence-interval bound closest to the null $1$; if the CI crosses $1$, $E(\text{CI}_{\text{limit}}) = 1$.) For continuous standardized mean difference $d = \hat{\tau}/\sigma_Y$, convert via the approximate $\text{RR} \approx \exp(0.91\,|d|)$ before applying the formula.

### 7.2 Rosenbaum Bounds (Matched Studies)
For matched pairs, parameter $\Gamma \ge 1$ bounds the ratio of treatment odds between two units with identical observed covariates $X$: $\frac{1}{\Gamma} \le \frac{e(x_i)/(1-e(x_i))}{e(x_j)/(1-e(x_j))} \le \Gamma$. Report the smallest $\Gamma$ at which the worst-case Wilcoxon signed-rank / McNemar p-value crosses $0.05$. If $\Gamma \approx 1.1$, even mild unmeasured selection destroys significance.

### 7.3 Cinelli & Hazlett (2020) OVB Benchmarking
For linear regression, report the Robustness Value $\text{RV}_{q=1}$: the minimum partial $R^2$ an omitted confounder would need with both treatment and outcome to reduce the point estimate to zero, benchmarked against the strongest observed covariate.

### 7.4 Red-Light Criteria: When Causal Conclusions Are NOT Justified
Stop and refuse to make a causal claim if ANY of the following hold:
1. **Unresolved SRM** ($p < 0.001$) or broken randomization assignment in an A/B test.
2. **Severe positivity violation** (near-zero overlap / collapsed ESS) with no defensible local estimand.
3. **Clear assumption refutation:** Strong differential pre-trends in DiD, density bunching at the cutoff in RDD, or $F < 10$ / obvious direct $Z \to Y$ path in IV.
4. **Irreducible unobserved confounding** with no quasi-experimental anchor and fragile sensitivity bounds (e.g., $E(\text{CI}_{\text{limit}}) < 1.3$ when major confounders like user intent or baseline health are unmeasured).
5. **Post-treatment selection/collider conditioning** that cannot be unwound because untreated/unselected units were never logged.
