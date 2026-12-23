---
name: ml-problem-framing-and-baselines
description: Translate ambiguous business goals into rigorous analytical or machine learning problem specifications, gate whether ML is justified over deterministic rules/SQL/statistics, select aligned task formulations, loss functions, evaluation metrics, and cost-sensitive decision rules, and build a verified baseline ladder (domain heuristic, Dummy/seasonal naive, simple interpretable model) before complex models. Activate when scoping churn, fraud, pricing, forecasting, ranking, clustering, anomaly detection, or recommendation problems; aligning surrogate losses to online KPIs under capacity or cost constraints; or challenging premature deep learning and LLM proposals. Hand off raw profiling to data-profiling-and-eda, schema contracts to data-quality-and-validation, feature creation to feature-engineering, split/leakage audits to model-validation-and-data-leakage-audit, and causal uplift design to experimental-design-and-causal-inference.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: data-science
---

# ML Problem Framing and Baselines

## 1. Purpose & Scope

Convert ambiguous business objectives into falsifiable decision specifications, determine whether machine learning is actually warranted (Ponytail minimalism), align surrogate losses and offline metrics with online business KPIs, and establish an ordered baseline ladder **before** investing in feature engineering, gradient boosting, deep learning, or LLMs.

### Explicit Scope Boundaries & Handoffs
| When You Need To... | Hand Off To |
|---|---|
| Profile raw distributions, missingness, grain, and target anomalies first | `data-profiling-and-eda` |
| Enforce schema, null, range, and deduplication contracts | `data-quality-and-validation` |
| Engineer leak-free domain features, encodings, and imputations | `feature-engineering` |
| Design group/temporal CV schemes and audit post-outcome target leakage | `model-validation-and-data-leakage-audit` |
| Build tuned `Pipeline`/`ColumnTransformer` tabular models | `scikit-learn-model-development` |
| Model stationarity, ETS/SARIMA, lag features, and prediction intervals | `time-series-analysis-and-forecasting` |
| Calibrate probabilities and optimize operating thresholds on validation data | `model-evaluation-and-threshold-optimization` |
| Diagnose subgroup errors, residuals, and SHAP feature attributions | `model-error-analysis-and-interpretability` |
| Estimate causal treatment effects (uplift/CATE) or size A/B tests | `experimental-design-and-causal-inference` |
| Budget VRAM/RAM or train deep learning / LLM systems *(only after baselines fail)* | `hardware-aware-ml-training-and-inference`, `pytorch-model-development`, `llm-application-and-agent-engineering` |
| Independently audit methodological rigor before production promotion | `scientific-methodology-reviewer` |

---

## 2. When to Activate

- A stakeholder asks to "predict X", "build an AI for Y", or "optimize Z" without a defined decision, actor, intervention cost, or success metric.
- Deciding whether a problem belongs in SQL/deterministic rules, mathematical optimization, statistical estimation, classic tabular ML, deep learning, or an LLM.
- Choosing between classification, probability estimation, regression (L2/L1/Huber/Quantile/Poisson/Tweedie), ranking, clustering, anomaly detection, forecasting, or recommendation.
- Translating asymmetric error costs (TP/FP/TN/FN payoffs) or capacity constraints (e.g., top-K review queues, fixed outreach budgets) into decision rules and offline metrics.
- Building Level 0 (domain rule), Level 1 (`DummyClassifier`/`DummyRegressor`/seasonal naive), and Level 2 (linear/shallow tree) baselines to set a promotion bar.

---

## 3. Prerequisites & Initial Inspection

Before writing modeling code, inspect and record these operational facts (run `data-profiling-and-eda` first if raw data has never been audited):

1. **Decision Mechanics:** Who acts on the output (automated system vs. human queue), what action is taken, at what cadence/latency (ms real-time vs. daily batch), and what happens on abstain/fallback?
2. **Label & Feedback Audit:** How is ground truth observed, what is the label maturity delay (e.g., 30-day default, 90-day churn), and does past intervention censor or bias labels (selective labeling)?
3. **Economics & Capacity:** Direct cost of false positives, false negatives, and interventions; hard throughput caps (e.g., max $K$ manual reviews/day).
4. **Data & Hardware Envelope:** Record row count, distinct entity count, positive class count, time span, CPU cores, RAM, disk, and installed library versions (`python3 -c "import numpy, pandas, sklearn; print(numpy.__version__, pandas.__version__, sklearn.__version__)"`).

---

## 4. Decision-Making Framework

### A. ML Necessity Gate (Ponytail Minimalism)
Never default to ML. Pass every proposal through this gate—see [references/ml-necessity-and-baseline-ladder.md](references/ml-necessity-and-baseline-ladder.md) for the full rejection checklist and feasibility gates.

| Solution Tier | Choose When | Unsuitable When | Key Trade-Off |
|---|---|---|---|
| **SQL / Deterministic Rules** | Clear domain thresholds, policy logic, <10 interacting conditions, auditable compliance required | High-dimensional noisy interactions; rapidly shifting distributions | Near-zero latency/maintenance; brittle under subtle multi-feature drift |
| **Optimization / OR** | Known deterministic constraints & objective (routing, scheduling, budget allocation) | Uncertain outcomes must first be estimated from historical data | Provably optimal given inputs; requires accurate input parameters |
| **Statistical Estimate / Lookup** | Low-dimensional rates, smoothed segment averages, hierarchical shrinkage, small $N$ | Rich entity-level personalization across dozens of correlated features | Transparent intervals & low variance; limited individual resolution |
| **Classic Tabular ML** | Structured data, $N \ge 10^3$ labeled events, noisy nonlinear patterns beating Level 0 rules | No reliable labels, extreme cold start, or unstructured multimodal inputs | Strong ROI on CPU; requires monitoring, retraining, and leakage control |
| **Deep Learning / LLM** | Unstructured text/vision/audio/sequences where Level 2 & tabular baselines hit a hard ceiling | Standard tabular problems, strict <10 ms CPU SLAs, or rule-solvable routing | High semantic capacity; high compute, latency, non-determinism, and eval cost |

### B. Task Formulation & Loss-to-KPI Alignment
Open [references/task-framing-and-loss-selection.md](references/task-framing-and-loss-selection.md) for full mathematical derivations, loss comparisons, and cost-matrix formulas.

| Task Family | Primary Surrogate Loss | Core Offline Metric | Watch-Out / Anti-Pattern |
|---|---|---|---|
| **Binary Probability** | Log-loss (cross-entropy) | Log-loss, Brier, ECE + Expected Value | Predicting hard 0/1 labels discards uncertainty needed for asymmetric costs |
| **Imbalanced Detection** | Weighted/focal or standard log-loss + calibration | PR-AUC (AP), Recall@K, Net Value | Optimizing ROC-AUC or Accuracy masks catastrophic FP volume |
| **Continuous Regression** | L2 (MSE), L1 (MAE), Huber, Quantile, Poisson/Tweedie | RMSE, MAE, Pinball, Mean Tweedie Deviance | Using MSE on heavy-tailed/zero-inflated targets lets top 1% outliers dominate |
| **Ranking / Triage** | Pairwise (LambdaRank) or Listwise (NDCG) | NDCG@K, Precision@K, MRR | Using pointwise classification when only top-K relative order matters |
| **Forecasting** | MAE / Pinball / Tweedie (intermittent) | MASE, WAPE, Pinball / CRPS | Optimizing MAPE when actuals contain zeros; leaking future covariates |
| **Anomaly Detection** | Supervised rare-class if labels exist; else Isolation/density | Recall@Alert-Budget, Precision@K | Treating unsupervised scores as calibrated probabilities without labeled audit |
| **Clustering** | Inertia / GMM log-likelihood / HDBSCAN density | Downstream task utility, stability, silhouette | Deploying clusters without a concrete downstream action per segment |
| **Recommendation** | BPR / sampled softmax / implicit matrix factorization | Recall@K, NDCG@K, coverage, diversity | Ignoring popularity baseline and cold-start item/user fallback |

---

## 5. Step-by-Step Workflow

1. **Write the 1-Page Decision Specification:** Define the exact decision, actor, unit of scoring, prediction timestamp $t_0$, label horizon $t_0 + \Delta$, intervention cost, capacity cap $K$, and online business KPI. *Branch:* If the business actually needs *who responds to an intervention* rather than *who has high baseline risk*, flag causal uplift and hand off to `experimental-design-and-causal-inference`.
2. **Run the ML Necessity Gate:** Check whether a 3–5 condition SQL query, lookup table, or optimization formulation meets the business threshold. *Branch:* If a deterministic rule achieves $\ge 90\%$ of target value or data lacks reliable labels/feedback, deliver the non-ML solution and stop.
3. **Lock Task, Loss, Cost Matrix & Offline-to-Online Chain:** Map Surrogate Loss $\to$ Offline Metric $\to$ Decision Policy (cost-optimal threshold $p^*$ or Top-$K$ queue) $\to$ Online KPI. Document assumptions in the expected value matrix $(V_{\text{TP}}, V_{\text{FP}}, V_{\text{TN}}, V_{\text{FN}})$.
4. **Define Point-in-Time & Split Contract:** Freeze which features are genuinely available at $t_0$, specify label maturity cutoffs, and choose the primary split axis (time-ordered or entity-grouped) before touching baseline code.
5. **Execute the Baseline Ladder (Strictly in Order):**
   - **Level 0 (Domain Heuristic / SQL Rule):** Current business rule or simplest 2–3 threshold policy.
   - **Level 1 (Statistical / Trivial):** `DummyClassifier(strategy="prior")`, `DummyRegressor(strategy="median")`, popularity ranker, or seasonal naive forecast.
   - **Level 2 (Simple Interpretable ML):** Regularized `LogisticRegression`, `Ridge`/`HuberRegressor`/`TweedieRegressor`, or depth-3 `DecisionTree` inside a leak-free `Pipeline`.
6. **Apply the Promotion Gate:** Only escalate to complex models (GBDTs, neural nets, LLMs) if Level 2 beats both Level 0 and Level 1 by a practically meaningful, bootstrap-verified margin on business value *and* meets latency/maintenance budgets.

---

## 6. Technical Implementation

Run a leak-free baseline ladder comparing a Level 0 domain rule, Level 1 `DummyClassifier`, and Level 2 `LogisticRegression` on both proper scoring rules and expected business value under a Top-$K$ capacity constraint. See [examples/problem-framing-spec.md](examples/problem-framing-spec.md) for the full worked specification and complete script.

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def expected_value_top_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int,
    v_tp: float,
    v_fp: float,
    v_fn: float = 0.0,
    v_tn: float = 0.0,
) -> float:
    """Compute total business value when acting on the top-k highest scores."""
    n = len(y_true)
    k = min(max(int(k), 0), n)
    act = np.zeros(n, dtype=bool)
    if k > 0:
        top_idx = np.argsort(-scores, kind="mergesort")[:k]
        act[top_idx] = True
    tp = int(np.sum(act & (y_true == 1)))
    fp = int(np.sum(act & (y_true == 0)))
    fn = int(np.sum((~act) & (y_true == 1)))
    tn = int(np.sum((~act) & (y_true == 0)))
    return tp * v_tp + fp * v_fp + fn * v_fn + tn * v_tn

def evaluate_ladder(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    rule_score_fn,
    budget_k: int,
    v_tp: float,
    v_fp: float,
) -> pd.DataFrame:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    models = {
        "L1_dummy_prior": DummyClassifier(strategy="prior"),
        "L2_logistic": Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))]),
    }
    rows = []
    # Level 0: deterministic domain heuristic score
    rule_scores = np.asarray(rule_score_fn(X_val), dtype=float)
    rows.append({
        "model": "L0_domain_rule",
        "pr_auc": average_precision_score(y_val, rule_scores),
        "log_loss": np.nan,
        "brier": np.nan,
        "net_value_top_k": expected_value_top_k(y_val, rule_scores, budget_k, v_tp, v_fp),
    })
    for name, est in models.items():
        est.fit(X_train, y_train)
        probs = est.predict_proba(X_val)[:, 1]
        rows.append({
            "model": name,
            "pr_auc": average_precision_score(y_val, probs),
            "log_loss": log_loss(y_val, probs, labels=[0, 1]),
            "brier": brier_score_loss(y_val, probs),
            "net_value_top_k": expected_value_top_k(y_val, probs, budget_k, v_tp, v_fp),
        })
    return pd.DataFrame(rows)
```

---

## 7. Validation & Quality Assurance

Run these mandatory framing checks before signing off on baselines:
- **Sanity Floor Check:** Verify `DummyClassifier(strategy="prior")` produces PR-AUC $\approx$ base rate and log-loss $\approx -[\bar{y}\ln\bar{y} + (1-\bar{y})\ln(1-\bar{y})]$. Any deviation indicates split or metric bugs.
- **Cost-Matrix Break-Even Check:** Compute the Bayes-optimal action threshold $p^* = \frac{V_{\text{TN}} - V_{\text{FP}}}{(V_{\text{TP}} - V_{\text{FN}}) + (V_{\text{TN}} - V_{\text{FP}})}$ and verify whether `p*` is achievable given the base rate and capacity cap $K$.
- **Point-in-Time Feature Audit:** Confirm zero features encode post-decision events (e.g., cancellation ticket, chargeback flag, final invoice status) and that train/val splits respect time order or entity grouping with zero entity overlap.
- **Bootstrap Lift Uncertainty:** Estimate a 95% paired bootstrap confidence interval on $\Delta\text{Value} = \text{Value}(\text{L2}) - \text{Value}(\text{L0})$; do not escalate to ML if the interval spans zero or fails to cover engineering/ops cost.
- **Tie-Breaking & Edge Cases:** Verify deterministic tie-breaking (`kind="mergesort"`), behavior when $K = 0$ or $K > N$, and handling of unseen categories or all-null feature columns.

---

## 8. Failure Modes & Troubleshooting

| Symptom | Root Cause | Diagnostic & Remediation |
|---|---|---|
| Offline AUC rises, online KPI drops | Surrogate loss / metric misaligned with business payoff or capacity | Replace accuracy/ROC-AUC with expected value at operating $K$ or threshold $p^*$ |
| High-risk retention targeting loses money | Predicting churn risk $P(Y=1\mid X)$ instead of causal persuasion uplift | Audit "sure things" vs "lost causes"; hand off to `experimental-design-and-causal-inference` |
| Regression predicts high average everywhere | L2/MSE dominated by extreme right-tail outliers or zero-inflation | Switch to Huber, L1/Quantile, or Tweedie (`power` in $(1,2)$) and compare median/tail errors |
| Baseline logistic beats complex model or ties SQL rule | Low signal-to-noise, tiny labeled $N$, or deterministic underlying process | Ship the Level 0 SQL rule or Level 2 model; document why extra complexity failed ROI |
| Probability-based expected value overspends | Uncalibrated probabilities (especially from trees/SVMs or class weighting) | Check Brier/ECE; avoid blind oversampling; hand off calibration to `model-evaluation-and-threshold-optimization` |
| Model degrades rapidly after launch | Selective labeling / feedback loop (only approved or intervened items get labels) | Log propensity scores, reserve small exploration traffic (e.g., 2–5% randomized holdout) |

---

## 9. Performance & Resource Optimization

- **Budget Latency at Framing Time:** Measure p99 serving latency budgets upfront (e.g., <20 ms inline checkout vs. nightly batch). A SQL rule or linear dot product runs in <1 ms on CPU with negligible RAM; do not propose an LLM or heavy ensemble when real-time CPU budgets forbid it.
- **Push Level 0 to SQL / Columnar Engines:** Compute deterministic heuristics, cohort averages, and baseline aggregates directly in SQL, DuckDB, or Polars lazy mode rather than loading millions of rows into pandas.
- **CPU-First Baselines:** `LogisticRegression(solver="lbfgs"|"saga")`, `Ridge`, `TweedieRegressor`, and `SGDClassifier` train on $10^5$–$10^6$ rows on standard CPU cores in seconds; reserve GPUs strictly for validated Level 3+ escalation.

---

## 10. Security, Privacy & Responsible Engineering

- **Objective & Cost-Matrix Fairness:** Inspect whether asymmetric FP/FN costs or proxy variables (ZIP code, device type, name-derived features) systematically penalize protected groups; document subgroup error rates even at Level 0 and Level 2.
- **Data Minimization at Schema Design:** Exclude raw PII (SSN, email, phone, full address) from the framing feature contract unless cryptographically hashed for entity-split keys only.
- **Feedback-Loop Harm Prevention:** Identify self-fulfilling prophecies (e.g., predictive policing, credit denial preventing repayment observation) during Step 1 before locking labels.
- **Safe Baseline Artifacts:** Store framing specs, cost matrices, and baseline metrics in plain Markdown/JSON/Parquet; avoid sharing untrusted `pickle` files for model serialization.

---

## 11. Output Expectations

Every completed framing and baseline engagement MUST deliver:
1. **1-Page Problem Framing Spec:** Decision, actor, cadence/SLA, unit of prediction, $t_0$ vs. label horizon, online KPI, offline metric, surrogate loss, and cost/capacity policy.
2. **ML Necessity Verdict:** Explicit **Go / No-Go / Defer-to-Rules** recommendation with rationale.
3. **Baseline Ladder Report:** Side-by-side table of Level 0, Level 1, and Level 2 on proper scoring metrics, business value (with paired bootstrap 95% CI), and p99 inference latency.
4. **Risks, Assumptions & Next Handoff:** Known label delays, censoring/feedback risks, sample-size limitations, and the exact next skill to activate.

---

## 12. References

### Bundled Skill References (Open As Needed)
- **[references/task-framing-and-loss-selection.md](references/task-framing-and-loss-selection.md)** — Open during Steps 3–4 when choosing between classification, probability estimation, skewed/zero-inflated regression losses (L2/L1/Huber/Quantile/Poisson/Tweedie), ranking, forecasting, anomaly detection, clustering, recommendation, or deriving cost-matrix thresholds and Top-$K$ utility.
- **[references/ml-necessity-and-baseline-ladder.md](references/ml-necessity-and-baseline-ladder.md)** — Open during Steps 2 and 5–6 when applying the Ponytail ML Necessity Gate, rejecting premature DL/LLMs, sizing minimum label volumes, or enforcing promotion criteria across Levels 0–3.
- **[examples/problem-framing-spec.md](examples/problem-framing-spec.md)** — Open for a complete worked SaaS churn retention framing document and an executable Python baseline ladder script comparing a rule heuristic, `DummyClassifier`, and `LogisticRegression` on expected business value.

### Verified External Documentation
- [scikit-learn Metrics & Scoring](https://scikit-learn.org/stable/modules/model_evaluation.html) — Official documentation for proper scoring rules, Tweedie/Pinball/Huber losses, and `DummyClassifier`/`DummyRegressor`.
- [Forecasting: Principles and Practice (3rd ed.)](https://otexts.com/fpp3/) — Hyndman & Athanasopoulos reference for forecasting horizons, seasonal naive baselines, and MASE/scale-free accuracy.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) — Hastie, Tibshirani & Friedman reference on loss functions, Bayes decision boundaries, and bias-variance trade-offs.
- [Causal Inference: What If](https://miguelhernan.org/whatifbook) — Hernán & Robins reference for distinguishing predictive risk from causal intervention effect.
- [Ponytail Engineering Philosophy](https://github.com/DietrichGebert/ponytail) — Minimalism decision ladder for avoiding unnecessary code, models, and infrastructure.
