# ML Necessity Gate & Baseline Ladder Reference

Use this reference during **Steps 2, 5, and 6** of `ml-problem-framing-and-baselines` to decide whether ML should exist at all, verify operational/data feasibility, and enforce disciplined progression up the baseline ladder.

---

## 1. The Ponytail ML Necessity Gate (Rejection Checklist)

Aligned with `AGENT_PRINCIPLES.md` (Ponytail Minimalism: *the best model is the one you never had to maintain*), answer all **7 Gate Questions** before approving any ML model build:

| # | Gate Question | Red Flag (Reject or Defer ML) | Recommended Non-ML Alternative |
|---|---|---|---|
| 1 | **Is the decision already deterministic?** | Business logic, tax/SLA rules, policy compliance, or exact thresholds define the answer. | SQL query, versioned rules table, or pure Python policy function. |
| 2 | **Is the problem actually resource allocation with known inputs?** | Inputs are known/fixed and the hard part is satisfying constraints (routing, scheduling, staffing). | Linear/integer programming (`scipy.optimize.milp` / OR-Tools) or greedy heuristics. |
| 3 | **Are reliable, timely ground-truth labels available?** | No historical outcomes, labels are purely subjective/noisy, or label delay exceeds business decision horizon without a verified proxy. | Instrumentation + human labeling protocol + heuristic triage queue first. |
| 4 | **Can a 3-rule SQL query or lookup table capture $\ge 90\%$ of the addressable value?** | Almost all variance comes from 1–3 obvious signals (e.g., overdue days, contract expiry, recent inactivity). | Deploy the SQL/lookup rule in production immediately; measure real KPI lift first. |
| 5 | **Is the total addressable economic gain larger than lifecycle ML cost?** | Annual expected gain is \$15k, while feature pipelines, monitoring, retraining, and on-call maintenance cost \$60k+/yr. | Keep a transparent statistical scorecard or manual process. |
| 6 | **Can the downstream system actually act on probabilistic predictions?** | No API/workflow hook exists, or stakeholders demand deterministic exact explanations for every edge case. | Build the action workflow around a rule baseline first; add ML later if ROI proves out. |
| 7 | **Is an LLM / Deep Learning model being requested for structured tabular or simple routing tasks?** | Stakeholder asks for "a Transformer/LLM" on 12 numeric/categorical columns or 3-rule SLA routing. | Reject LLM/DL; benchmark Level 0 SQL rule + Level 2 linear/tree model on CPU. |

### When ML *Is* Clearly Justified
Approve ML progression when **all four** hold:
1. A recurring decision with measurable payoff occurs at sufficient scale (hundreds to millions of decisions/month).
2. Multiple noisy, interacting signals carry predictive power that static rules fail to maintain across segments or time.
3. Unbiased (or bias-correctable) historical labels exist at the true point-of-decision feature snapshot $t_0$.
4. A simple Level 2 ML baseline measurably outperforms the best Level 0 domain rule on held-out business value by a margin exceeding operational overhead.

---

## 2. Feasibility Gates: Data Volume, Latency & Feedback Loops

Before writing Level 2+ code, verify these hard operational envelopes:

### A. Minimum Viable Data & Label Volume Heuristics
*Rule of thumb:* Model capacity scales with **effective sample size** (minority-class events or independent entities), **not** total raw rows.

| Problem Regime | Rough Minimum Effective Sample Size | Practical Guidance |
|---|---|---|
| **Deterministic SQL / Rule** | 0 labeled rows (domain knowledge + 50–100 audit rows to verify) | Always build first regardless of $N$. |
| **Smoothed Segment Rates / Empirical Bayes** | 50–300 events across key cohorts | Prefer hierarchical shrinkage over complex ML when $N$ is small. |
| **Regularized Linear / Logistic / Shallow Tree (Level 2)** | $\ge 10$–$20$ minority-class events per active degree of freedom (typically $\ge 200$–$500$ positive events across $\ge 2$ time periods) | Strong L2 regularization (`C` tuned on CV), low-cardinality features, strict entity/time splits. |
| **Tabular GBDTs (Level 3)** | $\ge 1{,}000$–$5{,}000$ labeled events with nontrivial interactions | Hand off to `scikit-learn-model-development` only after beating Level 2. |
| **Fine-Tuned Neural Nets / Transformers (Level 4)** | Unstructured modalities (text/image/audio/logs) or $\ge 50{,}000$+ complex sequence examples where pretrained embeddings + linear probe (Level 2.5) saturate | Always test frozen pretrained embeddings + linear/logistic head before end-to-end fine-tuning. |

*Cautionary note:* 10 million rows containing only 40 unique fraudulent accounts has an effective sample size of ~40 for generalization across accounts—not 10 million.

### B. Latency & Serving Feasibility Matrix

| Decision SLA (p99) | Feasible Model Tiers | Feature Serving Requirement | Unsuitable Choices |
|---|---|---|---|
| **< 5 ms (inline high-QPS)** | SQL/in-memory rules, linear/logistic dot product, small lookup tables | Precomputed in-memory / Redis features only | Remote LLM APIs, heavy GBDT ensembles with live SQL joins |
| **5–100 ms (interactive API)** | Linear models, calibrated GBDTs (ONNX/native), small cached embeddings | Low-latency feature store or request-payload features | Multi-step agentic LLM chains, unbatched large neural nets on CPU |
| **100 ms–5 s (human-facing UI / async)** | GBDTs, small cross-encoders, compact local/API LLMs (when text-heavy) | Request-time enrichment or lightweight retrieval | Unbounded iterative tool loops without timeouts |
| **Minutes–Daily (batch scoring)** | Any validated tier (SQL, tabular ML, forecasting, batch DL) | Warehouse/lakehouse batch tables (Parquet/SQL) | Over-engineering real-time streaming infra for a daily campaign |

### C. Feedback-Loop & Label-Delay Audit
- **Label Maturity Lag:** If ground truth takes 60 days to settle (e.g., 60-day delinquency), exclude the most recent 60 days from training/validation labels so immature negatives are not mislabeled as `0`.
- **Intervention Confounding:** If historical high-risk records received an intervention that prevented the bad outcome, naive labels conflate *naturally safe* records with *saved* records. Record the historical action flag and evaluate either on an un-intervened control holdout or hand off to `experimental-design-and-causal-inference`.
- **Selective Labeling (Reject Inference):** In lending, moderation, or fraud blocking, rejected applications never produce outcome labels. Plan a small, bounded random exploration/audit slice (e.g., 1–5% controlled approval or manual review) to monitor drift and bias.

---

## 3. The 5-Rung Baseline Ladder

Build and log rungs **strictly in order**. Never skip Level 0 or Level 1, and never promote to a higher rung without beating the best lower rung on the **business-aligned validation metric**.

| Rung | Name | Concrete Examples | What It Proves | Typical Build Time |
|---|---|---|---|---|
| **Level 0** | **Domain Heuristic / Business Rule** | Existing production rule; 2–3 threshold SQL query (`days_inactive > 14 AND tickets >= 2`); simple RFM score | Sets the **real operational bar**—if ML cannot beat this, ML adds negative ROI. | 30 min – 2 hrs |
| **Level 1** | **Trivial / Statistical Floor** | `DummyClassifier(strategy="prior")`; `DummyRegressor(strategy="median"|"mean")`; global popularity ranker; seasonal naive forecast ($\hat{y}_t = y_{t-s}$) | Verifies pipeline, split, and metric sanity (catches inverted signs, leakage, or broken scoring). | 15 – 30 min |
| **Level 2** | **Simple Interpretable ML** | `LogisticRegression`, `Ridge`, `HuberRegressor`, `TweedieRegressor`, `QuantileRegressor`, depth-3 `DecisionTree`, or frozen pretrained embedding + linear head (for text/images) | Tests whether linear/low-order signal exists beyond Level 0 rules; exposes immediate leakage via inspecting top weights. | 1 – 4 hrs |
| **Level 3** | **Strong Tabular / Domain ML** | `HistGradientBoostingClassifier/Regressor`, LightGBM/XGBoost/CatBoost, ETS/SARIMA/Prophet-free statistical TS, LambdaMART | Captures nonlinear feature interactions and high-order patterns once Level 2 proves signal exists. | 0.5 – 3 days |
| **Level 4** | **Deep Learning / Fine-Tuned LLM** | PyTorch neural nets, LoRA/QLoRA fine-tuned models, hybrid RAG + reranker | Justified **only** for unstructured/multimodal complexity when Levels 0–3 plateau far below business ceiling. | Days – Weeks |

---

## 4. Quantitative Promotion Criteria (When to Escalate vs. Stop)

Promote from Rung $k$ to Rung $k+1$ **only if all four gates pass**:

1. **Statistical Reliability:** Paired bootstrap 95% CI on validation lift $\Delta M = M_{k+1} - M_k$ excludes zero across temporal/group folds (not a single lucky split).
2. **Economic Materiality:** Annualized incremental net business value exceeds the Minimum Viable Lift (MVL) needed to cover added compute, engineering, monitoring, and on-call maintenance (typically $\ge 2\times$–$3\times$ annualized lifecycle cost, or a stakeholder-agreed floor such as $+\$50\text{k/yr}$ or $+2\%$ relative KPI lift).
3. **Operational Compliance:** Meets p99 latency, RAM/VRAM budget, explainability/regulatory requirements, and fallback safety constraints.
4. **Leakage & Sanity Clearance:** Top learned weights/feature importances at Level 2 make domain sense (unexpectedly near-perfect AUC $\ge 0.98$ on noisy human behavior is almost always leakage—halt and run `model-validation-and-data-leakage-audit`).

### When to Stop Early and Celebrate
- **Stop at Level 0** if a clean SQL rule captures the business goal within SLA and Level 2 adds negligible lift.
- **Stop at Level 2** if `LogisticRegression` / `Ridge` / `TweedieRegressor` achieves 95%+ of the practical ceiling with sub-millisecond CPU inference, natural interpretability, and low maintenance risk.
- Delivering a verified, boring solution that ships in two days and creates real value beats a brittle, over-engineered model that never leaves a notebook.
