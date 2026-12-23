# Methodology Audit Rubric & Domain Red-Flag Catalog

Use this reference alongside `SKILL.md` to execute the 12-point audit systematically, calibrate finding severities without inflation or rubber-stamping, and spot subtle domain-specific methodological defects.

---

## 1. Complete 12-Point Systematic Audit Checklist

| # | Dimension | Key Audit Questions | Required Evidence | Pass Criteria | Typical Defect & Severity | Handoff Skill |
|---|---|---|---|---|---|---|
| **1** | **Problem Formulation & ML Necessity** | Is the target aligned with the real decision? Was a non-ML rule or simpler formulation considered? Does prediction time match feature availability? | Problem spec, target definition, decision action, latency/cost SLA. | Target directly maps to intervention; ML beats a simple deterministic heuristic by a meaningful margin. | Optimizing proxy target divorced from business cost (**BLOCKER**); deploying complex ML without checking simple rules (**MAJOR**). | `ml-problem-framing-and-baselines` |
| **2** | **Data Provenance, Coverage & Quality Support** | Does the sample represent the deployment population? Are missingness (MAR/MNAR), survivorship, right-censoring, label delay, and duplicates handled? | Schema profile, date/cohort coverage, missingness & duplicate logs, label maturity cutoff. | Cohort boundaries match claims; immature/censored outcomes excluded or modeled explicitly; duplicates resolved before split. | Survivorship or label-maturity bias skewing rates (**BLOCKER**); undocumented selection bias or unhandled duplicate records (**MAJOR**). | `data-profiling-and-eda`, `data-quality-and-validation` |
| **3** | **Statistical & Domain Assumptions Verified** | Were method preconditions actually tested (independence, clustering, stationarity, overlap/positivity, parallel trends, homoscedasticity, exchangeability)? | Diagnostic tests, residual/ACF plots, propensity overlap histograms, pre-trend checks. | Preconditions verified or robust/non-parametric/clustered alternatives used when violated. | Interpreting observational model with severe positivity violation or broken parallel trends as causal (**BLOCKER**); ignoring clustered SEs (**MAJOR**). | `statistical-analysis`, `experimental-design-and-causal-inference`, `time-series-analysis-and-forecasting` |
| **4** | **Data Leakage & Split Integrity** | Does the split match the data-generating process (group/time/strata)? Are all scalers, encoders, imputers, resamplers, and feature selectors fit strictly on train folds? Is the test set single-touch? | Split code, entity/time overlap checks, `Pipeline`/`ColumnTransformer` code, feature timestamp audit. | Zero entity/duplicate overlap; strict temporal order plus purge gap for forward horizons; fold-scoped preprocessing; untouched lockbox test set. | Any target/temporal/entity/preprocessing leakage or test-set tuning (**BLOCKER**). | `model-validation-and-data-leakage-audit`, `feature-engineering` |
| **5** | **Experimental Design Rigor** | For A/B or controlled experiments: was randomization verified (SRM), power/MDE pre-computed, peeking controlled, and multiple testing corrected? | Assignment counts, SRM $\chi^2$ p-value, power calc, experiment log, correction method. | SRM $p \ge 0.001$; fixed horizon or valid sequential boundary; Holm/BH applied to multi-arm/subgroup tests; identical eligibility across arms. | SRM ($p < 0.001$) or broken randomization (**BLOCKER**); unadjusted peeking or p-hacked subgroups (**BLOCKER** if driving conclusion, else **MAJOR**). | `experimental-design-and-causal-inference`, `statistical-analysis` |
| **6** | **Baseline Validity** | Is the proposed system compared against a strong, properly tuned naive/heuristic/linear/BM25 baseline? | Baseline definition, tuning config, identical split evaluation results. | Realistic non-ML/simple baseline AND well-tuned linear/classic baseline evaluated under identical splits. | Missing meaningful baseline or intentionally handicapped baseline (e.g., unconverged default model) (**MAJOR**). | `ml-problem-framing-and-baselines`, `retrieval-evaluation-and-reranking` |
| **7** | **Metric & Threshold Validity** | Do metrics fit prevalence and asymmetric error costs? Are probabilities calibrated before cost thresholding? Was the threshold selected strictly on validation folds? | Metric rationale, cost matrix, calibration curve/Brier/ECE, threshold selection code. | Cost/prevalence-aligned primary metric; calibrated probabilities when thresholded on cost; threshold locked on validation before test evaluation. | Threshold tuned on test set or fatal target-metric mismatch (**BLOCKER**); uncalibrated scores with cost thresholds or accuracy on imbalanced target (**MAJOR**). | `model-evaluation-and-threshold-optimization` |
| **8** | **Uncertainty & Practical Significance** | Are point estimates accompanied by CIs, fold/seed variance, and paired comparisons? Is effect size practically meaningful, not just $p < 0.05$? | Bootstrap/analytical CIs, per-fold or multi-seed std, paired test results, business effect magnitude. | Uncertainty intervals reported; candidate improvement exceeds noise and meets practical/MDE threshold. | Claiming superiority from overlapping CIs or single-seed point difference without uncertainty (**MAJOR**); conflating trivial statistical significance with ROI (**MAJOR**). | `statistical-analysis`, `model-evaluation-and-threshold-optimization` |
| **9** | **Benchmark & Ablation Fairness** | Were compared methods given equal splits, data access, tuning/compute budgets, prompt/context lengths, and retrieval setups? Are ablations single-variable? Are LLM judges calibrated? | Experiment matrix, budget logs, ablation table, judge agreement metrics. | Controlled ceteris paribus comparisons; single-variable ablations; human-validated, position-debiased LLM judge. | Test-set contamination or leaked benchmark answers (**BLOCKER**); unfair budgets, confounded multi-variable ablations, or uncalibrated self-family judge (**MAJOR**). | `llm-evaluation-and-benchmarking`, `retrieval-evaluation-and-reranking`, `scikit-learn-model-development` |
| **10** | **Inference-to-Evidence Alignment** | Do headline claims stay strictly within what the evidence proves? | Written executive summary / conclusions mapped against actual tables and diagnostics. | Correlation never stated as causation; offline lift separated from production ROI; exploratory findings labeled exploratory. | Observational correlation presented as causal proof or fabricated/unsupported primary claims (**BLOCKER**); overclaiming external validity (**MAJOR**). | `experimental-design-and-causal-inference`, `scientific-methodology-reviewer` |
| **11** | **Reproducibility & Verifiability** | Are versions pinned, seeds fixed, data/split hashes logged, and key metrics tied to executable runs? | Lockfile, git SHA, seed config, data hash, executed command outputs. | Independent re-run possible from versioned code, data, and config; non-determinism (GPU/API) documented. | Primary numbers cannot be reproduced or traced to any run (**BLOCKER**); missing lockfile/seed/hash on otherwise valid code (**MINOR**). | `experiment-tracking-and-reproducibility` |
| **12** | **Limitations, Risks & Ethics Disclosure** | Are failure modes, subgroup/fairness disparities, drift risks, and hardware/latency/cost constraints explicitly reported? | Subgroup error table, drift/monitoring plan, latency/RAM/VRAM profiling, limitation section. | Transparent failure modes, subgroup checks for human-impacting models, realistic serving resource budget. | Severe unaddressed subgroup harm invalidating safety claim (**BLOCKER**); missing subgroup audit or unrealistic hardware claims (**MAJOR**); minor disclosure omission (**MINOR**). | `model-error-analysis-and-interpretability`, `hardware-aware-ml-training-and-inference`, `model-serving-and-monitoring` |

---

## 2. Severity Calibration & Anti-Nitpick Decision Matrix

Use these boundary rules to prevent both **rubber-stamping** and **severity inflation**:

| Scenario | Correct Severity | Why |
|---|---|---|
| `StandardScaler` fit on full dataset before 5-fold CV, boosting AUC artificially | **BLOCKER** | Directly leaks validation/test distribution into training; invalidates reported metrics. |
| Missing `uv.lock` patch pin on a clean, leak-free pipeline with explicit major versions and logged outputs | **MINOR** | Does not invalidate conclusions; improves long-term reproducibility. |
| A/B test shows 52.1% / 47.9% split on $N=100{,}000$ ($p < 10^{-30}$) with 50/50 target | **BLOCKER** | Severe SRM proves broken assignment/logging; treatment effect estimate is untrustworthy. |
| Author used `HistGradientBoostingClassifier` instead of XGBoost when HGB beat tuned logistic regression with tight CIs | **NO FINDING** | Pure library preference; do not manufacture an objection. |
| Subgroup table shows 18 percentage points lower recall on a protected or critical demographic segment with no mitigation | **MAJOR** (or **BLOCKER** if safety/fairness claim is central) | Materially undermines deployment validity and responsible engineering standards. |
| RAG report changed chunk size, reranker, AND LLM simultaneously and credited the LLM for "+12% score" | **MAJOR** | Confounded ablation prevents attributing the gain to the LLM; retrieval and generation are conflated. |
| Paper/report explicitly acknowledges a 2-hospital geographic limitation and restricts its claim to urban pilot deployment | **NO FINDING** | Properly scoped claim with transparent limitation—credit under **Verified Strengths**. |
| Raw prediction outputs or split scripts were not provided; only a summary slide deck exists | **Unverified** -> **BLOCKED** for production gate (or **APPROVED WITH RESERVATIONS** for preliminary discussion only) | Never certify uninspected evidence; mark exact missing artifacts under Unverified Items. |

**Intellectual Honesty Check Before Issuing Any Finding:**
1. *If the author fixed ONLY this item, could the headline conclusion or deployment decision plausibly change?*
   - **Yes, likely flips or invalidates the claim** -> `BLOCKER`
   - **Yes, materially shifts confidence, operating cost, or risk** -> `MAJOR`
   - **No, but meaningfully improves clarity/auditability** -> `MINOR`
   - **No, purely stylistic or hypothetical** -> **DELETE FINDING**

---

## 3. Domain-Specific Methodological Red Flags

### A. Tabular Machine Learning
- **Global Preprocessing / Resampling Leakage:** `StandardScaler`, `SimpleImputer`, `TargetEncoder`, PCA, feature selection, or SMOTE/undersampling applied *before* `train_test_split` or outside CV folds.
- **Post-Outcome & Target-Proxy Features:** Features populated after the prediction timestamp (e.g., `days_since_cancellation_request`, `final_settlement_amount`, `discharge_diagnosis_code` when predicting admission-time risk).
- **Entity / Group Leakage:** Random row-level splitting when entities (users, patients, accounts, merchants) appear multiple times across rows.
- **Imbalanced Metric Illusion:** Reporting 96% accuracy on a 4% positive class without PR-AUC, recall@precision, or cost-weighted net benefit.
- **Uncalibrated Thresholding:** Applying a theoretical Bayes cost threshold ($p^* = c_{FP}/(c_{FP}+c_{FN})$) to uncalibrated GBDT/SVM/NN scores without checking reliability curves, Brier score, or ECE.
- **Strawman Baselines:** Comparing a 200-trial Optuna-tuned GBDT against an unscaled, unconverged default `LogisticRegression(max_iter=100)` or skipping a simple business-rule baseline.
- **Test-Set Contamination:** Selecting hyperparameters, top-$k$ features, ensemble weights, or classification thresholds using test-set performance.

### B. Causal Inference & Statistical Analysis
- **Sample Ratio Mismatch (SRM):** Observed treatment/control traffic deviates from planned allocation ($\chi^2$ $p < 0.001$) due to bot filtering, redirect latency, trigger bugs, or post-assignment attrition.
- **Optional Stopping / Peeking:** Stopping an A/B test as soon as $p < 0.05$ without group-sequential alpha spending (e.g., O'Brien-Fleming) or always-valid sequential testing.
- **Subgroup P-Hacking:** Slicing by 10–30 segments and highlighting the one slice with $p = 0.03$ without Holm/BH multiplicity adjustment or pre-registration.
- **Collider & Post-Treatment Bias:** Controlling for a variable caused by both treatment and outcome (collider) or on the causal path (mediator), inducing spurious bias.
- **Positivity / Overlap Violation:** Estimating ATE via propensity weighting or regression extrapolation when treated and control propensity distributions barely overlap (extreme inverse probability weights).
- **Broken DiD Pre-Trends:** Claiming causal impact from Difference-in-Differences while pre-treatment trajectories diverge or an anticipatory shock occurred before rollout.
- **Unit-of-Analysis Mismatch:** Randomizing by user/cluster/store while running row-level event tests without cluster-robust standard errors or cluster aggregation (massively inflating false positives).
- **Statistical vs. Practical Conflation:** Celebrating $p = 0.0002$ on $N = 2\text{M}$ rows when the +0.04% lift fails to pay for engineering or incentive costs.

### C. Time-Series Forecasting
- **Random K-Fold on Temporal Data:** Shuffling timestamps across folds allows future observations to predict the past.
- **Overlapping Forward-Horizon Leakage:** Predicting $h$-step forward cumulative outcomes (e.g., 30-day forward return or 14-day demand) without purging training rows whose label window overlaps the validation start date ($\text{train\_label\_end} < \text{val\_start}$).
- **Missing Seasonal-Naive Baseline:** Claiming an ML/neural forecaster is strong without beating naive ($y_{t-1}$) and seasonal-naive ($y_{t-m}$) baselines using MASE or relative RMSE/MAE.
- **Unshifted Lags & Future Exogenous Covariates:** Computing rolling means including $t$ to predict $t$, or feeding realized future weather/promo/price values into historical backtests when only noisy forecasts exist at inference time.
- **Horizon Mismatch:** Reporting 1-step-ahead accuracy via teacher forcing when production requires 14-day recursive or direct multi-horizon forecasts.
- **Ignored Structural Breaks & Residual Autocorrelation:** Reporting a single aggregate backtest average across regime shifts without per-origin error decay or Ljung-Box residual checks.

### D. Deep Learning & Fine-Tuning
- **Unjustified Architectural Complexity:** Using deep networks on small/medium structured tabular data without proving a meaningful gain over tuned GBDTs and linear models.
- **Augmentation Before Split:** Generating rotated/cropped/paraphrased copies of samples prior to splitting so near-duplicates span train and test sets.
- **Checkpoint Cherry-Picking on Test:** Selecting the best epoch or hyperparameter run by monitoring test loss/accuracy rather than a dedicated validation split.
- **Single-Seed Reporting:** Claiming +0.6% accuracy over a baseline from one random seed when seed-to-seed standard deviation is $\pm 0.8\%$.
- **Unrealistic Resource / Serving Claims:** Reporting offline FP32 accuracy while planning 4-bit quantized deployment without evaluating post-quantization degradation, or ignoring KV-cache/activation VRAM and p95 latency budgets.
- **Unsafe / Non-Reproducible Checkpointing:** Omitting `weights_only=True` on untrusted checkpoints, failing to log deterministic flags/GPU hardware, or misreporting wall-clock speedups from un-synchronized CUDA timers.

### E. RAG, Retrieval & LLM Evaluation
- **Conflating Retrieval and Generation:** Evaluating only end-to-end answer correctness without separately reporting retrieval metrics (`Recall@K`, `MRR`, `NDCG@K`)—masking whether failures stem from missing passages or hallucinating generators.
- **Confounded Multi-Factor Ablations:** Changing chunking, embedding model, `top_k`, reranker, prompt template, and generator LLM in one step, then attributing the gain to a single component.
- **Uncalibrated Self-Family LLM-as-a-Judge:** Using GPT/Claude/Gemini to score outputs from its own model family without checking human-judge agreement (Cohen's $\kappa$, Krippendorff's $\alpha$, precision/recall) or controlling self-preference bias.
- **Position & Verbosity Bias in Pairwise Judging:** Presenting Candidate A always first without A/B position swapping, or allowing longer, fluffier answers to score higher without length-controlled rubrics.
- **Benchmark Contamination & Data Leakage:** Evaluating on public benchmarks likely seen in pretraining, or using the same synthetic queries used to tune prompts/chunking as the final test set.
- **Missing Grounded Abstention & ACL Checks:** Failing to test unanswerable queries (measuring refusal/hallucination rate) or ignoring document access-control filters when comparing retrieval recall.
- **Variance Blindness:** Running a single pass at `temperature > 0` on 25 queries and declaring a +4% winner without bootstrap CIs or multi-run variance.

---

## 4. Defect-to-Skill Handoff Routing Map

| Audited Defect Class | Primary Handoff Skill |
|---|---|
| Weak problem framing, missing heuristic/simple baseline | `ml-problem-framing-and-baselines` |
| Data gaps, duplicates, censoring, schema violations | `data-profiling-and-eda`, `data-quality-and-validation` |
| Feature lookahead, post-outcome features, leaky encodings | `feature-engineering` |
| Entity/temporal/preprocessing leakage, test lockbox violation | `model-validation-and-data-leakage-audit` |
| Metric mismatch, poor calibration, test-set threshold tuning | `model-evaluation-and-threshold-optimization` |
| Subgroup disparities, error slices, unexplained residuals | `model-error-analysis-and-interpretability` |
| Missing CIs, uncorrected multiple testing, wrong hypothesis test | `statistical-analysis` |
| SRM, peeking, confounding, collider/positivity/DiD failures | `experimental-design-and-causal-inference` |
| Temporal split flaws, unshifted lags, missing seasonal naive | `time-series-analysis-and-forecasting` |
| Unfair sklearn tuning, leaky non-Pipeline workflows | `scikit-learn-model-development` |
| Training instability, unfair DL ablations, checkpoint leaks | `pytorch-model-development`, `neural-network-training-and-debugging` |
| Retrieval/generation conflation, missing Recall@K/NDCG/BM25 | `retrieval-evaluation-and-reranking` |
| Biased/uncalibrated LLM judge, benchmark variance, prompt parity | `llm-evaluation-and-benchmarking` |
| Unreproducible runs, missing seeds/lockfiles/lineage | `experiment-tracking-and-reproducibility` |
| Unrealistic VRAM/RAM/latency or quantized serving claims | `hardware-aware-ml-training-and-inference`, `local-llm-inference-optimization` |
