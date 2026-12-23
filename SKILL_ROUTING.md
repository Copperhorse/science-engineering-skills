# Skill Routing & Cross-Skill Coordination Guide

This guide tells coding agents **which skills to activate, in what order, when to hand off, and when NOT to load extra skills**. Context budgets—especially on smaller local LLMs—are finite; load only the skills required for the active stage of work.

---

## 1. Core Routing Principles

1. **Progressive Activation:** Activate 1–3 skills for the current phase rather than loading an entire workflow upfront. Load the next skill at the handoff boundary.
2. **Never Activate All 29 Skills:** A typical end-to-end project uses 4–8 skills sequentially across phases, rarely more than 2–3 simultaneously.
3. **Standalone First:** Many tasks require only a single skill (e.g., debugging a slow PostgreSQL query -> `sql-engineering-and-query-optimization` only).
4. **Always Gate Major Claims:** Activate `scientific-methodology-reviewer` before finalizing model comparisons, causal claims, production promotion decisions, or published benchmarks.
5. **Respect Shared Principles:** Every workflow inherits `AGENT_PRINCIPLES.md` (minimalism, rigor, leakage prevention, resource awareness).

---

## 2. Standard Multi-Skill Workflows

### Workflow A: Tabular Machine Learning Project
1. `data-profiling-and-eda` — Inspect schema, missingness, distributions, anomalies, and target structure.
2. `data-quality-and-validation` — Lock schema contracts, null/range constraints, and deduplication rules.
3. `ml-problem-framing-and-baselines` — Define business objective, loss, non-ML heuristic baseline, and simple ML baseline.
4. `feature-engineering` — Design leak-free transformations, encodings, and domain features.
5. `model-validation-and-data-leakage-audit` — Choose split strategy (stratified/group/temporal) and audit for leakage.
6. `scikit-learn-model-development` — Build reproducible `Pipeline`/`ColumnTransformer` workflows and tune models.
7. `model-evaluation-and-threshold-optimization` — Select metrics, calibrate probabilities, and optimize decision thresholds on validation data.
8. `model-error-analysis-and-interpretability` — Diagnose false positives/negatives, residuals, subgroup gaps, and feature attributions.
9. `scientific-methodology-reviewer` — Audit assumptions, baseline fairness, statistical uncertainty, and test-set integrity.

### Workflow B: Deep Learning Project
1. `data-profiling-and-eda` -> `data-quality-and-validation` (data audit & integrity).
2. `ml-problem-framing-and-baselines` (confirm DL is justified over tabular/linear/pretrained baselines).
3. `hardware-aware-ml-training-and-inference` (budget VRAM/RAM, precision, batch size, CPU vs. GPU feasibility).
4. `pytorch-model-development` (or `transfer-learning-and-fine-tuning` when adapting a pretrained backbone).
5. `neural-network-training-and-debugging` (diagnose convergence, gradients, regularization, instability).
6. `experiment-tracking-and-reproducibility` (seeds, checkpoints, configs, MLflow/W&B tracking).
7. `model-evaluation-and-threshold-optimization` & `model-error-analysis-and-interpretability`.
8. `scientific-methodology-reviewer`.

### Workflow C: RAG & Information Retrieval System
1. `data-pipeline-engineering` — Ingest, parse, deduplicate, and incrementally refresh source documents.
2. `rag-and-retrieval-engineering` — Design chunking, metadata schemas, sparse/dense/hybrid indexing, and grounded context assembly.
3. `retrieval-evaluation-and-reranking` — Build golden retrieval sets, measure Recall@K/MRR/NDCG, tune RRF and cross-encoder reranking.
4. `llm-application-and-agent-engineering` — Wire structured generation, citations, tool calling, or multi-step orchestration.
5. `llm-evaluation-and-benchmarking` — Evaluate faithfulness, correctness, hallucination rate, latency, and cost end-to-end.
6. `local-llm-inference-optimization` *(only if self-hosting local LLMs / GGUF / llama.cpp)*.
7. `scientific-methodology-reviewer` — Audit retrieval-vs-generation attribution, judge bias, and benchmark fairness.

### Workflow D: Production ML Pipeline & Deployment
1. `data-quality-and-validation` + `data-pipeline-engineering` (idempotent, validated ingestion & feature generation).
2. `data-modeling-and-warehousing` *(if analytical tables / star schemas / lakehouse tables are needed)*.
3. `pipeline-orchestration-and-observability` (DAG scheduling, retries, SLA/freshness alerts, backfills).
4. `python-data-science-engineering` + `python-testing-and-performance-profiling` (package code, type safety, pytest, profiling).
5. `model-validation-and-data-leakage-audit` + relevant model-development skill (`scikit-learn-model-development` or `pytorch-model-development`).
6. `experiment-tracking-and-reproducibility` (model registry, lineage, dataset/code versions).
7. `model-serving-and-monitoring` (serialization, FastAPI/batch serving, Docker, drift & degradation monitoring, rollbacks).

### Workflow E: Time-Series Forecasting System
1. `data-profiling-and-eda` (gaps, irregular timestamps, calendar anomalies, structural breaks).
2. `data-quality-and-validation` (timestamp monotonicity, timezone consistency, missing-interval rules).
3. `ml-problem-framing-and-baselines` (horizon, granularity, loss function, seasonal naive baseline).
4. `time-series-analysis-and-forecasting` (stationarity, decomposition, ETS/SARIMA/ML lag features, rolling-origin CV, prediction intervals).
5. `model-validation-and-data-leakage-audit` (strict temporal leakage & exogenous feature availability audit).
6. `model-error-analysis-and-interpretability` (residual autocorrelation, regime errors, horizon decay).
7. `scientific-methodology-reviewer`.

### Workflow F: Statistical Inference & Experimentation (A/B Testing / Causal)
1. `data-profiling-and-eda` (unit of analysis, heavy tails, missingness, SRM checks).
2. `data-quality-and-validation` (logging integrity, assignment deduplication, eligibility rules).
3. `experimental-design-and-causal-inference` (power analysis, randomization check, DAGs, observational identification).
4. `statistical-analysis` (parametric/non-parametric tests, CIs, effect sizes, multiple-testing corrections, bootstrap).
5. `scientific-methodology-reviewer` (validate causal claims, confounders, practical significance).

### Workflow G: Local LLM Deployment on Constrained Hardware
1. `hardware-aware-ml-training-and-inference` *(general RAM/VRAM/ONNX/quantization fundamentals, if mixed ML + LLM)*.
2. `local-llm-inference-optimization` (GGUF selection, K/IQ quants, KV cache sizing, `llama-server`, CPU/offload tuning).
3. `llm-evaluation-and-benchmarking` (measure accuracy drop across quants vs. latency/throughput/RAM).
4. `llm-application-and-agent-engineering` (connect OpenAI-compatible local endpoint with schema validation).

---

## 3. Standalone Activation Guide

Activate **only one skill** when the task is narrowly scoped:

| User Task | Single Skill to Activate |
|---|---|
| Profile a new CSV/Parquet file and summarize anomalies | `data-profiling-and-eda` |
| Run hypothesis tests, CIs, or regression diagnostics | `statistical-analysis` |
| Size an A/B test or evaluate observational causal claim | `experimental-design-and-causal-inference` |
| Add Pandera / Great Expectations / dbt schema tests | `data-quality-and-validation` |
| Refactor notebook scripts into a typed Python package | `python-data-science-engineering` |
| Optimize a slow SQL query using `EXPLAIN ANALYZE` | `sql-engineering-and-query-optimization` |
| Design star schema / SCD Type 2 warehouse tables | `data-modeling-and-warehousing` |
| Add pytest suites, cProfile, or memory profiling | `python-testing-and-performance-profiling` |
| Debug NaN loss or vanishing gradients in a neural net | `neural-network-training-and-debugging` |
| Fine-tune a pretrained model with LoRA / QLoRA | `transfer-learning-and-fine-tuning` |
| Set up MLflow tracking, DVC, and deterministic seeds | `experiment-tracking-and-reproducibility` |
| Wrap a trained model in FastAPI + Docker + drift checks | `model-serving-and-monitoring` |
| Size GGUF quants and tune `llama-server` on CPU/limited VRAM | `local-llm-inference-optimization` |
| Audit an existing analysis/PR/report for methodological flaws | `scientific-methodology-reviewer` |

---

## 4. Skill Overlap & Scope Boundaries

Use these boundaries to prevent redundant activation:

| Overlapping Pair | Boundary & Handoff Rule |
|---|---|
| `data-profiling-and-eda` vs. `data-quality-and-validation` | EDA *discovers* patterns, anomalies, and hypotheses. Quality/Validation *codifies* enforceable contracts, assertions, and automated checks. Hand off once expectations are known. |
| `statistical-analysis` vs. `experimental-design-and-causal-inference` | Statistical Analysis handles estimation, tests, CIs, regression, and resampling. Experimental Design/Causal Inference handles randomization, power/MDE design, DAGs, confounding, and quasi-experiments. Use both only when designing/analyzing a causal study. |
| `feature-engineering` vs. `scikit-learn-model-development` | Feature Engineering decides *what* representations to create and why (and prevents leakage). Scikit-learn Development handles Estimator APIs, `ColumnTransformer`, CV tuning, and model persistence. |
| `model-validation-and-data-leakage-audit` vs. `model-evaluation-and-threshold-optimization` | Validation/Leakage ensures splits and CV pipelines are *uncontaminated*. Evaluation/Thresholds chooses *metrics, calibration, and operating points*. |
| `model-evaluation-and-threshold-optimization` vs. `model-error-analysis-and-interpretability` | Evaluation quantifies *how well* a model performs overall and selects thresholds. Error Analysis investigates *where and why* it fails (subgroups, residuals, SHAP). |
| `pytorch-model-development` vs. `neural-network-training-and-debugging` | PyTorch Development builds clean `Dataset`/`DataLoader`/training/checkpointing code. NN Training & Debugging diagnoses optimization, gradient, loss, and regularization failures. |
| `transfer-learning-and-fine-tuning` vs. `local-llm-inference-optimization` | Transfer Learning handles adapting weights (frozen backbones, LoRA/QLoRA, SFT). Local LLM Optimization handles post-training GGUF quantization, KV cache, and serving throughput. |
| `hardware-aware-ml-training-and-inference` vs. `local-llm-inference-optimization` | Hardware-Aware ML covers general PyTorch/ONNX/CPU/GPU training & inference memory budgets. Local LLM Optimization specializes in GGUF, `llama.cpp`, KV cache, and token generation speed. Do not load both unless deploying both classic ML/DL and local LLMs. |
| `rag-and-retrieval-engineering` vs. `retrieval-evaluation-and-reranking` | RAG Engineering builds ingestion, chunking, indexing, and context assembly. Retrieval Eval & Reranking benchmarks retrieval independently (Recall@K/NDCG/MRR) and adds RRF/cross-encoders. |
| `retrieval-evaluation-and-reranking` vs. `llm-evaluation-and-benchmarking` | Retrieval Eval measures *whether the right passages were retrieved*. LLM Eval measures *end-to-end generation* (faithfulness, correctness, tool accuracy, latency, cost). Always evaluate retrieval separately before blaming the LLM. |
| `data-pipeline-engineering` vs. `pipeline-orchestration-and-observability` | Pipeline Engineering designs ingestion semantics (idempotency, CDC, partitioning, backfills). Orchestration & Observability manages scheduling, DAG dependencies, retries, alerts, and freshness SLAs in Airflow/Prefect/Dagster. |
| `sql-engineering-and-query-optimization` vs. `data-modeling-and-warehousing` | SQL Engineering optimizes queries, CTEs, windows, indexes, and plans. Data Modeling designs schemas, normalization, star/snowflake models, and SCDs. |

---

## 5. Anti-Patterns to Avoid

- **Do not load `pytorch-model-development` or `neural-network-training-and-debugging` for standard tabular ML** unless baselines prove neural architectures are warranted.
- **Do not load `llm-application-and-agent-engineering` for classic classification/regression** when a deterministic pipeline or scikit-learn model solves the problem faster and cheaper.
- **Do not load `pipeline-orchestration-and-observability` for one-off exploratory scripts** that do not run on a schedule or require operational SLAs.
- **Do not skip `model-validation-and-data-leakage-audit`** when jumping from `feature-engineering` directly to `model-evaluation-and-threshold-optimization`.
- **Do not treat `scientific-methodology-reviewer` as a replacement for domain skills**—it critiques work produced by domain skills and identifies methodological defects rather than building systems from scratch.
