# Skill Coverage Matrix

Complete inventory of the 29 skills in `science-engineering-skills`, their directory paths, primary scope, explicit out-of-scope boundaries, handoff targets, and bundled assets.

---

## Category A: Data Science and Statistical Analysis (`data-science/`)

| # | Skill Name | Primary Scope | Out of Scope (Hand Off To) | Bundled Resources |
|---|---|---|---|---|
| 1 | `data-profiling-and-eda` | Structural profiling, missingness patterns, duplicates, outliers, distributions, correlations, cardinality, EDA visuals & facts-vs-hypotheses reports (pandas/Polars/NumPy). | Formal schema enforcement (`data-quality-and-validation`), hypothesis tests (`statistical-analysis`). | `references/`, `examples/`, `scripts/profile_dataset.py`, `evals/` |
| 2 | `statistical-analysis` | Distributions, estimation, CIs, parametric/non-parametric tests, effect sizes, power, multiple-testing corrections, regression, Bayesian reasoning, bootstrap/permutation (SciPy/statsmodels). | Experimental randomization & causal identification (`experimental-design-and-causal-inference`). | `references/`, `examples/`, `evals/` |
| 3 | `experimental-design-and-causal-inference` | A/B test design, power/MDE, SRM checks, confounding, selection bias, DAGs, potential outcomes, propensity scores, DiD, RDD, IV, sensitivity analysis. | General statistical test execution without causal structure (`statistical-analysis`). | `references/`, `examples/`, `evals/` |
| 4 | `data-quality-and-validation` | Schema contracts, null/type/range/domain/referential checks, distribution shift assertions, freshness SLAs (Pandera, Great Expectations 1.0, dbt, pipeline assertions). | Open-ended exploratory profiling (`data-profiling-and-eda`), pipeline ingestion architecture (`data-pipeline-engineering`). | `references/`, `examples/`, `evals/` |
| 5 | `feature-engineering` | Numeric/categorical/text/datetime/time-series/interaction transforms, missing-value imputation, high-cardinality encoding, feature selection, leak-free train-only fitting. | Split strategy & leakage audit (`model-validation-and-data-leakage-audit`), sklearn Estimator tuning (`scikit-learn-model-development`). | `references/`, `examples/`, `evals/` |
| 6 | `ml-problem-framing-and-baselines` | Business-to-ML framing, task taxonomy, objective/loss selection, non-ML rule/statistical baselines, cost-sensitive decision framing, ML necessity check. | Feature transforms (`feature-engineering`), detailed hyperparameter optimization (`scikit-learn-model-development`, `pytorch-model-development`). | `references/`, `examples/`, `evals/` |
| 7 | `model-validation-and-data-leakage-audit` | Split strategies (random/stratified/group/temporal), nested CV, in-CV preprocessing, systematic target/temporal/entity/duplicate/feature/test leakage audits. | Metric selection & threshold tuning (`model-evaluation-and-threshold-optimization`). | `references/`, `examples/`, `scripts/audit_splits.py`, `evals/` |
| 8 | `model-evaluation-and-threshold-optimization` | Classification, regression, clustering & ranking metrics, confusion matrices, probability calibration, threshold optimization, cost-sensitive evaluation. | Root-cause error investigation & SHAP (`model-error-analysis-and-interpretability`), split audits (`model-validation-and-data-leakage-audit`). | `references/`, `examples/`, `evals/` |
| 9 | `model-error-analysis-and-interpretability` | FP/FN auditing, error segmentation/clustering, residual diagnostics, bias-variance, permutation importance, SHAP, PDP/ICE, subgroup performance & fairness. | Threshold optimization (`model-evaluation-and-threshold-optimization`), neural gradient debugging (`neural-network-training-and-debugging`). | `references/`, `examples/`, `evals/` |
| 10 | `time-series-analysis-and-forecasting` | Stationarity, decomposition, ACF/PACF, differencing, ARIMA/SARIMA, exponential smoothing, naive baselines, rolling/expanding-origin CV, forecast metrics, uncertainty intervals. | General non-temporal tabular CV (`model-validation-and-data-leakage-audit`), deep learning training loops (`pytorch-model-development`). | `references/`, `examples/`, `evals/` |

---

## Category B: Data and Python Engineering (`data-engineering/`)

| # | Skill Name | Primary Scope | Out of Scope (Hand Off To) | Bundled Resources |
|---|---|---|---|---|
| 11 | `python-data-science-engineering` | Modern Python packaging, type hints, dataclasses, Pydantic v2, venv/uv/deps, NumPy vectorization, pandas/Polars performance, memory efficiency, async, logging, config, notebook-to-package refactoring. | Unit/property test design & CPU/memory profiling (`python-testing-and-performance-profiling`). | `references/`, `examples/`, `evals/` |
| 12 | `sql-engineering-and-query-optimization` | Joins, CTEs, window functions, aggregations, indexing, `EXPLAIN`/`EXPLAIN ANALYZE`, transactions, analytical SQL, PostgreSQL & SQLite dialect awareness. | Warehouse dimensional modeling (`data-modeling-and-warehousing`). | `references/`, `examples/`, `evals/` |
| 13 | `data-pipeline-engineering` | ETL/ELT, batch, incremental, CDC, streaming, API/file ingestion, idempotency, retries, backfills, schema evolution, lineage, partitioning, fault tolerance. | Scheduler/DAG platform setup (`pipeline-orchestration-and-observability`), schema assertions (`data-quality-and-validation`). | `references/`, `examples/`, `evals/` |
| 14 | `data-modeling-and-warehousing` | Relational normalization, dimensional modeling, star/snowflake schemas, facts/dimensions, SCD Types 1–6, data marts, OLTP vs. OLAP, lakehouse, partitioning/clustering. | Query-level execution plan tuning (`sql-engineering-and-query-optimization`). | `references/`, `examples/`, `evals/` |
| 15 | `pipeline-orchestration-and-observability` | Airflow (2.10/3.x), Prefect 3, Dagster 1.x semantics, DAG dependencies, schedules, retries, state, logging, alerting, freshness SLAs, recovery, backfills. | Core ingestion idempotency/CDC logic (`data-pipeline-engineering`). | `references/`, `examples/`, `evals/` |
| 16 | `python-testing-and-performance-profiling` | pytest fixtures/mocking/parametrization, Hypothesis property-based testing, data & ML pipeline tests, benchmarking, cProfile, memory/line profiling, performance regression tests. | General package architecture (`python-data-science-engineering`). | `references/`, `examples/`, `evals/` |

---

## Category C: Machine Learning and Deep Learning Engineering (`machine-learning/`)

| # | Skill Name | Primary Scope | Out of Scope (Hand Off To) | Bundled Resources |
|---|---|---|---|---|
| 17 | `scikit-learn-model-development` | Estimator/Transformer APIs, `Pipeline`, `ColumnTransformer`, model selection, CV, Grid/RandomizedSearchCV, ensembles, persistence, tabular ML workflows. | Deep learning (`pytorch-model-development`), deep leakage audit (`model-validation-and-data-leakage-audit`). | `references/`, `examples/`, `evals/` |
| 18 | `pytorch-model-development` | Tensors, autograd, `nn.Module`, `Dataset`/`DataLoader`, losses, optimizers, schedulers, train/val loops, checkpointing (`weights_only=True`), device management, AMP, `inference_mode`. | Optimization failure diagnosis (`neural-network-training-and-debugging`), memory budgeting (`hardware-aware-ml-training-and-inference`). | `references/`, `examples/`, `evals/` |
| 19 | `neural-network-training-and-debugging` | Initialization, gradient flow (vanishing/exploding), activations, losses, regularization (dropout, weight decay, BatchNorm/LayerNorm), LR schedules, clipping, over/underfitting diagnostics. | Boilerplate PyTorch engineering (`pytorch-model-development`), hardware OOM/throughput optimization (`hardware-aware-ml-training-and-inference`). | `references/`, `examples/`, `evals/` |
| 20 | `transfer-learning-and-fine-tuning` | Feature extraction, frozen/partial/full fine-tuning, backbone selection, domain adaptation, layer-wise LRs, LoRA, QLoRA, SFT dataset prep & evaluation. | Post-training GGUF/llama.cpp serving (`local-llm-inference-optimization`), general PyTorch loop setup (`pytorch-model-development`). | `references/`, `examples/`, `evals/` |
| 21 | `hardware-aware-ml-training-and-inference` | CPU vs. GPU feasibility, RAM/VRAM budgets (weights/optimizer/grads/activations), batching, grad accumulation, AMP, quantization, pruning, distillation, ONNX, CPU/GPU profiling. | GGUF / `llama.cpp` KV-cache & local LLM serving (`local-llm-inference-optimization`). | `references/`, `examples/`, `scripts/estimate_memory.py`, `evals/` |

---

## Category D: MLOps and Production ML (`mlops/`)

| # | Skill Name | Primary Scope | Out of Scope (Hand Off To) | Bundled Resources |
|---|---|---|---|---|
| 22 | `experiment-tracking-and-reproducibility` | Seeds, data/code/config versioning, MLflow (2.x/3.x), W&B, DVC, model registries, artifact lineage, repeatability vs. reproducibility vs. bitwise determinism. | Serving APIs & production drift monitoring (`model-serving-and-monitoring`). | `references/`, `examples/`, `evals/` |
| 23 | `model-serving-and-monitoring` | Model serialization, FastAPI REST APIs, batch vs. online inference, versioning, Docker, latency/throughput/health checks, data/concept drift, degradation alerts, rollbacks. | Experiment tracking & training lineage (`experiment-tracking-and-reproducibility`). | `references/`, `examples/`, `evals/` |

---

## Category E: Generative AI and AI Engineering (`ai-engineering/`)

| # | Skill Name | Primary Scope | Out of Scope (Hand Off To) | Bundled Resources |
|---|---|---|---|---|
| 24 | `rag-and-retrieval-engineering` | Document ingestion, parsing, chunking, metadata, embeddings, sparse/dense/hybrid retrieval, query rewriting, filtering, vector stores, grounded context & citations. | Retrieval benchmark scoring & cross-encoder reranking (`retrieval-evaluation-and-reranking`), end-to-end LLM eval (`llm-evaluation-and-benchmarking`). | `references/`, `examples/`, `evals/` |
| 25 | `retrieval-evaluation-and-reranking` | Retrieval benchmarks, ground-truth qrels, Recall@K, Precision@K, MRR, NDCG, MAP, Hit Rate, RRF, bi-encoders vs. cross-encoders, pairwise/listwise reranking, retrieval ablations. | End-to-end generation faithfulness/hallucination eval (`llm-evaluation-and-benchmarking`), chunking/ingestion (`rag-and-retrieval-engineering`). | `references/`, `examples/`, `scripts/eval_retrieval.py`, `evals/` |
| 26 | `llm-application-and-agent-engineering` | LLM APIs, structured outputs, tool calling, agent state/memory, planning, error recovery, human-in-the-loop, MCP integrations, LangGraph & framework-free patterns. | Retrieval indexing (`rag-and-retrieval-engineering`), local GGUF inference tuning (`local-llm-inference-optimization`). | `references/`, `examples/`, `evals/` |
| 27 | `llm-evaluation-and-benchmarking` | Golden datasets, human & automated eval, LLM-as-a-judge bias controls, faithfulness, relevance, correctness, hallucination, tool/schema accuracy, latency/tokens/cost, variance & ablations. | Retrieval-only IR metrics (`retrieval-evaluation-and-reranking`), classic ML metrics (`model-evaluation-and-threshold-optimization`). | `references/`, `examples/`, `evals/` |
| 28 | `local-llm-inference-optimization` | GGUF, `llama.cpp`/`llama-server`, K/IQ quantization, context length, KV cache memory, CPU inference, GPU offloading, batching, prefill vs. decode speed, RAM/VRAM estimation, benchmarking. | LoRA/QLoRA fine-tuning (`transfer-learning-and-fine-tuning`), non-LLM PyTorch/ONNX optimization (`hardware-aware-ml-training-and-inference`). | `references/`, `examples/`, `scripts/estimate_gguf_memory.py`, `evals/` |

---

## Category F: Cross-Cutting Critical Evaluation (`critical-review/`)

| # | Skill Name | Primary Scope | Out of Scope (Hand Off To) | Bundled Resources |
|---|---|---|---|---|
| 29 | `scientific-methodology-reviewer` | Independent audit of problem framing, data support, assumptions, leakage, experimental design, baselines, metrics, statistical uncertainty, benchmark fairness, reproducibility, and limitations. | Implementing fixes directly (hand findings back to the relevant domain skill). | `references/`, `examples/`, `evals/` |
