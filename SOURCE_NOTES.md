# Source Inventory & Version Assumptions

This document tracks the authoritative specifications, official documentation, and version assumptions used while authoring `science-engineering-skills`. All code examples and API guidance are verified against these sources; where runtime versions may vary across user machines, assumptions are stated explicitly.

> **Verification Policy:** No API, function signature, CLI flag, or citation in this library was invented. Where an environment-dependent behavior or evolving pre-release feature could differ by minor version, skills instruct the agent to inspect the local installed version (`python -c "import pkg; print(pkg.__version__)"`) before executing version-sensitive calls.

---

## 1. Agent Skills Standards & Engineering Philosophy

| Resource | URL | Role in Library |
|---|---|---|
| Agent Skills Specification | https://agentskills.io/specification | Frontmatter schema (`name`, `description`, optional `license`, `compatibility`, `metadata`, `allowed-tools`), progressive disclosure, directory layout |
| Anthropic Skills Repository | https://github.com/anthropics/skills | Reference implementations (`skill-creator`, `mcp-builder`, `webapp-testing`, `template/SKILL.md`), `evals/evals.json` format, progressive reference bundling |
| Agent Skills Hub | https://agent-skills-hub.github.io/#/ | Ecosystem conventions and cross-agent portability reference |
| Ponytail Engineering Philosophy | https://github.com/DietrichGebert/ponytail | Minimalism decision ladder ("best code is the code you never wrote", "lazy, not negligent", boring over clever) |

---

## 2. Data Science, Statistics & Tabular Libraries

| Library / Framework | Official Documentation | Baseline Version Assumption | Key API / Deprecation Notes |
|---|---|---|---|
| **NumPy** | https://numpy.org/doc/stable/ | NumPy 2.x (compatible with 1.26+) | Use `np.random.default_rng(seed)` (`Generator` API) rather than legacy `np.random.seed()`. Be aware of NumPy 2.0 scalar promotion changes. |
| **pandas** | https://pandas.pydata.org/docs/ | pandas 2.2 / 2.3+ | Avoid chained assignment (deprecated under Copy-on-Write / pandas 3.0 path). Use `.loc[...]`, explicit dtypes, and Arrow-backed strings/Parquet where helpful. Avoid deprecated `Series.view()` and `DataFrame.append()`. |
| **Polars** | https://docs.pola.rs/ | Polars 1.x | Prefer LazyFrame (`scan_parquet`, `scan_csv`, `.collect()`) for large datasets; strict typing in `pl.Series` / explicit `orient` in `pl.DataFrame`. |
| **SciPy** | https://docs.scipy.org/doc/scipy/ | SciPy 1.14 / 1.15+ | Prefer `scipy.sparse` array classes (`csr_array`, `csc_array`) over legacy `spmatrix` where supported. Use `scipy.stats` modern result objects (`confidence_interval()`, `permutation_test`, `bootstrap`). |
| **statsmodels** | https://www.statsmodels.org/stable/ | statsmodels 0.14.2+ | Compatible with NumPy 2.0. Use `statsmodels.tsa.statespace.sarimax.SARIMAX`, `ExponentialSmoothing`, `statsmodels.stats.multitest.multipletests`, `statsmodels.stats.power`. |
| **scikit-learn** | https://scikit-learn.org/stable/ | scikit-learn 1.5 / 1.6 / 1.7+ | Use `Pipeline`, `ColumnTransformer`, `set_output(transform="pandas")` when inspecting columns, `CalibratedClassifierCV`, `TunedThresholdClassifierCV` (1.5+), `TargetEncoder` (1.3+), `HistGradientBoostingClassifier/Regressor`. Estimator tags moved to `__sklearn_tags__` in 1.6+. |
| **SHAP** | https://shap.readthedocs.io/en/latest/ | SHAP 0.45+ | Use unified `shap.Explainer` or specialized `TreeExplainer` / `LinearExplainer` with explicit background datasets; watch interventional vs. tree-path-dependent feature perturbation semantics. |
| **Pandera** | https://pandera.readthedocs.io/en/stable/ | Pandera 0.20+ / 0.3x | Supports pandas and Polars via `pa.DataFrameModel` and `pa.DataFrameSchema`. Note backend-specific imports (`pandera.pandas` / `pandera.polars`). |
| **Great Expectations** | https://docs.greatexpectations.io/docs/core/ | GX Core 1.0+ | Use streamlined `gx.get_context()`, `BatchDefinition`, and `ExpectationSuite` APIs (not legacy pre-1.0 `GreatExpectations` v2/v3 fluent-migration wrappers). |
| **dbt** | https://docs.getdbt.com/ | dbt Core 1.8+ | Standard schema tests (`not_null`, `unique`, `accepted_values`, `relationships`), `data_tests:` YAML key (replacing legacy `tests:` key in newer dbt Core versions). |

---

## 3. Data Engineering, SQL & Orchestration

| Library / Tool | Official Documentation | Baseline Version Assumption | Key API / Deprecation Notes |
|---|---|---|---|
| **Python** | https://docs.python.org/3/ | Python 3.11+ (3.10–3.13) | Modern typing (`list[str]`, `X | None`), `dataclasses`, `pathlib`, `logging`, `cProfile`, `tracemalloc`, `unittest.mock`. |
| **Pydantic** | https://docs.pydantic.dev/latest/ | Pydantic v2 (`2.x`) | Use `BaseModel`, `Field`, `field_validator`, `model_validate`, `model_dump` (not v1 `@validator` / `.dict()`). |
| **pytest** | https://docs.pytest.org/en/stable/ | pytest 8.x | Fixtures, `@pytest.mark.parametrize`, `tmp_path`, `monkeypatch`. |
| **Hypothesis** | https://hypothesis.readthedocs.io/en/latest/ | Hypothesis 6.x | Property-based testing (`@given`, strategies) for invariants in data transforms and numeric code. |
| **PostgreSQL** | https://www.postgresql.org/docs/current/ | PostgreSQL 15–17 | `EXPLAIN (ANALYZE, BUFFERS)`, CTE materialization rules (`MATERIALIZED` / `NOT MATERIALIZED`), window frames, partial/covering indexes (`INCLUDE`), `MERGE` (PG 15+). |
| **SQLite** | https://www.sqlite.org/docs.html | SQLite 3.40+ | `EXPLAIN QUERY PLAN`, WAL mode (`PRAGMA journal_mode=WAL`), `STRICT` tables (3.37+), dynamic typing caveats, single-writer concurrency. |
| **Apache Airflow** | https://airflow.apache.org/docs/ | Airflow 2.10 & 3.0+ | TaskFlow API (`@dag`, `@task`); Airflow 3.0 introduces Task Execution API and `airflow.sdk` namespace. Check installed version before importing decorators. |
| **Prefect** | https://docs.prefect.io/ | Prefect 3.x | `@flow`, `@task`, transactions, caching, retries, event automations. |
| **Dagster** | https://docs.dagster.io/ | Dagster 1.x | Asset-centric `@asset`, `AssetExecutionContext`, partitions, freshness/asset checks. |

---

## 4. Deep Learning, Fine-Tuning & MLOps

| Library / Tool | Official Documentation | Baseline Version Assumption | Key API / Deprecation Notes |
|---|---|---|---|
| **PyTorch** | https://pytorch.org/docs/stable/ | PyTorch 2.5 / 2.6 / 2.7+ | Use `torch.amp.autocast(device_type=...)` and `torch.amp.GradScaler(device)` (preferred over legacy `torch.cuda.amp.*`). `torch.load(..., weights_only=True)` is default in PyTorch 2.6+. Use `torch.inference_mode()` for inference. |
| **Hugging Face Transformers & PEFT** | https://huggingface.co/docs/transformers/ & https://huggingface.co/docs/peft/ | Transformers 4.45+, PEFT 0.13+ | `AutoModelFor*`, `AutoTokenizer`, `LoraConfig`, `get_peft_model`, `BitsAndBytesConfig` (for QLoRA when CUDA + `bitsandbytes` are available). |
| **ONNX & ONNX Runtime** | https://onnxruntime.ai/docs/ | ONNX Runtime 1.19+ | `torch.onnx.export`, `ort.InferenceSession`, execution providers (`CPUExecutionProvider`, `CUDAExecutionProvider`), graph optimization levels, dynamic/static INT8 quantization. |
| **MLflow** | https://mlflow.org/docs/latest/ | MLflow 2.16+ / 3.x | Core `mlflow.start_run`, `log_params`, `log_metrics`, `log_artifact`, Model Registry aliases (`@champion`, `@challenger`, replacing legacy Stages). MLflow 3.x adds first-class `LoggedModel` and GenAI tracing. |
| **Weights & Biases** | https://docs.wandb.ai/ | wandb 0.18+ | `wandb.init`, `wandb.log`, `wandb.Artifact`, offline mode (`WANDB_MODE=offline`) for air-gapped/local runs. |
| **DVC** | https://dvc.org/doc | DVC 3.x | Data versioning (`dvc add`, `dvc push`), reproducible pipelines (`dvc.yaml`, `dvc repro`). |
| **FastAPI** | https://fastapi.tiangolo.com/ | FastAPI 0.115+ | Use `lifespan` async context manager (replacing deprecated `@app.on_event("startup")`), Pydantic v2 request/response schemas, async vs. `def` threadpool rules for CPU-bound inference. |
| **Docker** | https://docs.docker.com/ | Docker Engine 26+ | Multi-stage builds, non-root `USER`, `HEALTHCHECK`, pinned base image tags, `.dockerignore`. |

---

## 5. Generative AI, RAG, Agents & Local LLM Inference

| Library / Tool | Official Documentation | Baseline Version Assumption | Key API / Deprecation Notes |
|---|---|---|---|
| **llama.cpp** | https://github.com/ggml-org/llama.cpp | Modern `llama.cpp` (`llama-server`, `llama-cli`, `llama-bench`, `llama-quantize`, `llama-imatrix`) | Note binary rename from legacy `main`/`server` to `llama-cli`/`llama-server`. OpenAI-compatible `/v1/chat/completions`, K-quants (`Q4_K_M`, `Q5_K_M`, `Q6_K`), IQ-quants (`IQ4_XS`, `IQ3_M`), KV cache quantization (`-ctk`, `-ctv`), flash attention (`-fa`). |
| **GGUF Specification** | https://github.com/ggml-org/ggml/blob/master/docs/gguf.md | GGUF v3 | Self-contained binary metadata + quantized tensor format for local inference. |
| **LangGraph / LangChain** | https://docs.langchain.com/ & https://langchain-ai.github.io/langgraph/ | LangGraph 0.2+ / 1.x | `StateGraph`, `START`, `END`, `TypedDict` state with `Annotated` reducers, checkpointers (`MemorySaver`, `PostgresSaver`), `interrupt()` for human-in-the-loop. |
| **LlamaIndex** | https://docs.llamaindex.ai/ | LlamaIndex 0.11+ | Modular ingestion, node parsers, hybrid retrievers, query pipelines (use only when direct retrieval pipelines are insufficient). |
| **Model Context Protocol (MCP)** | https://modelcontextprotocol.io/ | MCP Spec 2024-11 / 2025 | Standard tool/resource/prompt protocol for connecting LLM agents to external systems safely. |
| **Sentence Transformers** | https://sbert.net/ | sentence-transformers 3.x | `SentenceTransformer` (bi-encoders) and `CrossEncoder` (rerankers), Matryoshka/truncated embeddings where model-supported. |
| **BM25 / Sparse Retrieval** | https://github.com/dorianbrown/rank_bm25 & https://www.postgresql.org/docs/current/textsearch.html | `rank_bm25` / PostgreSQL FTS / `bm25s` | Lightweight lexical baselines before introducing dedicated vector infrastructure. |

---

## 6. Foundational Methodological References

- **Causal Inference:** Pearl, J. (2009), *Causality*; Hernán, M. A. & Robins, J. M., *Causal Inference: What If* (https://miguelhernan.org/whatifbook); Kohavi, R., Tang, D., & Xu, Y. (2020), *Trustworthy Online Controlled Experiments*.
- **Forecasting:** Hyndman, R. J. & Athanasopoulos, G., *Forecasting: Principles and Practice (3rd ed.)* (https://otexts.com/fpp3/).
- **Statistical Learning & Evaluation:** Hastie, T., Tibshirani, R., & Friedman, J., *The Elements of Statistical Learning* (https://hastie.su.domains/ElemStatLearn/); Saito, T. & Rehmsmeier, M. (2015), *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets* (PLOS ONE).
- **Information Retrieval & RRF:** Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods* (SIGIR 2009); Robertson, S. & Zaragoza, H. (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*.
- **Parameter-Efficient Fine-Tuning:** Hu, E. J. et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*; Dettmers, T. et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs*.
