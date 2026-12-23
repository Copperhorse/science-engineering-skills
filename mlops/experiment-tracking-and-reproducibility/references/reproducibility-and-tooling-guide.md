# Reproducibility Levels, Provenance Quintuple & Tooling Selection Guide

This reference provides the deep technical matrices, API migration details, hardware/API non-determinism rules, and fair comparison protocols referenced from `SKILL.md`.

---

## 1. Repeatability vs. Reproducibility vs. Bitwise Determinism

Conflating these three properties causes two opposite failures: either teams over-promise "100% deterministic AI" that breaks on the first driver update, or they skip basic provenance controls and cannot recreate last month's baseline.

| Property | Exact Definition | Same Machine / Stack? | Required Controls | Achievable on CPU? | Achievable on GPU? | Achievable with External LLM APIs? | Performance Overhead | Verification Test |
|---|---|---|---|---|---|---|---|---|
| **Repeatability** | Re-running the same code in the same environment on the same machine yields consistent outcomes | Yes (same hardware, OS, libs, data path) | Fixed config, immutable data file, seeded RNGs | Yes | Yes (within small numeric noise unless locked) | No (provider backend batching/routing varies even at `temperature=0`) | Negligible (<1%) | Re-run command twice on same host; confirm metric delta within tolerance |
| **Reproducibility** *(Engineering Default)* | An independent engineer/CI runner recreates **statistically equivalent** results from versioned artifacts | No (different machine/OS/GPU allowed) | **Full Provenance Quintuple**: git SHA, content-hashed/DVC data + split hash, env lockfile, complete config, multi-seed evaluation | Yes | Yes | Partially (pin model snapshot ID, prompt template, decode params, and cached response archive for replay; measure multi-trial variance) | Low (1–5% for hashing & logging) | Fresh `git checkout <sha>` + fresh venv from lockfile + `dvc repro`; mean metric falls within prior CI/seed band |
| **Bitwise Determinism** | Every output float, weight tensor, and metric matches **bit-for-bit** across runs | Must match exact CPU/GPU arch, CUDA/cuDNN, BLAS, and library builds | All of Reproducibility + `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, fixed thread count (`OMP_NUM_THREADS=1`), deterministic DataLoader workers | Yes (with single-threaded or reproducible BLAS) | Only on **identical GPU SKU + CUDA/cuDNN** and only if all ops have deterministic kernels | **No** (closed weights, dynamic batching, FP8/MoE kernel non-associativity) | High on GPU (**10%–300%** slower; disables cuDNN autotuning and fast atomic kernels) | Compare SHA-256 of saved predictions/logits or `torch.equal(a, b)` across runs |

### Practical Engineering Rule
- Default to **statistical reproducibility** across $\ge 3$ random seeds or CV folds for all model development and selection.
- Enable **bitwise determinism** selectively for: (a) unit/regression tests on small fixtures, (b) diagnosing subtle numerical divergence, or (c) regulated audit builds where exact replay on pinned hardware is contractually mandated.

---

## 2. Complete Experiment Provenance Quintuple Checklist

An experiment is **not reproducible** if any one of these five pillars is missing or mutable.

| Pillar | Mandatory Artifacts / Fields | Capture Method | Common Failure to Avoid |
|---|---|---|---|
| **1. Code Version** | `git_sha` (full 40-char), `git_branch`, `git_dirty` (bool), `git.diff` patch (when exploring dirty), CLI entrypoint + args | `git rev-parse HEAD`, `git status --porcelain`, `git diff HEAD` | Logging `git_sha` while ignoring untracked/modified files; promoting a `git_dirty=True` run to `@champion` |
| **2. Data & Split Version** | Raw dataset SHA-256 (or DVC `.dvc` MD5 / `dvc.lock`), processed feature table hash, **exact train/val/test split index hash** (`split_sha256`), row counts per split | `hashlib.sha256` streaming read, `dvc add`, `dvc.lock`, `mlflow.log_input` / `wandb.Artifact` | Overwriting `train.parquet` in place; comparing models evaluated on silently re-split folds |
| **3. Environment Lock** | `pyproject.toml` + lockfile (`uv.lock`, `poetry.lock`, or pinned `requirements.lock`), Python version, OS/arch, GPU model, CUDA/cuDNN/NVIDIA driver versions, key library versions | `sys.version`, `platform.platform()`, `torch.version.cuda`, `torch.backends.cudnn.version()`, `nvidia-smi`, committed lockfile | Using unpinned `requirements.txt` (`scikit-learn>=1.4`) where minor upgrades shift defaults or RNG streams |
| **4. Full Config** | Complete typed YAML/JSON config: preprocessing, imputation, feature list, model hyperparameters, loss, optimizer, scheduler, early-stopping patience, decision threshold | Frozen `@dataclass` or Pydantic v2 `BaseModel` serialized to `config.json` / `params.yaml` | Logging only `lr` and `batch_size` while hiding threshold, class weights, or preprocessing flags in script defaults |
| **5. Random Seeds** | Master seed + derived per-fold/per-worker seeds across Python `random`, `PYTHONHASHSEED`, NumPy `default_rng`, PyTorch CPU/CUDA, `DataLoader` `worker_init_fn` + `Generator`, scikit-learn `random_state` | Unified `seed_everything()` helper + explicit per-estimator `random_state` | Calling only `random.seed(42)` while leaving NumPy, PyTorch, CUDA, DataLoader workers, or `KFold(shuffle=True)` unseeded |

---

## 3. Tooling Selection Matrix: Local JSONL vs. MLflow vs. W&B vs. DVC

Apply **Ponytail Minimalism** (`AGENT_PRINCIPLES.md`): pick the simplest stack that meets team size, network constraints, and artifact scale.

| Dimension | Local JSONL + Immutable Dirs | MLflow `2.16+` (Run-Centric) | MLflow `3.x` (`LoggedModel`) | Weights & Biases (`wandb` 0.18+) | DVC `3.x` |
|---|---|---|---|---|---|
| **Primary Role** | Zero-dependency run log & artifact store | Open-source tracking + Model Registry | Model-centric tracking + Registry + GenAI tracing | Hosted/self-hosted DL tracking, sweeps & artifacts | Git-integrated data/artifact versioning & pipeline DAGs |
| **Infrastructure Needed** | None (local filesystem + Git) | Local SQLite/files (solo) or PostgreSQL + S3/GCS (team) | Same as 2.x (SQL backend + object store recommended) | Managed SaaS (`wandb.ai`) or self-hosted W&B Server | Git repo + any remote (S3, GCS, Azure, SSH, NFS, local dir) |
| **Air-Gapped / Offline Support** | Native (100% local) | Native (file/SQLite or VPC server) | Native (file/SQLite or VPC server) | `WANDB_MODE=offline` (sync later via `wandb sync`) or self-hosted server | Native (local/NFS/SSH cache; no internet required) |
| **Dataset & Pipeline Lineage** | Manual SHA-256 manifest fields | `mlflow.log_input()` dataset metadata + run params | Dataset lineage + first-class `LoggedModel` linking multiple runs/evals | `wandb.Artifact` DAG (`use_artifact` -> `log_artifact`) | First-class (`dvc.yaml`, `dvc.lock`, `.dvc` pointers, `dvc repro`) |
| **Model Registry & Promotion** | Manual JSON pointer file | Aliases (`@champion`, `@challenger`) + version tags | Aliases (`@champion`, `@challenger`) + `LoggedModel` IDs across runs | W&B Model Registry collections + aliases (`production`, `staging`) | Git tags / `dvc.lock` pointers (no standalone registry API) |
| **Best Fit** | Solo projects, quick baselines, restricted CI | Self-hosted teams, tabular/DL/hybrid MLOps, regulated on-prem | Teams migrating to model-centric eval across training & GenAI/LLM eval runs | GPU-heavy DL teams wanting rich live curves, media tables, and hyperparameter sweeps | Large datasets (>50 MB), reproducible multi-stage ETL-to-train DAGs |
| **Unsuitable / Avoid When** | >1 engineer comparing concurrent runs or promoting models | Deploying a full server for a 1-day solo exploration; using deprecated Stages | Mixing 2.x client calls blindly without checking `mlflow.__version__` | SaaS prohibited by privacy/compliance and self-hosting not budgeted | Needing an interactive SQL-searchable run UI or cron/SLA scheduler |

### Recommended Production Combinations
- **Solo / Early Prototyping:** Local JSONL manifest (`runs/manifest.jsonl`) + immutable `runs/<run_id>/` directories + Git + `uv.lock`.
- **Team On-Prem / Cloud-Agnostic Standard:** **DVC 3.x** (datasets + `dvc.yaml` DAGs) + **MLflow 2.16+/3.x** (PostgreSQL backend + S3/GCS artifact store + `@champion`/`@challenger` aliases).
- **Deep Learning Research Team (SaaS Allowed):** **DVC 3.x** (or W&B Artifacts) + **W&B** (`WANDB_MODE=offline` on compute nodes without egress, `wandb sync` on login nodes).

---

## 4. Modern MLflow `2.16+` & `3.x` API Guide (Migrating Off Deprecated Stages)

### Why Legacy Model Stages Are Deprecated
MLflow Model Registry **Stages** (`None`, `Staging`, `Production`, `Archived`) and `MlflowClient.transition_model_version_stage()` were deprecated in MLflow 2.9+ because rigid stage names cannot model multi-region deployments, A/B challengers, or clean mutable pointers.

| Legacy Deprecated Pattern (DO NOT USE) | Modern Verified Replacement (`MLflow 2.16+` / `3.x`) |
|---|---|
| `client.transition_model_version_stage(name, version, stage="Production")` | `client.set_registered_model_alias(name, "champion", version)` |
| `mlflow.pyfunc.load_model("models:/churn_clf/Production")` | `mlflow.pyfunc.load_model("models:/churn_clf@champion")` |
| `client.get_latest_versions(name, stages=["Staging"])` | `client.get_model_version_by_alias(name, "challenger")` |
| Encoding metadata in stage comments | `client.set_model_version_tag(name, version, "git_sha", sha)` |

### MLflow `2.16+` vs. MLflow `3.x` `LoggedModel` Differences
Always inspect `mlflow.__version__` before generating version-specific model logging calls:
- **MLflow `2.16+` (2.x):** `mlflow.<flavor>.log_model(model, artifact_path="model", registered_model_name=...)` stores the model as an artifact tied to a single run (`runs:/<run_id>/model`).
- **MLflow `3.x`:** Introduces **`LoggedModel`** as a first-class entity with its own `model_id` (`models:/<model_id>`). Logging uses `name="model"` (instead of `artifact_path="model"`), allowing multiple evaluation runs, datasets, and traces to attach metrics to the same `LoggedModel` across its lifecycle.

### Dataset Lineage (`mlflow.log_input`)
Log structured dataset metadata (name, digest, schema, source URI) alongside your SHA-256 content hash:
```python
dataset = mlflow.data.from_pandas(df_train, source=str(train_path), name="churn_train", targets="churned")
mlflow.log_input(dataset, context="training")
```

---

## 5. Non-Deterministic Operations & Hardware/API Caveats

Even when every seed is set, exact bitwise equality can still break due to:

1. **GPU Atomic Reductions:** CUDA ops using non-deterministic `atomicAdd` — including `Tensor.index_add_`, `Tensor.scatter_add_`, `torch.bincount`, `nn.EmbeddingBag` (backward), `nn.CTCLoss` (backward), and certain `F.interpolate` modes — vary across thread scheduling orders.
2. **cuBLAS & cuDNN Autotuning:**
   - `torch.backends.cudnn.benchmark = True` dynamically benchmarks convolution algorithms on first batches and may select different kernels across runs.
   - cuBLAS GEMM determinism on CUDA >= 10.2 requires setting `CUBLAS_WORKSPACE_CONFIG=:4096:8` (or `:16:8`) **before** CUDA context initialization.
3. **Cross-Architecture Floating-Point Non-Associativity:** Floating-point addition is non-associative: $(a + b) + c \neq a + (b + c)$. Changing GPU SM architecture (e.g., V100 vs. A100 vs. RTX 4090), TF32 enablement (`torch.backends.cuda.matmul.allow_tf32`), BF16/FP16 tensor cores, or CPU SIMD width (AVX2 vs. AVX-512) changes rounding order.
4. **Multi-Worker DataLoader Drift:** In PyTorch, forked workers inherit the parent's NumPy legacy RNG state unless `worker_init_fn` explicitly reseeds `random` and `np.random` using `torch.initial_seed() % 2**32` and the `DataLoader` receives a seeded `torch.Generator`.
5. **External LLM & Embedding APIs:** Hosted APIs do not guarantee bitwise determinism even with `temperature=0` and a `seed` parameter because of server-side batching, Mixture-of-Experts routing, and silent serving-stack updates. For LLM pipelines: pin snapshot IDs (e.g., dated model IDs, never floating `-latest` aliases), log full prompt templates + system prompts + decode parameters, cache raw API responses for offline replay, and evaluate across multiple trials.

---

## 6. Fair Experiment Comparison & Multi-Seed Reporting Protocol

A tracked run is scientifically meaningless if comparisons are confounded.

1. **Identical Split-Hash Invariant:** Every model family, feature set, and hyperparameter candidate in a comparison table **must** share the identical `data_sha256` and `split_sha256`. If data changes, start a new comparison cohort and re-run the baseline on the new split.
2. **Multi-Seed / Multi-Fold Aggregation:** Run every serious candidate across at least **3–5 fixed seeds** (e.g., `[11, 22, 33, 44, 55]`) or full $k$-fold CV. Report **mean ± std** (or median + bootstrap 95% CI).
3. **Anti-Cherry-Picking Rule:** Never select a model because Seed #4 scored `0.861` while Seeds #1–#3 averaged `0.835`. Log the parent summary run (`val_metric_mean`, `val_metric_std`, `val_metric_min`, `val_metric_max`) alongside child seed runs so variance is visible.
4. **Validation vs. Held-Out Test Isolation:** Tune hyperparameters and compare candidates strictly on validation metrics. Evaluate the final `@challenger` candidate **once** on the untouched held-out test split (logged with `context="testing"` and its own `test_split_sha256`) before promoting to `@champion`.
5. **Minimum Promotion Gate:** Require (a) `git_dirty == False`, (b) locked environment file committed, (c) `split_sha256` matches `@champion`, (d) multi-seed validation mean beats `@champion` by a practically meaningful margin exceeding seed std, and (e) held-out test metric confirms no validation overfit.
