---
name: experiment-tracking-and-reproducibility
description: Designs reproducible ML experiment workflows, provenance tracking, dataset/pipeline versioning, and model lineage across local JSONL manifests, MLflow 2.16+/3.x, Weights & Biases, and DVC 3.x. Enforces the distinction between repeatability, statistical reproducibility, and bitwise determinism; captures the full provenance quintuple (git SHA/diff, data & split hashes, environment lockfile, typed config, multi-library seeds); uses modern MLflow Model Registry aliases (@champion, @challenger) instead of deprecated Stages and handles air-gapped offline tracking. Activate when setting up experiment tracking, debugging irreproducible runs, versioning datasets/pipelines, or auditing model comparisons. Hand off split/leakage design to model-validation-and-data-leakage-audit, API serving/drift to model-serving-and-monitoring, and final methodological audits to scientific-methodology-reviewer.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: mlops
---

# Experiment Tracking and Reproducibility

## Purpose & Scope

Establish verifiable, auditable experiment lineage so any team member or CI runner can recreate statistically equivalent results from versioned code, data, configuration, and environment locks—without premature MLOps bloat or broken legacy APIs.

**Scope Boundaries & Handoffs:**
- **Upstream:** Lock leak-free train/val/test partitions with `model-validation-and-data-leakage-audit`; structure package code and configs with `python-data-science-engineering`; implement model training loops with `scikit-learn-model-development` or `pytorch-model-development`.
- **Downstream / Adjacent:** Hand off production REST/batch serving, containerization, and post-deployment drift monitoring to `model-serving-and-monitoring`; scheduled DAG orchestration and SLAs to `pipeline-orchestration-and-observability`; independent review of benchmark claims and promotion fairness to `scientific-methodology-reviewer`.

---

## When to Activate

- Setting up experiment tracking (local JSONL manifests, MLflow 2.16+/3.x, or W&B) for classic ML, deep learning, or LLM evaluation runs.
- Versioning datasets, feature snapshots, and multi-stage training DAGs with DVC 3.x (`dvc.yaml`, `dvc.lock`, content hashes).
- Diagnosing why two runs with the "same code" yield conflicting metrics or cannot be reproduced on another machine.
- Promoting candidate models through a registry using modern **aliases** (`@challenger`, `@champion`) and clean-git provenance gates.
- Configuring air-gapped or offline experiment tracking (`WANDB_MODE=offline`, file-backed or SQLite/PostgreSQL MLflow, immutable local manifests).
- Auditing whether model comparisons used identical data splits, multi-seed aggregation, and uncontaminated baselines.
- Do **not** activate solely to build a FastAPI inference service or monitor production feature drift (`model-serving-and-monitoring`).

---

## Prerequisites & Initial Inspection

Inspect runtime versions, hardware, git state, disk capacity, and network access before selecting tracking tools or determinism flags:

```bash
python -c "import sys, platform, importlib.util as u; pkgs=['numpy','sklearn','torch','mlflow','wandb','dvc']; print('py:', sys.version.split()[0], platform.platform()); print({p: __import__(p).__version__ if u.find_spec(p) else None for p in pkgs})"
git rev-parse --short HEAD && git status --porcelain | head -n 20
df -h . && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "CPU-only"
```

Verify five facts up front:
1. **Team size & collaboration model:** Solo scratchpad vs. multi-engineer team needing shared artifacts and a model registry.
2. **Network & privacy boundary:** Cloud SaaS allowed, self-hosted VPC only, or strictly air-gapped offline execution.
3. **Installed versions:** Distinguish MLflow `2.16+` (run-centric artifacts + aliases) from MLflow `3.x` (first-class `LoggedModel` lineage); verify DVC `3.x`, `wandb 0.18+`, and `torch 2.5+`.
4. **Hardware heterogeneity:** Same GPU SKU vs. mixed GPUs/CPUs (determines whether bitwise determinism is feasible or counterproductive).
5. **Artifact volume & disk budget:** Dataset size, checkpoint frequency, and available local/object-store quota.

---

## Decision-Making Framework

### 1. Repeatability vs. Reproducibility vs. Bitwise Determinism

Never conflate these three guarantees. For full matrices, hardware/API caveats, and performance costs, open [references/reproducibility-and-tooling-guide.md](references/reproducibility-and-tooling-guide.md).

| Level | Definition | Required Controls | When to Target |
|---|---|---|---|
| **Repeatability** | Re-running on the same machine, code, and env produces consistent metrics | Fixed config, immutable data path, seeded RNGs | Rapid local debugging and pipeline sanity checks |
| **Reproducibility** *(Default Target)* | An independent person/machine recreates statistically equivalent metrics (within seed variance) | Full **Provenance Quintuple**: git SHA, data/split hash, lockfile, full config, multi-seed evaluation | All published experiments, team baselines, and production candidates |
| **Bitwise Determinism** | Exact bit-for-bit identical floating-point outputs across runs | Above + `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, identical CPU/GPU/CUDA stack | Regression tests, regulated audits, or debugging subtle numeric bugs (accept 10–300% GPU slowdown; impossible across GPU architectures or hosted LLM APIs) |

### 2. Tracking & Versioning Tool Selection (Ponytail Minimalism)

Start with the smallest tool that satisfies collaboration and audit requirements; do not deploy servers for a solo 10-run exploration. See [references/reproducibility-and-tooling-guide.md](references/reproducibility-and-tooling-guide.md) for backend storage details and trade-offs.

| Solution | Best Fit | Unsuitable / Avoid When |
|---|---|---|
| **Local JSONL + Immutable Run Dirs** | Solo projects, quick ablations, zero-dependency or restricted CI environments | Multiple engineers comparing runs concurrently or managing production model promotion |
| **MLflow (`2.16+` / `3.x`)** | Self-hosted/on-prem teams needing SQL-backed run search, artifact lineage, and Model Registry aliases (`@champion`) | Zero-ops solo scripts; using legacy Stage APIs (`Staging`/`Production`) instead of aliases |
| **Weights & Biases (`wandb`)** | Deep learning / GPU sweeps needing rich media/gradient plots, system telemetry, and managed SaaS (or `WANDB_MODE=offline`) | Strict air-gapped networks without self-hosted W&B Server or data-residency bans on SaaS |
| **DVC `3.x`** | Versioning large datasets/artifacts alongside Git and defining reproducible multi-stage pipelines (`dvc.yaml`, `dvc repro`) | Replacing a full run-comparison UI or dynamic workflow scheduler (`pipeline-orchestration-and-observability`) |

Combine **DVC 3.x** (data + pipeline DAGs) with **MLflow** or **W&B** (metrics, params, model registry) when datasets exceed Git limits and teams iterate on models together.

---

## Step-by-Step Workflow

1. **Lock the Provenance Quintuple Before Training:** Capture (1) **Code** (`git rev-parse HEAD`, branch, `git status --porcelain`, and diff patch if dirty), (2) **Data** (SHA-256 of immutable input files or `.dvc`/lockfile hash + exact split-index hash), (3) **Environment** (`pyproject.toml` + lockfile such as `uv.lock`, Python/OS/CUDA/driver/library versions), (4) **Full Config** (typed YAML/JSON dataclass covering preprocessing, features, model, optimizer, thresholds), and (5) **Seeds** (Python, NumPy `Generator`, PyTorch, DataLoader workers, scikit-learn `random_state`).
2. **Version Data & Splits Immutably:** Never overwrite `train.csv` in place. Track raw and split artifacts via `dvc add` (or content-addressed immutable paths) and log the split hash on every run.
3. **Wire Minimalist or Team Tracking:** Write every run to an append-only JSONL manifest (`runs/manifest.jsonl` + `runs/<run_id>/`) or an MLflow/W&B run bound to a single experiment/project name.
4. **Enforce Fair Comparison Discipline:** Log heuristic and simple baselines in the same schema. Evaluate candidates on the **exact same data & split hash** across multiple seeds (e.g., 3–5 seeds or full CV folds) and log **mean ± std** (or CI)—never cherry-pick the single luckiest seed.
5. **Gate Registry Promotion:** Refuse to promote any run with a dirty git working tree, missing data hash, or unverified held-out evaluation. Promote via MLflow Model Registry **aliases** (`@challenger` -> `@champion`) and record model tags (`git_sha`, `data_sha256`, `split_sha256`).
6. **Verify Independent Replay:** Run a clean-checkout replay check (via `dvc repro` or fresh venv from lockfile) before declaring a benchmark or release reproducible.

---

## Technical Implementation

For a full, runnable end-to-end project (`params.yaml`, `dvc.yaml`, `provenance.py`, multi-seed MLflow 2.16+/3.x training + alias promotion, and local JSONL fallback), open [examples/reproducible-mlflow-dvc-setup.md](examples/reproducible-mlflow-dvc-setup.md).

### 1. Unified Seeding & Provenance Quintuple Capture

```python
import hashlib, os, platform, random, subprocess, sys
from pathlib import Path
import numpy as np

def seed_everything(seed: int, strict_deterministic: bool = False) -> np.random.Generator:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)  # Modern NumPy Generator API
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if strict_deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=False)
    except ImportError:
        pass
    return rng

def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()

def capture_git_provenance(repo_dir: Path = Path(".")) -> dict[str, object]:
    def _run(args: list[str]) -> str:
        return subprocess.check_output(args, cwd=repo_dir, text=True).strip()
    sha = _run(["git", "rev-parse", "HEAD"])
    dirty = bool(_run(["git", "status", "--porcelain"]))
    return {"git_sha": sha, "git_dirty": dirty, "python": sys.version.split()[0], "platform": platform.platform()}
```

For PyTorch `DataLoader` workers, always pass a seeded `torch.Generator().manual_seed(seed)` and a `worker_init_fn` seeding `random` and `np.random` from `torch.initial_seed() % 2**32`.

### 2. Minimalist Local JSONL Manifest (Ponytail Baseline)

```python
import json
from datetime import datetime, timezone

def append_run_manifest(manifest_path: Path, record: dict[str, object]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **record}
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")
```

### 3. Modern MLflow (`2.16+` / `3.x`) Tracking & Alias Promotion (No Legacy Stages)

```python
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlruns.db")  # Use PostgreSQL + S3/GCS for teams
mlflow.set_experiment("churn-classification")

with mlflow.start_run(run_name="hgb-v2-clean") as run:
    mlflow.set_tags({"git_sha": git_info["git_sha"], "git_dirty": str(git_info["git_dirty"]), "split_sha256": split_hash})
    mlflow.log_params({"model": "HistGradientBoosting", "max_depth": 6, "seeds": "11,22,33"})
    mlflow.log_metrics({"val_pr_auc_mean": 0.842, "val_pr_auc_std": 0.007})
    mlflow.log_artifact("configs/train.yaml", artifact_path="config")
    # MLflow 3.x uses name="model" (creates LoggedModel); MLflow 2.x uses artifact_path="model"
    major = int(mlflow.__version__.split(".")[0])
    log_kw = {"name": "model"} if major >= 3 else {"artifact_path": "model"}
    model_info = mlflow.sklearn.log_model(sk_model=pipeline, registered_model_name="churn_clf", **log_kw)

if not git_info["git_dirty"]:  # Never promote dirty uncommitted runs
    client = MlflowClient()
    version = model_info.registered_model_version
    client.set_registered_model_alias("churn_clf", "challenger", version)
    # After validation & review, promote via alias (replaces deprecated transition_model_version_stage):
    # client.set_registered_model_alias("churn_clf", "champion", version)
    # Inference loads: mlflow.sklearn.load_model("models:/churn_clf@champion")
```

### 4. Air-Gapped / Offline W&B and DVC 3.x Pipeline Snippets

```bash
# Offline W&B (zero network calls; optionally sync later with `wandb sync wandb/offline-run-*`)
WANDB_MODE=offline python train.py --config configs/train.yaml

# DVC 3.x dataset tracking & reproducible DAG replay
dvc add data/raw/events.parquet && git add data/raw/events.parquet.dvc data/raw/.gitignore
dvc repro  # Re-runs only stages whose code, deps, or params.yaml values changed
```

---

## Validation & Quality Assurance

Run these five checks before declaring an experiment reproducible or promoting a model:

1. **Provenance Completeness Audit:** Confirm every logged run records all five quintuple pillars (`git_sha`, `git_dirty`, `data_sha256` / `dvc.lock`, env lockfile version, full config artifact, and seed list).
2. **Clean-Checkout Replay Test:** Check out the exact `git_sha` in a fresh directory/venv built from the lockfile, execute `dvc repro` or the logged command, and verify metrics match within expected statistical tolerance (or exact equality if strict determinism was enabled).
3. **Split-Hash Parity Check:** Assert every compared baseline and candidate run shares the exact same `split_sha256` and dataset content hash.
4. **Multi-Seed Variance Check:** Verify claims of improvement exceed seed-to-seed variance (mean ± std across $\ge 3$ seeds or CV folds); reject single-seed "best run" cherry-picking.
5. **Dirty-Tree Promotion Gate:** Verify automation blocks `@champion` / `@challenger` alias assignment whenever `git_dirty=True` or unpinned dependencies are detected.

---

## Failure Modes & Troubleshooting

See [references/reproducibility-and-tooling-guide.md](references/reproducibility-and-tooling-guide.md) for GPU kernel determinism caveats and backend migration details.

| Symptom | Root Cause | Fix |
|---|---|---|
| Same seed gives different metrics next week | Uncommitted code edits, overwritten input CSV, or floating dependency upgrade | Enforce clean `git_sha`, content-hash/DVC datasets, and commit `uv.lock`/lockfile |
| `torch.use_deterministic_algorithms(True)` raises `RuntimeError` | CUDA op (e.g., `scatter_add_`, `interpolate`, `ctc_loss`) lacks deterministic kernel or missing `CUBLAS_WORKSPACE_CONFIG` | Set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, swap op or document non-deterministic op with `warn_only=True` and measure multi-seed variance |
| Runs match on A100 but differ slightly on RTX 4090 / CPU | Floating-point reduction order and cuBLAS kernels vary across SM architectures | Target statistical reproducibility across hardware, not bitwise equality; log GPU model + CUDA/driver versions |
| MLflow `transition_model_version_stage` deprecation warning / failure in 3.x | Legacy Model Stages deprecated in MLflow 2.9+ and removed from modern workflows | Migrate to `MlflowClient.set_registered_model_alias(name, "champion", version)` and `models:/name@champion` |
| SQLite MLflow `database is locked` under parallel sweeps | Concurrent writers hitting local SQLite or filesystem backend | Use PostgreSQL backend store + object store artifacts for multi-worker/team tracking |
| `wandb.init` hangs or crashes in air-gapped cluster | Default online mode attempts HTTPS handshake to `api.wandb.ai` | Set `WANDB_MODE=offline` (or use local MLflow / JSONL manifests) |
| DataLoader shuffling differs across runs despite `torch.manual_seed` | Unseeded `DataLoader` workers inherit identical/drifting NumPy RNG states | Pass `worker_init_fn` and an explicit `torch.Generator().manual_seed(seed)` |

---

## Performance & Resource Optimization

- **Avoid unnecessary determinism tax:** `torch.use_deterministic_algorithms(True)` with `cudnn.benchmark=False` can slow GPU training by 10–300%. Use statistical reproducibility (multi-seed tracking) during exploration and reserve strict bitwise determinism for regression tests or regulated audits.
- **Throttle metric logging:** Batch and log step metrics every $N$ optimizer steps or per epoch instead of per micro-batch; excessive synchronous HTTP calls to MLflow/W&B stall GPU pipelines.
- **Deduplicate large artifacts:** Use DVC's content-addressed cache with filesystem reflinks/hardlinks (`dvc config cache.type reflink,hardlink,copy`) so dataset copies consume near-zero extra disk space.
- **Prune intermediate checkpoints:** Retain only `best` and `last` checkpoints per run in artifact storage; log full optimizer checkpoints only when resume-from-preemption is required.
- **Scale backend storage cleanly:** Keep local JSONL/SQLite for single-node solo runs; switch to PostgreSQL + S3/GCS/MinIO before launching parallel sweeps or team tracking servers.

---

## Security, Privacy & Responsible Engineering

- **Zero secrets in tracking metadata:** Never log API keys, DB URIs with passwords, tokens, or `os.environ` dumps into MLflow params/tags, W&B configs, or JSONL manifests. Supply `WANDB_API_KEY` and `MLFLOW_TRACKING_TOKEN` strictly via environment variables or secret managers.
- **PII & raw-data redaction:** Never upload raw customer records, medical text, or PII as sample prediction tables or debug artifacts to third-party SaaS trackers; use `WANDB_MODE=offline` or VPC-hosted MLflow with redacted hashes/IDs.
- **Safe artifact deserialization:** Logged `.pkl`/`.pt` model artifacts can execute arbitrary code on load. Prefer `safetensors`, ONNX, `skops`, or PyTorch `weights_only=True` checkpoints, and restrict registry write permissions for `@champion` aliases.
- **Honest scientific reporting:** Never delete failed runs to hide selection bias or cherry-pick a favorable random seed; archive unsuccessful ablations so reported improvements reflect true generalization.

---

## Output Expectations

Every `experiment-tracking-and-reproducibility` deliverable should provide:
1. **Reproducibility tier declaration** (repeatability vs. statistical reproducibility vs. bitwise determinism) with explicit hardware/API non-determinism disclosures.
2. **Provenance capture implementation** covering all five pillars (git SHA/dirty check, data & split SHA-256 / DVC lock, lockfile + runtime versions, full typed config, and multi-library seeding).
3. **Right-sized tracking & versioning setup** (local JSONL manifest, MLflow 2.16+/3.x with `@champion`/`@challenger` aliases, `WANDB_MODE=offline`/online, and/or DVC 3.x `dvc.yaml`).
4. **Verification evidence** (exact replay commands, observed hashes, multi-seed mean ± std comparison table, and dirty-tree promotion gate verification).

---

## References

- **Local Deep Reference:** Open [references/reproducibility-and-tooling-guide.md](references/reproducibility-and-tooling-guide.md) when comparing repeatability vs. reproducibility vs. bitwise determinism, auditing the provenance quintuple, choosing between Local JSONL, MLflow 2.16+/3.x, W&B, and DVC 3.x, migrating from legacy MLflow Stages to aliases, or documenting GPU/LLM non-determinism.
- **Local Worked Example:** Open [examples/reproducible-mlflow-dvc-setup.md](examples/reproducible-mlflow-dvc-setup.md) for a complete, executable setup combining `dvc.yaml` + `params.yaml`, full provenance quintuple capture, unified Python/NumPy/PyTorch seeding, multi-seed MLflow 2.16+/3.x tracking with `@challenger`/`@champion` alias promotion, and a zero-dependency local JSONL manifest fallback.
- **Official Documentation:**
  - MLflow Tracking & Model Registry Aliases (2.16+ / 3.x): https://mlflow.org/docs/latest/
  - Weights & Biases (`wandb` Artifacts & Offline Mode): https://docs.wandb.ai/
  - DVC 3.x Data Versioning & Pipelines: https://dvc.org/doc
  - PyTorch Reproducibility & Determinism Notes: https://pytorch.org/docs/stable/notes/randomness.html
  - NumPy Random `Generator` API: https://numpy.org/doc/stable/reference/random/generator.html
