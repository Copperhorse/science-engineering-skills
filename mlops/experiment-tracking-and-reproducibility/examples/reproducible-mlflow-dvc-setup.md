# Worked Example: Reproducible MLflow (`2.16+`/`3.x`) + DVC 3.x Pipeline (with Local JSONL Fallback)

This worked example demonstrates an end-to-end reproducible experiment setup for a team classification project using **DVC 3.x** (dataset versioning & pipeline DAG), full **Provenance Quintuple** capture, multi-seed evaluation (mean ± std), modern **MLflow Model Registry aliases** (`@challenger` -> `@champion`), and a zero-dependency **local JSONL** fallback for solo or air-gapped runs.

---

## Project Layout

```text
churn-repro/
├── pyproject.toml              # Pinned dependencies (plus committed uv.lock)
├── params.yaml                 # Single source of truth for pipeline & model config
├── dvc.yaml                    # Reproducible multi-stage DAG (prepare -> train)
├── data/
│   └── raw/
│       └── customers.parquet.dvc  # Content-hashed DVC pointer committed to Git
└── src/
    └── repro/
        ├── provenance.py       # Seeding + git/data/env/config provenance quintuple
        ├── train_and_track.py  # Multi-seed training + MLflow 2.16+/3.x alias promotion
        └── local_manifest.py   # Minimalist Ponytail JSONL fallback (no server needed)
```

---

## 1. Config (`params.yaml`) and DVC 3.x Pipeline (`dvc.yaml`)

### `params.yaml`

```yaml
data:
  raw_path: data/raw/customers.parquet
  prepared_dir: data/prepared
  target_col: churned
  test_size: 0.2
  split_seed: 2026

train:
  experiment_name: churn-classification
  registered_model_name: churn_classifier
  tracking_uri: sqlite:///mlruns.db
  seeds: [11, 22, 33, 44, 55]
  max_depth: 6
  learning_rate: 0.05
  max_iter: 200
  min_improvement_over_champion: 0.005
```

### `dvc.yaml`

```yaml
stages:
  prepare:
    cmd: python -m repro.prepare_splits --params params.yaml
    deps:
      - data/raw/customers.parquet
      - src/repro/prepare_splits.py
    params:
      - data
    outs:
      - data/prepared/train.parquet
      - data/prepared/val.parquet
      - data/prepared/split_manifest.json

  train:
    cmd: python -m repro.train_and_track --params params.yaml
    deps:
      - data/prepared/train.parquet
      - data/prepared/val.parquet
      - data/prepared/split_manifest.json
      - src/repro/provenance.py
      - src/repro/train_and_track.py
    params:
      - train
    metrics:
      - reports/summary_metrics.json:
          cache: false
```

Track raw data once and execute the DAG:

```bash
dvc init
dvc add data/raw/customers.parquet
git add data/raw/customers.parquet.dvc data/raw/.gitignore params.yaml dvc.yaml
dvc repro   # Writes dvc.lock with exact MD5 hashes of all deps, params, and outs
```

---

## 2. Provenance Quintuple & Unified Seeding (`src/repro/provenance.py`)

```python
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


def seed_everything(seed: int, strict_deterministic: bool = False) -> np.random.Generator:
    """Seed Python, NumPy Generator, and PyTorch (if installed).

    Set strict_deterministic=True only when bitwise equality on identical hardware
    is required (incurs GPU slowdown and fails on ops without deterministic kernels).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)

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


def make_torch_worker_init_fn():
    """Return a DataLoader worker_init_fn that prevents duplicate NumPy/Python streams."""
    import torch

    def _init_worker(_worker_id: int) -> None:
        worker_seed = torch.initial_seed() % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)

    return _init_worker


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def capture_git_info(repo_dir: Path = Path(".")) -> dict[str, Any]:
    def _git(args: list[str]) -> str:
        return subprocess.check_output(["git", *args], cwd=repo_dir, text=True).strip()

    try:
        sha = _git(["rev-parse", "HEAD"])
        branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
        status = _git(["status", "--porcelain"])
        dirty = bool(status)
        diff_text = _git(["diff", "HEAD"]) if dirty else ""
        return {
            "git_sha": sha,
            "git_branch": branch,
            "git_dirty": dirty,
            "git_diff": diff_text,
        }
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"git_sha": "unknown", "git_branch": "unknown", "git_dirty": True, "git_diff": ""}


def capture_env_info(packages: tuple[str, ...] = ("numpy", "pandas", "scikit-learn", "mlflow", "torch", "dvc")) -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None

    gpu_info: dict[str, Any] = {"cuda_available": False}
    try:
        import torch

        if torch.cuda.is_available():
            gpu_info = {
                "cuda_available": True,
                "device_name": torch.cuda.get_device_name(0),
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
            }
    except ImportError:
        pass

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "hardware": gpu_info,
    }
```

---

## 3. Multi-Seed Training, MLflow Logging & Alias Promotion (`src/repro/train_and_track.py`)

```python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from repro.provenance import capture_env_info, capture_git_info, seed_everything, sha256_file, sha256_json


def build_pipeline(cfg: dict[str, Any], num_cols: list[str], cat_cols: list[str], seed: int) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
        ]
    )
    clf = HistGradientBoostingClassifier(
        max_depth=int(cfg["max_depth"]),
        learning_rate=float(cfg["learning_rate"]),
        max_iter=int(cfg["max_iter"]),
        random_state=seed,
    )
    return Pipeline([("preprocess", pre), ("model", clf)])


def log_sklearn_model_compat(model: Pipeline, registered_model_name: str, input_example: pd.DataFrame):
    """Handle MLflow 3.x LoggedModel (`name=`) and MLflow 2.16+ (`artifact_path=`)."""
    major = int(mlflow.__version__.split(".")[0])
    kwargs: dict[str, Any] = {
        "sk_model": model,
        "input_example": input_example,
        "registered_model_name": registered_model_name,
    }
    if major >= 3:
        kwargs["name"] = "model"
    else:
        kwargs["artifact_path"] = "model"
    return mlflow.sklearn.log_model(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()

    params = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    data_cfg = params["data"]
    train_cfg = params["train"]

    prep_dir = Path(data_cfg["prepared_dir"])
    train_path = prep_dir / "train.parquet"
    val_path = prep_dir / "val.parquet"
    split_manifest_path = prep_dir / "split_manifest.json"

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    target = data_cfg["target_col"]

    X_train, y_train = train_df.drop(columns=[target]), train_df[target].to_numpy()
    X_val, y_val = val_df.drop(columns=[target]), val_df[target].to_numpy()
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    # 1. Capture full Provenance Quintuple
    git_info = capture_git_info()
    env_info = capture_env_info()
    train_sha = sha256_file(train_path)
    val_sha = sha256_file(val_path)
    split_sha = sha256_file(split_manifest_path)
    config_sha = sha256_json(params)

    mlflow.set_tracking_uri(train_cfg["tracking_uri"])
    mlflow.set_experiment(train_cfg["experiment_name"])

    seeds: list[int] = [int(s) for s in train_cfg["seeds"]]
    pr_aucs: list[float] = []
    roc_aucs: list[float] = []
    final_model: Pipeline | None = None

    with mlflow.start_run(run_name=f"hgb-d{train_cfg['max_depth']}-lr{train_cfg['learning_rate']}") as parent_run:
        mlflow.set_tags(
            {
                "reproducibility_tier": "statistical-reproducibility",
                "git_sha": git_info["git_sha"],
                "git_branch": git_info["git_branch"],
                "git_dirty": str(git_info["git_dirty"]),
                "train_sha256": train_sha,
                "val_sha256": val_sha,
                "split_sha256": split_sha,
                "config_sha256": config_sha,
                "python_version": env_info["python_version"],
            }
        )
        mlflow.log_params(
            {
                "max_depth": train_cfg["max_depth"],
                "learning_rate": train_cfg["learning_rate"],
                "max_iter": train_cfg["max_iter"],
                "seeds": ",".join(map(str, seeds)),
                "n_train": len(X_train),
                "n_val": len(X_val),
            }
        )
        # Log dataset lineage metadata
        train_ds = mlflow.data.from_pandas(train_df, source=str(train_path), name="churn_train", targets=target)
        mlflow.log_input(train_ds, context="training")

        # 2. Multi-seed evaluation (never cherry-pick a single seed)
        for seed in seeds:
            seed_everything(seed, strict_deterministic=False)
            with mlflow.start_run(run_name=f"seed-{seed}", nested=True):
                pipe = build_pipeline(train_cfg, num_cols, cat_cols, seed=seed)
                pipe.fit(X_train, y_train)
                probs = pipe.predict_proba(X_val)[:, 1]
                pr = float(average_precision_score(y_val, probs))
                roc = float(roc_auc_score(y_val, probs))
                mlflow.log_param("seed", seed)
                mlflow.log_metrics({"val_pr_auc": pr, "val_roc_auc": roc})
                pr_aucs.append(pr)
                roc_aucs.append(roc)
                final_model = pipe

        summary = {
            "val_pr_auc_mean": float(np.mean(pr_aucs)),
            "val_pr_auc_std": float(np.std(pr_aucs, ddof=1)) if len(pr_aucs) > 1 else 0.0,
            "val_roc_auc_mean": float(np.mean(roc_aucs)),
            "val_roc_auc_std": float(np.std(roc_aucs, ddof=1)) if len(roc_aucs) > 1 else 0.0,
            "split_sha256": split_sha,
            "git_sha": git_info["git_sha"],
            "git_dirty": git_info["git_dirty"],
            "mlflow_run_id": parent_run.info.run_id,
        }
        mlflow.log_metrics(
            {
                "val_pr_auc_mean": summary["val_pr_auc_mean"],
                "val_pr_auc_std": summary["val_pr_auc_std"],
                "val_roc_auc_mean": summary["val_roc_auc_mean"],
                "val_roc_auc_std": summary["val_roc_auc_std"],
            }
        )
        mlflow.log_dict(env_info, "provenance/environment.json")
        mlflow.log_dict(params, "provenance/params.json")
        if git_info["git_dirty"] and git_info["git_diff"]:
            mlflow.log_text(git_info["git_diff"], "provenance/dirty.diff")

        # Write DVC metric file
        out_metrics = Path("reports/summary_metrics.json")
        out_metrics.parent.mkdir(parents=True, exist_ok=True)
        out_metrics.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # 3. Clean-git gated Model Registry alias assignment (NO deprecated Stages)
        if git_info["git_dirty"]:
            print("SKIPPED registry promotion: working tree is dirty. Commit changes first.")
            return

        assert final_model is not None
        model_info = log_sklearn_model_compat(
            final_model,
            registered_model_name=train_cfg["registered_model_name"],
            input_example=X_val.iloc[:3],
        )
        client = MlflowClient()
        reg_name = train_cfg["registered_model_name"]
        version = str(model_info.registered_model_version)
        client.set_model_version_tag(reg_name, version, "git_sha", git_info["git_sha"])
        client.set_model_version_tag(reg_name, version, "split_sha256", split_sha)
        client.set_registered_model_alias(reg_name, "challenger", version)
        print(f"Registered {reg_name} v{version} as @challenger (PR-AUC={summary['val_pr_auc_mean']:.4f} ± {summary['val_pr_auc_std']:.4f})")


if __name__ == "__main__":
    main()
```

---

## 4. Minimalist Ponytail Fallback (`src/repro/local_manifest.py`)

When running solo experiments or working in an air-gapped environment without MLflow/W&B installed, use an append-only JSONL manifest plus immutable run directories (~25 lines, stdlib only):

```python
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def record_local_run(
    runs_root: Path,
    config: dict[str, Any],
    metrics: dict[str, float],
    provenance: dict[str, Any],
) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)  # Immutable: fail if directory already exists

    (run_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")

    manifest_entry = {
        "run_id": run_id,
        "git_sha": provenance.get("git_sha"),
        "git_dirty": provenance.get("git_dirty"),
        "split_sha256": provenance.get("split_sha256"),
        "metrics": metrics,
    }
    with (runs_root / "manifest.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(manifest_entry, sort_keys=True) + "\n")
    return run_dir
```

---

## 5. Verification Commands & Expected Checks

```bash
# 1. Confirm DVC DAG and locked hashes
dvc dag && dvc status

# 2. Verify dirty-tree promotion gate blocks uncommitted promotion
echo "# temp" >> src/repro/train_and_track.py
python -m repro.train_and_track --params params.yaml
# Expected: logs run with git_dirty=True + dirty.diff, prints "SKIPPED registry promotion"
git checkout -- src/repro/train_and_track.py

# 3. Run clean replay and inspect MLflow alias pointer
dvc repro
python -c "from mlflow import MlflowClient; c = MlflowClient('sqlite:///mlruns.db'); mv = c.get_model_version_by_alias('churn_classifier', 'challenger'); print('alias @challenger -> v' + mv.version, mv.tags)"
```

Once independent held-out test evaluation passes `scientific-methodology-reviewer`, promote `@challenger` to `@champion`:

```python
from mlflow import MlflowClient

client = MlflowClient("sqlite:///mlruns.db")
challenger = client.get_model_version_by_alias("churn_classifier", "challenger")
client.set_registered_model_alias("churn_classifier", "champion", challenger.version)
# Serving loads stably via: mlflow.sklearn.load_model("models:/churn_classifier@champion")
```
