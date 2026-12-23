---
name: pytorch-model-development
description: Builds clean, device-portable, production-grade PyTorch models, data pipelines, and training/evaluation loops (PyTorch 2.5/2.6+). Covers tensor semantics (broadcasting, views, in-place autograd pitfalls), device-agnostic nn.Module design (register_buffer, raw logits for BCEWithLogitsLoss/CrossEntropyLoss), Dataset/IterableDataset and DataLoader tuning (num_workers, pin_memory, worker_init_fn, custom collate_fn, drop_last), AdamW weight-decay parameter groups, per-step vs per-epoch LR schedulers, modern torch.amp.autocast and GradScaler (BF16 vs FP16), gradient accumulation with remainder flush, unscaled grad clipping, atomic weights_only=True checkpointing, and torch.compile caveats. Activate when writing or refactoring PyTorch code; hand off convergence/gradient debugging to neural-network-training-and-debugging, VRAM budgeting to hardware-aware-ml-training-and-inference, and LoRA/backbones to transfer-learning-and-fine-tuning.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: machine-learning
---

# PyTorch Model Development

## Purpose & Scope

Build clean, reproducible, device-portable PyTorch (`2.5`–`2.7+`) model architectures, data-loading pipelines, training/validation loops, and crash-safe checkpointing without legacy APIs, silent autograd bugs, or hardcoded hardware assumptions.

**Scope Boundaries & Handoffs:**
- **Upstream:** Confirm deep learning beats simple heuristics or tabular GBDTs with `ml-problem-framing-and-baselines`; lock leak-free splits with `model-validation-and-data-leakage-audit`; budget RAM/VRAM, batch size, and precision feasibility with `hardware-aware-ml-training-and-inference`.
- **Downstream / Adjacent:** Hand off NaN losses, vanishing/exploding gradients, and regularization diagnosis to `neural-network-training-and-debugging`; pretrained backbone adaptation and LoRA/QLoRA to `transfer-learning-and-fine-tuning`; MLflow/W&B lineage and deterministic run catalogs to `experiment-tracking-and-reproducibility`; calibration/thresholds to `model-evaluation-and-threshold-optimization`; ONNX/FastAPI deployment to `model-serving-and-monitoring`.

---

## When to Activate

- Implementing or refactoring custom `nn.Module` architectures, loss modules, or multi-branch forward passes.
- Writing map-style `Dataset` or streaming `IterableDataset` classes, custom `collate_fn` padding, and tuned `DataLoader` pipelines.
- Building production training and validation loops with `torch.amp.autocast`, `GradScaler`, gradient accumulation, and gradient clipping.
- Configuring `AdamW` weight-decay parameter groups and per-step vs. per-epoch learning-rate schedulers.
- Designing safe, atomic checkpoint save/resume compatible with PyTorch 2.6+ `weights_only=True`.
- Porting notebook or CUDA-hardcoded PyTorch scripts to clean CUDA / MPS / CPU-portable Python packages.
- Do **not** activate for standard tabular ML where scikit-learn/GBDT baselines have not been beaten.

---

## Prerequisites & Initial Inspection

Run a quick environment probe before choosing precision, worker counts, or compilation flags:

```bash
python -c "import os, torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False, 'mps:', torch.backends.mps.is_available(), 'cpus:', os.cpu_count())"
```

Inspect five facts before writing code:
1. **PyTorch version & device backend:** Confirm `2.5+` unified `torch.amp` API and `2.6+` default `weights_only=True`; detect `cuda`, `mps`, or `cpu`, plus GPU compute capability (BF16 requires Ampere/SM 8.0+ on NVIDIA).
2. **CPU, RAM, VRAM & `/dev/shm`:** Check free VRAM (`nvidia-smi`), host RAM, and Linux shared memory (`df -h /dev/shm`) before raising `DataLoader` `num_workers`.
3. **Dataset size & shape variability:** Total samples, disk format (Parquet/WebDataset/memmap/files), fixed vs. variable sequence/image shapes, and class balance.
4. **Normalization layers & batch size:** Presence of `BatchNorm` (requires `drop_last=True` on train loaders to avoid 1-sample batch crashes).
5. **Reproducibility & split contracts:** Verify train/val/test partitions exist upstream and contain zero entity or temporal leakage.

---

## Decision-Making Framework

Choose the smallest, safest PyTorch configuration justified by the hardware and data. For deeper memory/AMP rules and edge-case matrices, open [references/pytorch-training-and-amp-checklist.md](references/pytorch-training-and-amp-checklist.md).

| Component | Recommended Default | When to Switch / Alternative | Unsuitable / Avoid When |
|---|---|---|---|
| **Dataset class** | Map-style `Dataset` (`__len__`, `__getitem__`) | `IterableDataset` for terabyte streaming, network shards, or non-random-access logs (shard via `get_worker_info()`) | Loading entire large datasets into Python lists in `__init__` (copy-on-write RAM blowup across forked workers) |
| **AMP precision** | `bfloat16` on Ampere+ CUDA (no `GradScaler`) | `float16` + `torch.amp.GradScaler("cuda")` on Volta/Turing (SM 7.x); `float32` on CPU or numerically fragile ops (FFT, custom log-det) | Using `GradScaler` with `bfloat16` (unnecessary overhead) or `float16` without `GradScaler` (gradient underflow) |
| **Optimizer** | `AdamW` with weight decay excluded on biases & norm weights | `SGD(momentum=0.9, nesterov=True)` for classic CNN/vision baselines; `AdamW(fused=True)` on CUDA FP32/BF16 | Applying weight decay indiscriminately to `bias`, `LayerNorm`, `BatchNorm`, or `RMSNorm` parameters |
| **LR scheduler** | Per-step linear warmup + cosine decay (`SequentialLR`) | Per-epoch `ReduceLROnPlateau` stepped with validation loss when total steps are unknown | Stepping per-step schedulers once per epoch or stepping `ReduceLROnPlateau` on training batch loss |
| **Execution mode** | Eager PyTorch first (debug, verify shapes & convergence) | `torch.compile(model)` after correctness is verified on stable shapes and supported CUDA/CPU backends | Highly dynamic sequence/tensor shapes without `dynamic=True`, short runs, or unsupported MPS/custom C++ ops |

---

## Step-by-Step Workflow

1. **Abstract Device & Precision:** Resolve `device` (`cuda` -> `mps` -> `cpu`) and `(amp_dtype, use_amp, use_scaler)` from hardware capabilities once in config—never call `.cuda()` inside modules or datasets.
2. **Implement Data Pipeline:** Build a side-effect-free `Dataset`/`IterableDataset`, a deterministic `worker_init_fn`, a `torch.Generator` for shuffling, and a custom `collate_fn` when shapes vary. Keep `num_workers=0` during initial debugging, then tune `num_workers`, `persistent_workers=True`, and `pin_memory=(device.type == "cuda")`.
3. **Design Clean `nn.Module`:** Register non-trainable tensors via `register_buffer`, return **raw logits** (never apply `sigmoid`/`softmax` before `BCEWithLogitsLoss`/`CrossEntropyLoss`), avoid in-place ops (`+=`, `relu_`, slice writes) on tensors required for autograd, and use `.reshape()` instead of assuming `.view()` contiguity.
4. **Configure Optimizer & Scheduler:** Split parameters into decayed (`ndim >= 2` weights, excluding norm/embedding exceptions as appropriate) and non-decayed (`bias`, `LayerNorm`/`BatchNorm`/`RMSNorm` weights) groups for `AdamW`; bind scheduler step cadence explicitly (per optimizer step vs. per validation epoch).
5. **Implement Train & Eval Loops:** Enforce `model.train()` for training, `model.eval()` + `torch.inference_mode()` for validation/testing, `optimizer.zero_grad(set_to_none=True)`, exact gradient accumulation normalization (including final remainder window), `scaler.unscale_(optimizer)` before `clip_grad_norm_`, and `.item()` only when logging scalars.
6. **Add Atomic Safe Checkpointing:** Save pure tensor `state_dict`s and primitive metadata via temporary file + `os.replace`, and load with `weights_only=True` (default in PyTorch 2.6+).
7. **Verify Before Scaling:** Run an overfit-one-batch test, a 2-step checkpoint save/resume parity check, and a CPU/target-device smoke test before launching full training.

---

## Technical Implementation

For a complete, runnable end-to-end training script (including custom variable-length `collate_fn`, worker seeding, warmup+cosine schedule, AMP, gradient accumulation remainder flush, and resume logic), open [examples/production-training-loop.md](examples/production-training-loop.md).

### 1. Device-Agnostic `nn.Module` with Buffers and Raw Logits

```python
import torch
from torch import nn

class TabularOrPooledClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes),
        )
        # Track non-trainable statistics with the module's device & state_dict
        self.register_buffer("feature_mean", torch.zeros(in_dim), persistent=True)
        self.register_buffer("feature_std", torch.ones(in_dim), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.feature_mean) / self.feature_std.clamp_min(1e-6)
        return self.net(x_norm)  # Raw logits for nn.CrossEntropyLoss (NO softmax)
```

### 2. `AdamW` Parameter Groups (Excluding Biases & Norm Layers)

```python
def build_adamw_param_groups(
    model: nn.Module, weight_decay: float
) -> list[dict[str, object]]:
    decay, no_decay = [], []
    norm_types = (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm, nn.RMSNorm)
    norm_param_ids = {
        id(p) for m in model.modules() if isinstance(m, norm_types) for p in m.parameters(recurse=False)
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or id(param) in norm_param_ids:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
```

### 3. Modern AMP, Gradient Accumulation (Exact Remainder), and Unscaled Clipping

```python
use_amp = device.type == "cuda"
amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
use_fp16_scaler = use_amp and amp_dtype == torch.float16
scaler = torch.amp.GradScaler(device.type, enabled=use_fp16_scaler)

model.train()
optimizer.zero_grad(set_to_none=True)
num_batches = len(train_loader)
for step, (x, y) in enumerate(train_loader):
    window_start = (step // accum_steps) * accum_steps
    window_size = min(accum_steps, num_batches - window_start)
    x = x.to(device, non_blocking=(device.type == "cuda"))
    y = y.to(device, non_blocking=(device.type == "cuda"))

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        logits = model(x)
        loss = criterion(logits, y) / window_size

    scaler.scale(loss).backward()
    if (step + 1) % accum_steps == 0 or (step + 1) == num_batches:
        scaler.unscale_(optimizer)  # Mandatory before clipping under FP16
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()  # Per-step scheduler (e.g., warmup + cosine)
```

### 4. Atomic `weights_only=True` Checkpointing

```python
import os
from pathlib import Path

def save_checkpoint_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)  # Atomic rename on POSIX same-filesystem

# Store only state_dicts and primitive config/metrics so weights_only=True succeeds:
# ckpt = torch.load(path, map_location=device, weights_only=True)
```

---

## Validation & Quality Assurance

Run these mandatory checks before reporting a PyTorch pipeline ready:

1. **Overfit-One-Batch Sanity Test:** Freeze to 1–2 batches (disable dropout) and verify training loss drops near zero within 50–200 steps. Failure exposes label misalignment, detached tensors, wrong loss inputs, or broken optimizer wiring.
2. **Gradient & Parameter Coverage Check:** After one backward pass, assert every expected trainable parameter has `p.grad is not None`, finite norms (`torch.isfinite`), and zero unintended frozen weights.
3. **Eval Mode & Inference Determinism:** Verify two consecutive `model.eval()` + `torch.inference_mode()` passes produce identical outputs (confirming dropout/BatchNorm stats are frozen and no accidental state mutation occurs).
4. **Device & Edge-Batch Check:** Confirm a single batch runs on the target device with no CPU/GPU tensor mismatch, handles variable-length padded inputs without leaking pad tokens into loss (`ignore_index` / mask), and survives trailing remainder batches.
5. **Checkpoint Round-Trip Test:** Save mid-epoch/epoch checkpoint, reload into fresh `model`/`optimizer`/`scheduler`/`scaler` with `weights_only=True`, and confirm matching validation loss and resumed step counter.

---

## Failure Modes & Troubleshooting

See [references/pytorch-training-and-amp-checklist.md](references/pytorch-training-and-amp-checklist.md) for detailed diagnostics, tensor broadcasting traps, and `torch.compile` edge cases.

| Symptom | Root Cause | Fix |
|---|---|---|
| `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation` | In-place op (`+=`, `relu_`, `x[:, 0] = ...`) mutated an activation saved for backward | Replace with out-of-place op (`x = x + y`, `F.relu(x)`, `torch.cat`/masking) |
| Loss stalls around $\ln(C)$ or plateaus early | Applied `softmax`/`sigmoid` before `CrossEntropyLoss`/`BCEWithLogitsLoss`, or forgot `optimizer.zero_grad(set_to_none=True)` | Return raw logits from `forward()`; clear gradients cleanly every optimizer step |
| Validation metrics swing wildly or look worse than train | Forgot `model.eval()` (Dropout/BatchNorm still in train mode) or forgot `torch.inference_mode()` | Wrap validation in `model.eval()` and `with torch.inference_mode():` |
| FP16 gradients explode or clipping threshold behaves erratically | Called `clip_grad_norm_` before `scaler.unscale_(optimizer)` | Always call `scaler.unscale_(optimizer)` immediately prior to clipping |
| `ValueError: Expected more than 1 value per channel when training` | Final training batch has size 1 with `BatchNorm` | Set `drop_last=True` on training `DataLoader` (keep `drop_last=False` on val/test) |
| `RuntimeError: view size is not compatible with input tensor's size and stride` | Called `.view()` on a non-contiguous tensor (after `.transpose()`/`.permute()`) | Use `.reshape(...)` or `.contiguous().view(...)` |
| `UnpicklingError` on `torch.load` (PyTorch 2.6+) | Saved custom dataclass/object/Path in checkpoint under `weights_only=True` | Serialize only `state_dict`s and plain Python primitives (`dict`, `int`, `float`, `str`) |
| Silent `DataLoader` worker slowdown or `/dev/shm` `Bus error` | Excessive `num_workers`, `pin_memory=True` on CPU/MPS, or Python list refcount CoW bloat | Start `num_workers=2..4`, enable `pin_memory` only on CUDA, store arrays in NumPy/Arrow/memmap |

---

## Performance & Resource Optimization

- **Keep host-device syncs off the hot loop:** Avoid `.item()`, `.cpu()`, `print(loss)`, or `torch.cuda.synchronize()` every micro-step; accumulate GPU scalar loss tensors and call `.item()` once per logging interval.
- **DataLoader throughput:** On CUDA, combine `num_workers` (typically 2–8, benchmarked—not blindly `os.cpu_count()`), `pin_memory=True`, `persistent_workers=True`, and `.to(device, non_blocking=True)`.
- **Memory hygiene:** Use `optimizer.zero_grad(set_to_none=True)`, `torch.inference_mode()` for evaluation, and detach metrics before storing (`loss.detach()`). Never append tensors with `grad_fn` to Python lists across batches.
- **`torch.compile` discipline:** Move model to `device` first, verify eager convergence, then enable `torch.compile(model)` for stable-shape workloads. When saving compiled models, strip or access `model._orig_mod.state_dict()` so checkpoints stay portable to eager inference.

---

## Security, Privacy & Responsible Engineering

- **Safe deserialization:** Never load untrusted `.pt`/`.pth` checkpoints with `weights_only=False` (arbitrary code execution via Python `pickle`). Default to `weights_only=True` for training checkpoints and export `safetensors` when distributing weights.
- **Atomic writes:** Always write checkpoints to a sibling temp file and swap with `os.replace` so SIGTERM/OOM never destroys the last valid checkpoint.
- **Data & log hygiene:** Never log raw user text, PII, or credentials during training error dumps or sample inspections; mask identifiers in debug batches.
- **Reproducibility vs. determinism:** Seed Python, NumPy, PyTorch, and `DataLoader` workers (`worker_init_fn` + `Generator`), and explicitly disclose GPU non-determinism unless `torch.use_deterministic_algorithms(True)` is verified and benchmarked.

---

## Output Expectations

Every `pytorch-model-development` deliverable should provide:
1. **Verified runtime & hardware summary** (PyTorch version, resolved device, precision/AMP mode, and `DataLoader` settings).
2. **Modular, typed PyTorch code** (`Dataset`/`collate_fn`, `nn.Module`, optimizer/scheduler builder, train/val loop, atomic checkpoint save/load) free of deprecated `torch.cuda.amp.*` or hardcoded `.cuda()` calls.
3. **Verification evidence** (exact commands and observed outputs for overfit-one-batch, eval-mode parity, edge-batch/padding check, and `weights_only=True` resume test).
4. **Explicit limitations & handoffs** (e.g., remaining optimization tuning -> `neural-network-training-and-debugging`; memory scaling -> `hardware-aware-ml-training-and-inference`).

---

## References

- **Local Deep Reference:** Open [references/pytorch-training-and-amp-checklist.md](references/pytorch-training-and-amp-checklist.md) when tuning AMP precision (`BF16` vs `FP16` vs `FP32`), `AdamW` parameter groups, `DataLoader` workers/seeding, tensor/autograd pitfalls, `weights_only=True` checkpointing, or `torch.compile`.
- **Local Worked Example:** Open [examples/production-training-loop.md](examples/production-training-loop.md) for a complete, executable CPU/MPS/CUDA-portable training and validation script with variable-length `collate_fn`, gradient accumulation remainder handling, AMP, and atomic resume.
- **Official PyTorch Documentation:**
  - PyTorch Core Docs: https://pytorch.org/docs/stable/
  - Automatic Mixed Precision (`torch.amp`): https://pytorch.org/docs/stable/amp.html
  - Saving & Loading (`weights_only=True`): https://pytorch.org/docs/stable/notes/serialization.html
  - Data Loading & Worker Seeding: https://pytorch.org/docs/stable/data.html
  - Reproducibility Notes: https://pytorch.org/docs/stable/notes/randomness.html
  - `torch.compile` Troubleshooting: https://pytorch.org/docs/stable/torch.compiler_troubleshooting.html
