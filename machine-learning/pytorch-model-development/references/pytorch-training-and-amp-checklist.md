# PyTorch Training, AMP, DataLoader & Checkpointing Reference

Deep technical reference for `pytorch-model-development` targeting **PyTorch 2.5 / 2.6 / 2.7+**. Open this file when making precision, memory, `DataLoader`, autograd, `torch.compile`, or serialization decisions.

---

## 1. Tensor Operations, Broadcasting, Views & Autograd Pitfalls

### Contiguous Views vs. `reshape`
- `.transpose()`, `.permute()`, and strided slices (`x[:, ::2]`) return **non-contiguous** views sharing underlying storage.
- Calling `.view(...)` on a non-contiguous tensor raises `RuntimeError`. Prefer `.reshape(...)` (returns a zero-copy view when contiguous and copies only when needed), or call `.contiguous().view(...)` explicitly when you must guarantee contiguous memory before a custom kernel.
- Check contiguity with `tensor.is_contiguous()`.

### Broadcasting Safety Rules
Two shapes align from the **trailing** dimension leftward; dimensions are compatible when equal or `1`.
- **Silent bug trap:** Computing `loss = (preds - targets) ** 2` when `preds` has shape `(B, 1)` and `targets` has shape `(B,)` broadcasts to `(B, B)`—silently training on pairwise differences instead of elementwise errors.
- **Defensive habit:** Assert shapes explicitly at loss boundaries (`assert logits.shape == targets.shape` for regression/BCE, or `assert logits.ndim == 2 and targets.ndim == 1` for `CrossEntropyLoss`).

### In-Place Autograd Traps
PyTorch tracks tensor mutations via a version counter (`_version`). If an in-place operation modifies a tensor saved by the backward pass of another op, `.backward()` fails with:
`RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`.

| Pattern | Risk | Safe Replacement |
|---|---|---|
| `x += residual` | Mutates `x` in place; breaks skip connections or saved inputs | `x = x + residual` |
| `nn.ReLU(inplace=True)` / `x.relu_()` | Breaks if input `x` is also used in a residual branch or custom op | `nn.ReLU(inplace=False)` (default) |
| `x[:, 0] = 0` on active activations | Modifies tensor storage in place | `x = x.masked_fill(mask, 0.0)` or `torch.where(...)` |
| `h = h.detach()` mid-forward | Silently stops gradient flow without raising an error | Only `.detach()` when truncating BPTT, logging metrics, or freezing targets |

Use `with torch.autograd.detect_anomaly():` strictly during debugging (slow) to pinpoint the exact forward op whose saved tensor was modified or produced NaNs.

---

## 2. Clean `nn.Module` Design Rules

1. **Zero Hardcoded Devices:** Never write `.cuda()` or `device="cuda"` inside `__init__` or `forward`. Create auxiliary tensors using `x.new_zeros(...)`, `torch.zeros(..., device=x.device, dtype=x.dtype)`, or pre-registered buffers.
2. **State Registration (`register_buffer` vs. `nn.Parameter`):**
   - Trainable weights -> `nn.Parameter(tensor)` (included in `parameters()` and `state_dict()`).
   - Non-trainable state that must move with `.to(device)` and serialize in checkpoints (running stats, causal masks, positional encodings, feature normalizers) -> `self.register_buffer("name", tensor, persistent=True)`.
   - Ephemeral derived masks that should move with `.to(device)` but do not need checkpoint space -> `self.register_buffer("causal_mask", mask, persistent=False)`.
   - Plain Python attributes (`self.mask = torch.tril(...)`) are **not** moved by `model.to(device)` and cause device-mismatch crashes.
3. **Raw Logits Contract:**
   - Binary classification: return raw logits of shape `(B,)` or `(B, 1)` -> pass to `nn.BCEWithLogitsLoss()`. Never apply `torch.sigmoid` before the loss.
   - Multi-class classification: return raw logits of shape `(B, C)` -> pass to `nn.CrossEntropyLoss(label_smoothing=..., ignore_index=...)`. Never apply `F.softmax` or `F.log_softmax` before `CrossEntropyLoss` (which fuses `log_softmax` + `nll_loss` for numerical stability).
   - Apply `torch.sigmoid(logits)` or `torch.softmax(logits, dim=-1)` **only** at inference/metric time.

---

## 3. Automatic Mixed Precision (AMP): FP32 vs. BF16 vs. FP16

Use PyTorch's unified `torch.amp` API (`torch.amp.autocast(device_type=..., dtype=...)` and `torch.amp.GradScaler(device_type, enabled=...)`) rather than the deprecated `torch.cuda.amp.*` namespace.

| Precision | Dynamic Range (Exponent Bits) | Precision (Mantissa Bits) | Hardware Support | Needs `GradScaler`? | Best Use Case |
|---|---|---|---|---|---|
| **FP32** | 8 bits (~$10^{\pm 38}$) | 23 bits | All CPUs, CUDA, MPS | No (`enabled=False`) | Small models, CPU training, debugging numerical bugs, sensitive physics/FFT/cholesky layers |
| **BF16** | 8 bits (~$10^{\pm 38}$) | 7 bits | NVIDIA Ampere+ (SM 8.0+), modern CPUs (AVX-512/AMX), Apple Silicon MPS (newer PyTorch) | **No** (`enabled=False`) | **Default GPU mixed precision** on Ampere/Hopper/Blackwell—same range as FP32, no loss scaling needed |
| **FP16** | 5 bits (~$6\times 10^{-8}$ to $65504$) | 10 bits | NVIDIA Volta/Turing (SM 7.x), MPS | **Yes** (`enabled=True` on CUDA) | Older NVIDIA GPUs (T4, V100, RTX 20xx) lacking native BF16 Tensor Cores |

### Exact AMP + Gradient Clipping + Accumulation Protocol
1. Keep master weights and optimizer states in **FP32**. Only forward pass + loss computation run inside `torch.amp.autocast(...)`.
2. **Never** run `loss.backward()` inside `autocast`—PyTorch automatically runs backward ops in the matching dtype recorded by forward.
3. For gradient accumulation over $K$ micro-batches:
   - Divide each micro-batch loss by the **actual micro-batch count in the current accumulation window** (`window_size`), not blindly by $K$ when the final epoch window has fewer than $K$ batches (unless using `drop_last=True` and guaranteeing `len(loader) % K == 0`).
   - Alternatively, sum losses weighted by sample counts if micro-batch sizes vary (e.g., variable-length or final smaller batch).
4. **Mandatory Unscale Order (FP16):**
   ```python
   scaler.unscale_(optimizer)  # Unscales grads in-place; safe no-op if scaler is disabled
   torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
   scaler.step(optimizer)      # Skips optimizer.step() if inf/NaN found in grads
   scaler.update()             # Adjusts dynamic scale factor
   optimizer.zero_grad(set_to_none=True)
   ```
5. **Scheduler Order Under `GradScaler`:** When `scaler.step(optimizer)` skips a step due to FP16 overflow, the scale shrinks (`scaler.get_scale() < prev_scale`). Only call a per-step `scheduler.step()` when the optimizer step was **not** skipped:
   ```python
   scale_before = scaler.get_scale()
   scaler.step(optimizer)
   scaler.update()
   step_executed = (not scaler.is_enabled()) or (scaler.get_scale() >= scale_before)
   if step_executed:
       scheduler.step()
   ```
6. **Ops That Should Stay FP32:** Softmax/cross-entropy reductions, LayerNorm/RMSNorm, custom log-sum-exp, and custom loss accumulations—PyTorch autocast promotes most built-in reductions automatically, but wrap custom unstable blocks in `with torch.amp.autocast(device_type=device.type, enabled=False):` and cast inputs `.float()`.

---

## 4. Optimizers & Learning-Rate Schedulers

### Decoupled Weight Decay in `AdamW`
`AdamW` applies weight decay directly to parameters ($\theta \leftarrow (1 - \eta \lambda)\theta - \eta \hat{m}/\sqrt{\hat{v}}$) rather than coupling it into adaptive gradient variance (classic L2 in `Adam`).
- **Exclude from weight decay (`weight_decay=0.0`):**
  - All biases (`name.endswith(".bias")` or `param.ndim == 1`)
  - All normalization affine weights (`BatchNorm*`, `LayerNorm`, `GroupNorm`, `InstanceNorm*`, `RMSNorm`)
  - Often `Embedding` tables or learned positional embeddings depending on architecture (document your choice explicitly).
- **Apply weight decay (`weight_decay=1e-2` typical default, tuned to `1e-4..1e-1`):**
  - 2D+ linear, convolution, and attention projection weight matrices.
- **Fused AdamW on CUDA:** Pass `fused=(device.type == "cuda")` when all parameters are floating-point tensors on CUDA for faster optimizer steps with zero numerical penalty.

### Scheduler Cadence Cheat Sheet

| Scheduler | Step Cadence | Argument to `.step(...)` | Common Mistake |
|---|---|---|---|
| `SequentialLR` (`LinearLR` warmup -> `CosineAnnealingLR`) | **Per optimizer step** | None | Stepping once per epoch (warmup lasts 100s of epochs or never finishes) |
| `OneCycleLR` | **Per optimizer step** | None | Exceeding `total_steps` (raises `ValueError` after final step) |
| `CosineAnnealingLR` (epoch-indexed) | **Per epoch** | None | Setting `T_max` in steps while calling once per epoch |
| `ReduceLROnPlateau` | **Per validation epoch** | `val_metric` (scalar float) | Passing training batch loss or stepping every batch |

---

## 5. `Dataset` & `DataLoader` Engineering Checklist

### Map-Style `Dataset` vs. `IterableDataset`
- **Map-style (`torch.utils.data.Dataset`):** Implements `__len__` and `__getitem__(idx)`. Enables `shuffle=True`, `DistributedSampler`, weighted sampling, and exact progress bars. Default choice whenever indexable storage (Parquet/Arrow, HDF5, LMDB, memmap, directory of files) exists.
- **Streaming (`torch.utils.data.IterableDataset`):** Implements `__iter__`. Required for multi-terabyte sequential shards (WebDataset, object-store streams, Kafka/log replays).
  - **Critical Multi-Worker Rule:** Every worker runs `__iter__` independently. Without sharding by `torch.utils.data.get_worker_info()`, `num_workers=4` silently **duplicates your dataset 4x**!
  ```python
  worker_info = torch.utils.data.get_worker_info()
  if worker_info is not None:
      shards = shards[worker_info.id :: worker_info.num_workers]
  ```

### `DataLoader` Parameter Tuning Matrix

| Parameter | Recommended Setting | Caveats & Gotchas |
|---|---|---|
| `num_workers` | `0` while debugging; `2`–`4` baseline on Linux, benchmark up to `min(8, cpu_count)` | On Linux `fork`, Python lists/dicts in `Dataset` trigger refcount copy-on-write RAM growth—store metadata in NumPy/Arrow arrays or PyTorch tensors instead. Watch `/dev/shm` size inside Docker (`--shm-size=2g`). |
| `pin_memory` | `device.type == "cuda"` | Enables DMA async host-to-GPU copies when paired with `.to(device, non_blocking=True)`. Set `False` on CPU and MPS. |
| `persistent_workers` | `num_workers > 0` | Avoids tearing down and respawning worker processes at every epoch boundary. |
| `prefetch_factor` | Default (`2`) when `num_workers > 0`; raise to `4` only if I/O is bursty | Passing `prefetch_factor` when `num_workers == 0` raises `ValueError`. |
| `drop_last` | `True` for training when using `BatchNorm`; `False` for validation/test | Never set `drop_last=True` on validation/test sets—you silently discard evaluation examples. |
| `worker_init_fn` + `generator` | Always set for reproducible multi-worker pipelines | Seed `random` and `np.random` inside each worker using `worker_seed = torch.initial_seed() % 2**32`; pass a seeded `torch.Generator()` to `DataLoader(..., generator=g)`. |

### Variable-Length Sequences (`collate_fn`)
Use `torch.nn.utils.rnn.pad_sequence(..., batch_first=True, padding_value=pad_id)` and return explicit `lengths` or a boolean `attention_mask` (`True` = valid token, or follow module convention—document it!). Always pass `ignore_index=pad_label_id` to `CrossEntropyLoss` or mask padded positions before reducing loss so padding never dilutes gradients.

---

## 6. Safe Checkpointing (`weights_only=True`) & Atomic Writes

### PyTorch 2.6+ Breaking Change
Starting in **PyTorch 2.6**, `torch.load(path)` defaults to `weights_only=True` (previously `False`), blocking arbitrary Python `pickle` deserialization.
- **Do save:** Pure `state_dict()` mappings (`model`, `optimizer`, `scheduler`, `scaler`), plain Python primitives (`int`, `float`, `str`, `bool`, `list`, `dict`), and standard tensors.
- **Do NOT save directly in checkpoints:** Custom classes, dataclasses, `argparse.Namespace`, `pathlib.Path` objects, or lambdas—convert config dataclasses via `dataclasses.asdict(cfg)` with string paths first.
- **Weight distribution:** For inference/public sharing, prefer `safetensors.torch.save_file` / `load_file` (zero pickle execution, fast memory-mapped loading).

### Atomic Checkpoint Pattern
Writing directly to `best.pt` leaves a truncated, unreadable file if the job hits a wall-clock timeout, OOM, or preemption mid-write:
1. Write to a sibling temp file in the **same directory** (guarantees same filesystem so rename is atomic): `tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")`.
2. Call `torch.save(payload, tmp)`.
3. Call `os.replace(tmp, path)`.
4. For resumability, keep both `last.pt` (every epoch or $N$ steps) and `best.pt` (updated only when validation metric strictly improves).

---

## 7. Device Portability & `torch.compile` Caveats

### Device Selection Helper
```python
def resolve_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
```
- **MPS caveats (Apple Silicon):** Some ops fall back to CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1`), `float64` is unsupported on MPS, and `pin_memory=True` is not beneficial. Test explicitly if targeting macOS.

### `torch.compile` Checklist
- **Order of operations:** Move `model.to(device)` **before** `torch.compile(model)`.
- **Dynamic shapes:** Variable sequence lengths cause repeated recompilations (and latency cliffs) unless you pad to bucketed multiples (e.g., multiples of 16/64) or pass `dynamic=True`.
- **State-dict key prefix:** A compiled model wraps the original module as `compiled_model._orig_mod` and prefixes keys in `compiled_model.state_dict()` with `_orig_mod.`. Save `(model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict()` so eager inference loads seamlessly.
- **When to skip:** Debugging new models, very short runs (<1–2 minutes where compile time exceeds savings), heavy Python control flow / data-dependent branching causing constant graph breaks.
