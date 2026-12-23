---
name: hardware-aware-ml-training-and-inference
description: Audit CPU, RAM, GPU VRAM, and storage constraints before choosing ML architectures, training plans, or inference runtimes. Covers explicit training and inference memory math (weights, gradients, optimizer states, activations), AMP, gradient checkpointing, micro-batching, PTQ/QAT quantization, structured vs. unstructured pruning, distillation, ONNX Runtime tuning, torch.compile, and PyTorch profiling. Use when fitting models into constrained VRAM/RAM, diagnosing OOMs, cutting CPU/GPU inference latency, or evaluating CPU vs. GPU feasibility. Not for GGUF/llama.cpp LLM serving (use local-llm-inference-optimization) or LoRA/QLoRA adaptation recipes (use transfer-learning-and-fine-tuning).
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: machine-learning
---

# Hardware-Aware ML Training & Inference

Engineer ML training and inference pipelines to fit real compute, memory, latency, and cost envelopes. Never propose a model size, batch size, or compression tactic without auditing hardware first and computing the explicit memory budget.

## 1. Purpose & Scope

This skill governs hardware feasibility analysis, RAM/VRAM budgeting, memory-saving training schedules, model compression, runtime acceleration (PyTorch 2.x & ONNX Runtime), and accurate CPU/GPU profiling.

**Explicit handoffs to adjacent skills:**
- **GGUF, `llama.cpp`, `llama-server`, K/IQ quants, LLM KV-cache sizing** $\to$ hand off to `local-llm-inference-optimization`.
- **LoRA / QLoRA / SFT fine-tuning workflows** $\to$ hand off to `transfer-learning-and-fine-tuning` once memory math shows full fine-tuning exceeds VRAM.
- **Core `Dataset`/`DataLoader`/checkpointing code** $\to$ `pytorch-model-development`.
- **Vanishing/exploding gradients or convergence bugs (not OOM/AMP overflow)** $\to$ `neural-network-training-and-debugging`.
- **Tabular baselines when DL is unjustified for hardware** $\to$ `ml-problem-framing-and-baselines` or `scikit-learn-model-development`.
- **FastAPI/Docker serving, autoscaling, drift monitoring** $\to$ `model-serving-and-monitoring`.
- **Benchmark fairness & Pareto claim audits** $\to$ `scientific-methodology-reviewer`.

## 2. When to Activate

Activate when the user needs to:
- Determine whether a training or inference job fits in specific GPU VRAM or host RAM (e.g., 6–16 GiB GPU, CPU-only container, laptop).
- Resolve CUDA OOMs or host RAM exhaustion without blindly shrinking capacity.
- Cut production CPU or GPU inference latency (`p50`/`p95`/`p99`) via ONNX Runtime, quantization, structured pruning, distillation, or `torch.compile`.
- Profile slow training loops (DataLoader/CPU stalls vs. GPU kernel time).

Do **not** activate for pure tabular feature engineering, SQL tuning, or standalone `llama.cpp`/GGUF deployment.

## 3. Prerequisites & Mandatory Hardware Audit

Run a hardware and runtime audit **before** recommending any architecture, precision, or batch size:

```bash
lscpu | grep -E "Model name|Core\(s\)|Thread\(s\)|Flags"   # Physical cores & AVX2/AVX-512/VNNI/NEON
free -h && df -h .                                         # System RAM & disk headroom
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv 2>/dev/null || echo "No NVIDIA GPU"
python3 -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
python3 -c "import onnxruntime as ort; print('ort:', ort.__version__, 'providers:', ort.get_available_providers())" 2>/dev/null || true
```

Record **physical cores** (not just logical vCPUs), **CPU SIMD ISA** (`avx2`, `avx512_vnni`, `amx`, ARM `asimddp`), **free RAM**, **GPU compute capability & VRAM** (Ampere+ for native BF16/TF32), **PCIe/disk speed**, and **target SLA / power / cost limits**.

## 4. Decision-Making Framework

### 4.1 Training Memory Budget Math (Never Guess VRAM)

Total peak training memory (in GiB, $1024^3$ bytes) has five components plus ~10–15% allocator fragmentation margin:

$$M_{\text{peak}} = \left(M_{\text{weights}} + M_{\text{grads}} + M_{\text{master}} + M_{\text{opt}} + M_{\text{act}} + M_{\text{overhead}}\right) \times 1.15$$

- **Weights:** $P \times b_w$ (`4 B` FP32, `2 B` FP16/BF16).
- **Gradients:** $P_{\text{train}} \times b_g$ (`4 B` FP32, `2 B` FP16/BF16).
- **Optimizer states:**
  - **FP32 AdamW** or **AMP AdamW** (2B weights + 2B grads + 4B FP32 master + 4B $m$ + 4B $v$): **~16 bytes/param** (18 B if separate FP32 grads are retained).
  - **SGD w/o momentum:** **8 bytes/param** (`12 B/param` with momentum).
  - **8-bit AdamW** (`bitsandbytes`): **~6–10 bytes/param** (6 B pure BF16 weights + 2B grads + 2B 8-bit states; ~10 B with FP32 master copy).
- **Activations:** Scales with micro-batch $B$, sequence length $S$, hidden size $H$, and layers $L$ (for Transformers in BF16/FP16: $\approx L(34 B S H + 5 B a S^2)$ bytes; FlashAttention/SDPA removes the $S^2$ term; gradient checkpointing cuts activations by **70–90%** at **~25–33% compute cost**).
- **Framework / CUDA context overhead:** **0.5–1.5 GiB**.

> **Calculator & Deep Tables:** Run [scripts/estimate_memory.py](scripts/estimate_memory.py) whenever sizing a model for a concrete VRAM/RAM budget. Open [references/memory-and-compute-budgeting.md](references/memory-and-compute-budgeting.md) when comparing optimizer byte tables, CNN/Transformer activation formulas, pruning realities, or ONNX threading rules.

### 4.2 Optimization Lever Selection Matrix

| Goal / Constraint | Primary Lever | Suitable When | Unsuitable / Avoid When | Alternative |
|---|---|---|---|---|
| **Activations exceed VRAM** | Micro-batching + grad accumulation + `checkpoint` + SDPA | Transformer/CNN training with large $B$ or $S$ | $B_{\text{micro}} \le 4$ with `BatchNorm` (breaks batch stats) | Replace `BatchNorm` with `GroupNorm`/`LayerNorm`; shorter $S$ |
| **Static weights + optimizer exceed VRAM** | AMP BF16 + 8-bit AdamW, or frozen backbone / LoRA | Training $> 300\text{M}$ params on 8–16 GiB GPU | Full pretraining from scratch with zero base weights | Smaller model, QLoRA (`transfer-learning-and-fine-tuning`), or CPU/GBDT |
| **GPU compute / bandwidth slow** | `torch.amp.autocast` (BF16/FP16) + `torch.compile` | Ampere+ GPU, steady tensor shapes, repeated steps | Highly dynamic control flow or short 1-off scripts | Eager AMP + fused AdamW (`fused=True`) |
| **CPU latency too high (Transformer/MLP)** | ONNX Runtime (`ORT_ENABLE_ALL`) + **Dynamic INT8** + thread pinning | `Linear`/Attention-heavy models on AVX2/AVX-512/NEON | Conv-heavy CNNs (dynamic INT8 skips Conv layers) | **Static INT8 PTQ** (with calibration data) |
| **CPU/Edge latency too high (CNN)** | ONNX Runtime + **Static INT8 PTQ** | Representative calibration set available (no test leakage) | PTQ drops metric $> 1\%$ due to activation outliers | **QAT** (quantization-aware training) |
| **Model still too slow after INT8** | **Structured pruning** (heads/channels/layers) or **Knowledge Distillation** | Need genuine dense FLOP/latency cuts on standard hardware | Never use unstructured magnitude pruning expecting dense CPU speedup | Distill compact student or switch to tabular/linear baseline |

## 5. Step-by-Step Workflow

1. **Audit Hardware:** Run the Section 3 commands. Never skip checking physical core count, SIMD flags, RAM, and GPU BF16 support.
2. **Compute Memory Budget First:** Execute `python3 scripts/estimate_memory.py --params ... --vram-gb ...` to get a `FEASIBLE` / `TIGHT` / `INFEASIBLE` verdict before writing training code.
3. **Select Minimal Feasible Architecture:** Apply Ponytail minimalism—if a linear/GBDT model on CPU meets the objective, avoid deep learning overhead entirely.
4. **Profile the Baseline:** Measure baseline accuracy, peak memory (`torch.cuda.max_memory_allocated()`), and latency (`p50`/`p95`/`p99`) with warmup + synchronization before changing anything.
5. **Apply Targeted Optimizations (One Lever at a Time):**
   - *Training:* Enable SDPA/FlashAttention $\to$ AMP BF16/FP16 $\to$ micro-batch + grad accumulation $\to$ activation checkpointing $\to$ 8-bit AdamW / PEFT.
   - *Inference:* `torch.inference_mode()` $\to$ ONNX export + parity check $\to$ ORT thread pinning $\to$ Dynamic/Static INT8 (or FP16 on GPU) $\to$ structured pruning / distillation.
6. **Verify Parity & Regression Gates:** Confirm validation quality, subgroup metrics, peak RAM/VRAM, and `p95`/`p99` under realistic concurrency before shipping.

## 6. Technical Implementation

### 6.1 Memory-Efficient PyTorch 2.x Training Step (AMP + Checkpointing + Grad Accumulation)

```python
import torch
from torch.utils.checkpoint import checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

accum_steps = 4
optimizer.zero_grad(set_to_none=True)
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()

for step, (x, y) in enumerate(train_loader, start=1):
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        # Wrap heavy encoder blocks inside forward() via: checkpoint(block, h, use_reentrant=False)
        logits = model(x)
        loss = criterion(logits, y) / accum_steps

    scaler.scale(loss).backward()
    if step % accum_steps == 0 or step == len(train_loader):
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

if device.type == "cuda":
    print(f"Peak allocated VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
```

### 6.2 Accurate Profiling & Synchronized Benchmarking

Never time GPU operations with raw `time.time()`—CUDA kernels execute asynchronously. Always warm up, synchronize before and after timing, and profile with `torch.profiler` to distinguish DataLoader stalls from GPU kernels:

```python
import time, numpy as np, torch
from torch.profiler import ProfilerActivity, profile

def benchmark_inference(fn, warmup: int = 15, iters: int = 100, is_cuda: bool = False) -> dict[str, float]:
    with torch.inference_mode():
        for _ in range(warmup):
            _ = fn()
        if is_cuda:
            torch.cuda.synchronize()
        times_ms = []
        for _ in range(iters):
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = fn()
            if is_cuda:
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms)
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)), "p99_ms": float(np.percentile(arr, 99))}

# Pinpoint CPU data-loading stalls vs CUDA kernel time (short 3-5 step trace)
activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
with profile(activities=activities, record_shapes=True, profile_memory=True) as prof:
    _ = model(sample_batch)
print(prof.key_averages().table(sort_by="self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total", row_limit=12))
```

> **Complete ONNX Export + INT8 CPU Workflow:** Open [examples/onnx-quantization-and-benchmark.md](examples/onnx-quantization-and-benchmark.md) when exporting a PyTorch model to ONNX, applying dynamic INT8 quantization, tuning `intra_op_num_threads` / `inter_op_num_threads`, and verifying accuracy + `p50`/`p95`/`p99` latency parity.

## 7. Validation & Quality Assurance

- **Numeric parity before compression:** Verify ONNX FP32 matches PyTorch `torch.inference_mode()` (`np.testing.assert_allclose(rtol=1e-3, atol=1e-4)`) and passes `onnx.checker.check_model`.
- **Task metric retention:** Evaluate quantized/pruned/distilled models on the **held-out validation set** (never only synthetic random tensors); define an explicit degradation budget (e.g., $\Delta\text{F1} \le 0.5\%$) before accepting compression.
- **Measured memory vs. estimate:** Compare `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` (or container RSS via `/proc/self/status`) against the `scripts/estimate_memory.py` projection.
- **Concurrency realism:** Benchmark under target worker count $W$ and request arrival rate; single-request benchmarks hide thread contention and tail-latency (`p99`) collapse.

## 8. Failure Modes & Troubleshooting

| Symptom | Root Cause | Verified Fix |
|---|---|---|
| **CUDA OOM despite weights < 50% VRAM** | Optimizer states (~16 B/param for AdamW), uncheckpointed activations, or retained computation graph (storing `loss` instead of `loss.item()`) | Run `estimate_memory.py`; detach logged scalars; enable AMP + `checkpoint(..., use_reentrant=False)` + micro-batching |
| **NaN loss under AMP FP16** | FP16 exponent range overflow (`max ~65504`) or missing `GradScaler` | Prefer `torch.bfloat16` on Ampere+; otherwise use `torch.amp.GradScaler("cuda")` and gradient clipping |
| **50% pruned model has 0% CPU speedup** | Unstructured pruning zeros entries inside dense tensors; dense GEMM still computes them | Replace with structured pruning (channels/heads/layers), distillation, or ONNX INT8 quantization |
| **Huge CPU `p99` spikes in multi-worker API** | OpenMP / ORT thread oversubscription (`intra_op_num_threads=0` across $W$ workers) | Set `intra_op_num_threads = max(1, physical_cores // W)`, `inter_op_num_threads = 1`, `ORT_SEQUENTIAL`, matching `OMP_NUM_THREADS` |
| **GPU utilization < 30% during training** | CPU preprocessing / DataLoader I/O bottleneck | Inspect `torch.profiler`; tune `num_workers`, `pin_memory=True`, `persistent_workers=True`, pre-tokenize/cache on SSD |
| **Suspiciously fast 0.1 ms GPU benchmark** | Asynchronous CUDA kernel launch measured without synchronization | Wrap timing with untimed warmup + `torch.cuda.synchronize()` before start and end timestamps |

## 9. Performance & Resource Optimization

- **Check regime first:** Batch=1 CPU/GPU inference is usually **memory-bandwidth-bound** (weight quantization wins most); large-batch training is **compute-bound** (Tensor Cores, BF16, `torch.compile` win most). See [references/memory-and-compute-budgeting.md](references/memory-and-compute-budgeting.md).
- **Dynamic batching trade-off:** Batching raises throughput (items/sec) by amortizing weight reads, but adds queue wait time to `p95`/`p99`. Cap `max_wait_ms` strictly below your SLA headroom.
- **DataLoader hygiene:** Avoid `num_workers > physical_cores` (RAM duplication across forked workers); use `zero_grad(set_to_none=True)` and avoid unnecessary `.cpu()`/`.item()` syncs inside inner loops.

## 10. Security, Privacy & Responsible Engineering

- **Safe deserialization:** Load PyTorch checkpoints with `torch.load(..., weights_only=True)` (PyTorch 2.6+ default) or `safetensors`. Never deserialize untrusted `pickle` checkpoints or unverified ONNX custom-operator shared libraries.
- **Calibration data governance:** Never use the held-out test set (data leakage) or raw unredacted PII records as static PTQ calibration data; use a small, scrubbed sample from training/validation data.
- **Compression fairness check:** Quantization and pruning can disproportionately degrade minority subgroups or rare classes even when aggregate accuracy drops $< 0.3\%$. Always verify per-subgroup metrics before deployment.

## 11. Output Expectations

Every hardware-aware optimization plan or benchmark deliverable must report:
1. **Hardware Audit Summary:** CPU model/physical cores/SIMD ISA, RAM, GPU model/VRAM/BF16 capability, library versions.
2. **Itemized Memory Budget (GiB):** Weights, gradients, optimizer states, activations, runtime overhead, safety margin, and explicit feasibility verdict.
3. **Baseline vs. Optimized Table:** Exact commands/configs, model size (MB), peak RAM/VRAM (GiB), `p50`/`p95`/`p99` latency (ms), throughput (samples/sec), and held-out validation metric delta.
4. **Explicit Trade-offs & Assumptions:** Compute overhead (e.g., checkpointing), quantization tolerance, unverified hardware differences, and handoffs if another skill owns the next stage.

## 12. References

**Bundled local resources:**
- [references/memory-and-compute-budgeting.md](references/memory-and-compute-budgeting.md) — Open for exact precision/optimizer byte tables, Transformer/CNN activation math, roofline analysis, structured vs. unstructured pruning comparisons, and ONNX Runtime / `torch.compile` tuning matrices.
- [examples/onnx-quantization-and-benchmark.md](examples/onnx-quantization-and-benchmark.md) — Open for a complete, executable PyTorch $\to$ ONNX export, dynamic INT8 quantization, parity validation, and CPU `p50`/`p95`/`p99` benchmark script.
- [scripts/estimate_memory.py](scripts/estimate_memory.py) — Run via CLI to calculate training or inference GiB budgets and verify VRAM/RAM feasibility before provisioning or coding.

**Verified official documentation:**
- PyTorch Automatic Mixed Precision (`torch.amp`): https://pytorch.org/docs/stable/amp.html
- PyTorch Activation Checkpointing (`torch.utils.checkpoint`): https://pytorch.org/docs/stable/checkpoint.html
- PyTorch Profiler (`torch.profiler`): https://pytorch.org/docs/stable/profiler.html
- PyTorch `torch.compile`: https://pytorch.org/docs/stable/torch.compiler.html
- ONNX Runtime Performance Tuning & Quantization: https://onnxruntime.ai/docs/performance/tune-performance/threading.html and https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- Korthikanti et al. (2022), *Reducing Activation Recomputation in Large Transformer Models* (activation memory derivation): https://arxiv.org/abs/2205.05198
