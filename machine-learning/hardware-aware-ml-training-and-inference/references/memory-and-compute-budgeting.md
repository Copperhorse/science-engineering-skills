# Memory Budgeting, Compression, and Runtime Tuning Reference

Deep technical formulas, precision/optimizer tables, pruning realities, and ONNX Runtime / PyTorch optimization matrices for hardware-aware ML engineering.

---

## 1. Training Memory Budget Math (Never Guess VRAM)

Total peak GPU VRAM (or host RAM for CPU training) is the sum of **five distinct pools** plus allocator fragmentation headroom:

$$M_{\text{peak}} = \left(M_{\text{weights}} + M_{\text{grads}} + M_{\text{master}} + M_{\text{opt}} + M_{\text{act}} + M_{\text{overhead}}\right) \times (1 + \epsilon)$$

where $\epsilon \approx 0.10\text{–}0.15$ accounts for PyTorch's caching allocator fragmentation, and $M_{\text{overhead}} \approx 0.5\text{–}1.5\text{ GiB}$ covers the CUDA context, cuBLAS/cuDNN scratch workspaces, and runtime buffers. Always measure in **GiB** ($1024^3$ bytes) to match `nvidia-smi` and `torch.cuda.max_memory_allocated()`.

### 1.1 Static Parameter State by Precision & Optimizer

For a model with $P$ total parameters (all trainable):

| Training Configuration | Active Weights | Gradients | FP32 Master Copy | Optimizer States | Static Bytes / Param | 125M Model | 350M Model | 1B Model |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP32 + AdamW** | 4 B | 4 B | 0 B | 8 B ($m, v$) | **16 B** | 1.86 GiB | 5.22 GiB | 14.90 GiB |
| **AMP (BF16/FP16) + AdamW** | 2 B | 2 B* | 4 B | 8 B ($m, v$) | **16 B** *(18 B\*)* | 1.86 GiB | 5.22 GiB | 14.90 GiB |
| **Pure BF16 + AdamW** *(no master)* | 2 B | 2 B | 0 B | 8 B ($m, v$) | **12 B** | 1.40 GiB | 3.91 GiB | 11.18 GiB |
| **AMP + 8-bit AdamW** (`bitsandbytes`) | 2 B | 2 B | 4 B | 2 B ($m, v$ 8-bit) | **10 B** | 1.16 GiB | 3.26 GiB | 9.31 GiB |
| **Pure BF16 + 8-bit AdamW** | 2 B | 2 B | 0 B | 2 B ($m, v$ 8-bit) | **6 B** | 0.70 GiB | 1.96 GiB | 5.59 GiB |
| **FP32 + SGD (no momentum)** | 4 B | 4 B | 0 B | 0 B | **8 B** | 0.93 GiB | 2.61 GiB | 7.45 GiB |
| **FP32 + SGD + Momentum** | 4 B | 4 B | 0 B | 4 B ($m$) | **12 B** | 1.40 GiB | 3.91 GiB | 11.18 GiB |
| **AMP + SGD (no momentum)** | 2 B | 2 B | 4 B | 0 B | **8 B** | 0.93 GiB | 2.61 GiB | 7.45 GiB |
| **Frozen BF16 Base + 1% LoRA (AdamW)** | 2 B (base) | 2 B (1%) | 4 B (1%) | 8 B (1%) | **~2.14 B** | 0.25 GiB | 0.70 GiB | 1.99 GiB |

*\*Note on PyTorch AMP + AdamW:* In standard PyTorch `torch.amp.autocast`, model parameters remain FP32 (`4 B`), gradients are accumulated in FP32 (`4 B`), optimizer states occupy `8 B` (`16 B/param`), and `autocast` casts weights/activations to BF16/FP16 on the fly (leaving transient 2B cast tensors). Dedicated mixed-precision trainers (DeepSpeed/Megatron/FSDP) hold explicit 2B weights + 2B grads + 4B master + 8B states = `16 B/param` (or `18 B/param` if FP32 grad buffers are retained alongside FP16 grads). Either way, **never assume AMP reduces static AdamW parameter state below ~16 B/param**—AMP's main VRAM win is halving **activation** memory and accelerating Tensor Core GEMMs.

### 1.2 Why Parameter-Only Estimates Fail Catastrophically

- A **1B-parameter model in FP32** occupies `3.73 GiB` for weights alone, **not** `3.73 GiB` for training. With AdamW (`16 B/param`), static state alone is **14.90 GiB** before storing a single activation tensor or the CUDA context (~1 GiB). It will immediately OOM on an 8 GiB or 12 GiB GPU.
- Frozen layers or PEFT/LoRA (hand off adaptation setup to `transfer-learning-and-fine-tuning`) change the equation because gradients, master weights, and optimizer states scale only with $P_{\text{trainable}}$, not $P_{\text{total}}$.

---

## 2. Activation Memory & Gradient Checkpointing Math

Activations are intermediate tensors saved during the forward pass to compute backward gradients. Unlike static weights, activation memory scales directly with **micro-batch size $B$**, **sequence length $S$** (or spatial dimensions $H_{\text{img}} \times W_{\text{img}}$), **hidden width $H$**, and **depth $L$**.

### 2.1 Transformer Activation Formula (Korthikanti et al., 2022)

For a standard pre-norm Transformer layer with $a$ attention heads and activation element width $b_a$ (`4` bytes FP32, `2` bytes BF16/FP16):

$$M_{\text{act, layer}} \approx B \cdot S \cdot H \cdot (17 \cdot b_a) + B \cdot a \cdot S^2 \cdot (2.5 \cdot b_a)$$

In FP16/BF16 ($b_a = 2$), this simplifies to the standard rule of thumb:

$$M_{\text{act, layer}}^{\text{BF16/FP16}} \approx 34 \cdot B \cdot S \cdot H + 5 \cdot B \cdot a \cdot S^2 \quad \text{(bytes)}$$

- **With FlashAttention / PyTorch `F.scaled_dot_product_attention` (SDPA):** The $O(S^2)$ attention score and dropout mask tensors are fused in SRAM and never materialized in HBM, eliminating the $5 \cdot B \cdot a \cdot S^2$ term. This is critical for $S \ge 1024$.
- **With Activation / Gradient Checkpointing (`torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`):** Only the block input ($B \cdot S \cdot H \cdot b_a$) is retained per layer; inner tensors are recomputed layer-by-layer during backward:

$$M_{\text{act, ckpt}} \approx L \cdot (B \cdot S \cdot H \cdot b_a) + M_{\text{act, 1 layer}}$$

- **Trade-off:** Reduces activation VRAM by **70–90%** (often turning a 12 GiB activation footprint into < 1.5 GiB) at the cost of **~25–33% extra wall-clock step time** (one extra forward pass per checkpointed segment).

### 2.2 Convolutional Network (CNN) Activation Formula

For a CNN with $L$ feature-producing layers of output shape $(B, C_\ell, H_\ell, W_\ell)$:

$$M_{\text{act, CNN}} \approx \sum_{\ell=1}^{L} k_\ell \cdot B \cdot C_\ell \cdot H_\ell \cdot W_\ell \cdot b_a$$

where $k_\ell \in [1, 3]$ accounts for saved pre-activation, BatchNorm, and residual tensors. Early high-resolution layers dominate activation VRAM.

### 2.3 Micro-Batching & Gradient Accumulation Math

To keep an effective batch size $B_{\text{eff}} = B_{\text{micro}} \times K_{\text{accum}}$ while cutting activation memory by factor $K_{\text{accum}}$:

1. Divide the loss by $K_{\text{accum}}$ before `.backward()` so accumulated gradients match the mean gradient of $B_{\text{eff}}$.
2. Call `optimizer.step()` and `optimizer.zero_grad(set_to_none=True)` every $K_{\text{accum}}$ micro-batches (plus flush any trailing partial accumulation window at epoch end).
3. **BatchNorm caveat:** `nn.BatchNorm*` computes running statistics per micro-batch, NOT per accumulated batch. If $B_{\text{micro}} \le 4$, BatchNorm variance degrades accuracy—replace with `nn.GroupNorm`, `nn.LayerNorm`, or frozen pretrained BatchNorm layers.

---

## 3. Inference Memory & Compute Roofline

During inference under `torch.inference_mode()` (no gradients, no optimizer states, no autograd graph):

$$M_{\text{infer}} \approx P \cdot b_w + M_{\text{transient\_act}} + M_{\text{overhead}}$$

*(For autoregressive LLMs, KV cache grows as $2 \cdot L \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot S_{\text{ctx}} \cdot B \cdot b_{\text{kv}}$; hand off GGUF / `llama.cpp` KV-cache sizing to `local-llm-inference-optimization`.)*

### Compute-Bound vs. Memory-Bandwidth-Bound Regimes

Arithmetic intensity $I = \frac{\text{FLOPs}}{\text{Bytes moved from DRAM/HBM}}$ determines which optimization actually moves latency:

| Workload Regime | Typical Example | Bottleneck | What Actually Speeds It Up |
|---|---|---|---|
| **Memory-bandwidth-bound** (low $I$) | Batch=1 Linear/MLP/Transformer on CPU or GPU; small-batch decode | DRAM / HBM bandwidth (GB/s) | Weight quantization (FP32 $\to$ FP16/INT8 halves/quarters bytes read), operator fusion, structured pruning |
| **Compute-bound** (high $I$) | Large-batch CNNs, ViTs, batched encoder prefill ($B \ge 16$) | Peak FLOPs (TFLOP/s / TOPS) | Tensor Cores (BF16/FP16/INT8), AVX-512 VNNI / AMX, `torch.compile`, smaller backbone / distillation |
| **Host / Launch-bound** | Tiny models on fast GPU at batch=1, slow Python preprocessing | CPU overhead, kernel launch latency, PCIe transfers | `torch.compile(mode="reduce-overhead")` (CUDA graphs), ONNX Runtime C++ graph execution, vectorized preprocessing, pinned memory |

---

## 4. Compression Selection Matrix: Quantization, Pruning & Distillation

### 4.1 Precision & Quantization Matrix

| Method | Calibration Data? | Retraining? | Best Architectures / Hardware | Expected Speedup & Size Gain | Main Risk |
|---|---|---|---|---|---|
| **FP16 / BF16** | No | No | GPU (Tensor Cores), CPUs with AVX-512 BF16/AMX | 2x smaller; 1.5–3x faster on GPU | FP16 overflow on unbounded activations; no speedup on AVX2-only CPUs |
| **INT8 Dynamic PTQ** | No | No | `Linear` / Transformer / LSTM on **CPU** (AVX2, AVX-512 VNNI, ARM NEON) | ~3–4x smaller weights; 1.5–3x CPU latency drop | Minimal benefit for Conv-heavy CNNs; small dynamic-scaling overhead on tiny tensors |
| **INT8 Static PTQ** | Yes (100–1000 representative **train/val** samples) | No | Conv / CNN / Vision / Edge CPU & GPU (TensorRT / ORT) | ~4x smaller; 2–4x faster when INT8 kernels match ISA | Accuracy drop if activations have outliers or calibration set is unrepresentative |
| **QAT (Quantization-Aware Training)** | No (uses training set) | Yes (fine-tune) | Models where Static PTQ loses $> 1\%$ target metric | Matches Static INT8 speed with near-FP32 accuracy | Training compute cost; sensitive to learning rate and fake-quant placement |

**Hardware ISA check matters:** On x86 CPUs without AVX-512 VNNI (e.g., older AVX2), INT8 `QInt8` matmuls can saturate 16-bit intermediate accumulators (`U8S8` overflow caveats in ONNX Runtime unless `reduce_range=True` is set on legacy AVX2). Always benchmark latency **and** accuracy on the target CPU.

### 4.2 Structured vs. Unstructured Pruning Reality

| Dimension | Unstructured Pruning (e.g., `torch.nn.utils.prune.l1_unstructured`) | Semi-Structured 2:4 Sparsity (NVIDIA Ampere+) | Structured Pruning (channels, heads, FFN width, layers) |
|---|---|---|---|
| **What it removes** | Individual scalar weights scattered across matrices | Exactly 2 of every 4 contiguous weights | Entire conv filters, attention heads, MLP neurons, or blocks |
| **Tensor shape** | **Unchanged** (dense matrix filled with zeros) | Compressed 2:4 metadata format | **Strictly smaller** dense matrices |
| **Standard CPU / GPU speedup** | **~0% (often slower)** unless specialized sparse BLAS/kernels exist and sparsity $> 85\text{–}95\%$ | ~1.3–1.8x on supported GEMM shapes via cuSPARSELt / TensorRT | **Real 1.3–3x+ speedup** on every standard CPU and GPU |
| **Memory reduction** | None in dense storage (needs CSR/CSC compression) | ~1.5–1.8x weight memory reduction | Proportional reduction in both weights and activations |

**Rule:** Never claim "50% unstructured pruning halves latency." Use structured pruning or knowledge distillation when dense runtime speed is the goal.

### 4.3 Knowledge Distillation

When pruning or quantization alone cannot meet latency targets, train a compact student model ($S$) from a high-accuracy teacher ($T$):

$$\mathcal{L}_{\text{KD}} = \alpha \cdot \tau^2 \cdot \mathrm{KL}\!\left(\operatorname{softmax}(z_T / \tau) \;\|\; \operatorname{softmax}(z_S / \tau)\right) + (1 - \alpha) \cdot \mathcal{L}_{\text{CE}}(y, z_S)$$

Typical starting points: temperature $\tau \in [2, 4]$, weight $\alpha \in [0.5, 0.9]$. Always compare the distilled student against (a) the teacher and (b) the same student trained from scratch without distillation, on the held-out validation set.

---

## 5. ONNX Runtime Threading, `torch.compile`, and Batching Trade-offs

### 5.1 ONNX Runtime CPU Thread Configuration

| Setting | Single-Worker Latency-Sensitive Service | Multi-Worker Server ($W$ processes on $C_{\text{phys}}$ physical cores) | Why It Matters |
|---|---|---|---|
| `execution_mode` | `ORT_SEQUENTIAL` | `ORT_SEQUENTIAL` | `ORT_PARALLEL` adds thread-pool overhead and rarely helps linear sequential graphs |
| `intra_op_num_threads` | $C_{\text{phys}}$ (often optimal at 4–8; benchmark!) | $\max(1, \lfloor C_{\text{phys}} / W \rfloor)$ | Setting `0` (all logical CPUs) across $W$ workers causes severe OpenMP contention and tail-latency spikes |
| `inter_op_num_threads` | `1` | `1` | Keeps thread pools isolated inside operators |
| `graph_optimization_level` | `ORT_ENABLE_ALL` | `ORT_ENABLE_ALL` | Enables constant folding, Conv+BN fusion, Attention/LayerNorm fusion |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | Match `intra_op_num_threads` | Match `intra_op_num_threads` | Prevents PyTorch/NumPy/BLAS preprocessing from colliding with ORT worker threads |

**Physical vs. logical cores:** Hyper-threading (SMT) rarely accelerates dense GEMM kernels and often increases p99 jitter. Start by sweeping `intra_op_num_threads` across `{1, 2, 4, C_phys}` and pick the lowest p95/p99.

### 5.2 `torch.compile` Modes (PyTorch 2.x)

| Mode | Best For | Caveats |
|---|---|---|
| `default` | General GPU training & inference speedup with moderate compile time | Recompiles on shape changes unless `dynamic=True` |
| `reduce-overhead` | Small-batch GPU inference dominated by Python/kernel launch overhead (uses CUDA Graphs) | Higher memory footprint for graph capture; requires static tensor shapes |
| `max-autotune` | Fixed-shape production GPU inference where long startup compile is acceptable | Minutes of autotuning on first run; benchmark before adopting |
| *Skip `torch.compile`* | CPU-only edge/microservice deployment, highly dynamic control flow, short scripts | ONNX Runtime CPU usually beats PyTorch eager and avoids Inductor startup cost |

### 5.3 Dynamic Batching: Throughput vs. Tail Latency (p99)

| Batching Policy | Throughput (req/s) | p50 Latency | p99 Latency | When to Choose |
|---|---|---|---|---|
| `batch_size = 1` (no batching) | Low (underutilizes GPU/SIMD) | Lowest | Lowest | Strict real-time SLAs (e.g., $< 10\text{ ms}$), low QPS |
| Micro-batching (`max_batch=8–16`, `max_wait=2–5 ms`) | 3–6x higher on GPU | +1–3 ms | +5–10 ms | Production APIs balancing GPU cost and interactive SLA |
| Offline large batch (`batch_size=64–256`) | Peak hardware utilization | High | High | Asynchronous batch scoring pipelines |
