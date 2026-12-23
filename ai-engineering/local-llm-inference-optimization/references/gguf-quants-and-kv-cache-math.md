# GGUF Quantization, GQA KV-Cache Math & `llama.cpp` Reference

This reference provides the exact quantitative tables, formulas, performance physics, and modern `llama.cpp` CLI flags needed to size and tune local LLM deployments accurately across CPU-only, Apple Silicon Metal, and modest consumer GPU hardware.

---

## 1. GGUF Format & Pre-Flight Metadata Inspection

**GGUF (GGML Universal File, v3)** bundles model architecture metadata, tokenizer vocabulary/chat templates, and quantized tensor blocks into a single memory-mappable binary file. Before deploying an unfamiliar `.gguf` file:

1. **Verify integrity:** Compare the downloaded file's `sha256sum` against the model publisher's checksum.
2. **Inspect tensor architecture & KV-head geometry** directly from the GGUF header (do not guess `n_kv_heads` from older MHA formulas):
   ```bash
   # Inspect GGUF metadata via llama-cli dry load or gguf-dump (from llama.cpp gguf-py)
   llama-cli -m model.gguf -n 0 --verbose 2>&1 | grep -E "n_layer|n_head|n_head_kv|n_embd|file_type|chat_template"
   ```
   Look specifically for:
   - `llama.block_count` ($n_{\text{layers}}$)
   - `llama.attention.head_count_kv` ($n_{\text{kv\_heads}}$)
   - `llama.attention.key_length` ($d_{\text{head}}$, usually `n_embd / n_head`, e.g., `128`; note `Gemma-2-9B` uses `256`)
   - `general.file_type` (quantization scheme)
   - `tokenizer.chat_template` (Jinja template applied by `llama-server` on `/v1/chat/completions`)

---

## 2. Quantization Taxonomy: Legacy vs. K-Quants vs. IQ-Quants

Effective bits-per-weight (bpw) exceeds the nominal bit width because block scale factors are stored alongside weights and sensitive tensors (`token_embd`, `output`, some attention projections) are kept at higher precision.

| Quant | Family | Effective bpw | ~8B File Size (GiB) | Quality vs. FP16 (Perplexity) | `imatrix` Needed? | CPU vs. GPU Speed Characteristics | Recommended Role |
|---|---|---:|---:|---|---|---|---|
| `F16` | Full half | 16.00 | 14.96 | Baseline (0.00) | No | Slowest decode (4× bandwidth of Q4) | Reference / conversion source only |
| `Q8_0` | Legacy 8-bit | 8.50 | 7.95 | Virtually lossless (~+0.003) | No | Fast dequant; 2× memory of Q4 | High-RAM hosts needing near-FP16 fidelity |
| `Q6_K` | K-quant | 6.57 | 6.14 | Near-lossless (~+0.01–0.02) | No | Fast on modern CPU/GPU | Quality-critical local coding/analysis when RAM allows |
| `Q5_K_M` | K-quant | 5.68 | 5.31 | Very low loss (~+0.02–0.04) | No | Strong SIMD/GPU throughput | Best upgrade step above `Q4_K_M` if +0.8 GiB fits |
| `Q4_K_M` | **K-quant** | **4.85** | **4.53** | **Low loss (~+0.05–0.08)** | Optional | **Fastest well-rounded CPU & GPU default** | **Primary default sweet spot across hardware** |
| `Q4_K_S` | K-quant | 4.58 | 4.28 | Slightly higher than `Q4_K_M` | Optional | Fast; saves ~0.25 GiB on 8B | Tight 6 GB VRAM fits where `Q4_K_M` spills 1–2 layers |
| `IQ4_NL` | IQ-quant | 4.55 | 4.25 | Better than `Q4_0`, near `Q4_K_M` | Recommended | Lookup-table dequant; slower on pre-AVX2 CPUs | Good on GPU / Apple Silicon / AVX2+ CPUs |
| `IQ4_XS` | **IQ-quant** | **4.25** | **3.97** | **Matches/beats `Q4_K_S` per bit** | **Strongly rec.** | **~10–25% slower dequant on older CPUs; fast on GPU/Metal** | **Memory-tight 4-bit sweet spot (with `imatrix`)** |
| `Q3_K_M` | K-quant | 3.91 | 3.66 | Noticeable (~+0.20–0.35) | Recommended | Fast on CPU/GPU | Fallback only after task evaluation |
| `IQ3_M` | IQ-quant | 3.70 | 3.46 | Beats `Q3_K_M` at fewer bits | **Yes** | Heavier dequant overhead on weak CPUs | Last viable 3-bit tier for 14B on 8 GB VRAM (eval required) |
| `Q2_K` | K-quant | 3.00 | 2.81 | High degradation (~+0.6–1.2+) | Yes | Fast but severe reasoning/format loss | Avoid for production unless strictly verified |
| `IQ2_XXS` | IQ-quant | 2.10 | 1.96 | Severe degradation (~+1.5+) | **Mandatory** | Heavy dequant; frequent hallucination/repetition | Experimental only; prefer a smaller model at `Q4_K_M` |

### Practical Quantization Rules
1. **Default sweet spot:** Start with **`Q4_K_M`** (broadest CPU/GPU kernel speed) or **`IQ4_XS`** with `imatrix` (saves ~12% RAM/VRAM over `Q4_K_M` with minimal perplexity penalty).
2. **Parameter count vs. precision trade-off:** An 8B–14B model at `Q4_K_M` almost always outperforms a 3B–7B model at `Q8_0`/`F16` of the same memory footprint on reasoning and instruction following.
3. **Avoid sub-3.5 bpw (`Q2_*`, `IQ2_*`, `IQ3_XXS`) without task eval:** Perplexity increases nonlinearly below 4 bpw and hits **structured JSON compliance, tool calling, code syntax, and grounded abstention** hardest. Hand off to `llm-evaluation-and-benchmarking` before adopting any 3-bit or 2-bit quant.
4. **Hardware caveat on IQ-quants:** IQ formats use nonlinear codebook lookups. On GPUs (CUDA/Vulkan/Metal) and AVX2/AVX-512/NEON CPUs they perform well, but on older CPUs lacking AVX2 or on compute-heavy prompt prefill, benchmark `Q4_K_M` vs. `IQ4_XS` with `llama-bench` before committing.

### Generating an Importance Matrix (`llama-imatrix`) & Re-Quantizing
When quantizing from an FP16/BF16 GGUF yourself (especially for `IQ4_XS` or 3-bit targets), calibrate with a domain-representative text corpus (`calibration.txt`, ~100–500 chunks):
```bash
# 1. Collect activation importance statistics (run once per base model)
llama-imatrix -m model-f16.gguf -f calibration.txt -o model.imatrix --chunks 200 -ngl 0 -t 8

# 2. Quantize using the importance matrix
llama-quantize --imatrix model.imatrix model-f16.gguf model-IQ4_XS.gguf IQ4_XS
```

---

## 3. Exact Memory Budget & GQA KV-Cache Math

Never size a deployment by GGUF file size alone. Total host memory demand is:

$$\text{Memory}_{\text{total}} = \text{Weights} + \text{KV Cache} + \text{Compute Buffers} + \text{OS / Driver Overhead}$$

1. **Weights (bytes):**
   $$\text{Weights}_{\text{bytes}} \approx P \times \frac{\text{bpw}}{8}$$
   (For exact values when the file is already on disk, use `ls -lh model.gguf`.)

2. **KV Cache (bytes) — Grouped-Query Attention (GQA) Formula:**
   $$\text{KV}_{\text{bytes}} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times L_{\text{ctx\_per\_slot}} \times n_{\text{slots}} \times b_{\text{kv}}$$
   Where:
   - Factor `2` accounts for both Key (`K`) and Value (`V`) tensors.
   - $n_{\text{kv\_heads}}$ is the **KV head count**, NOT the query head count (modern GQA models like Llama-3.1-8B use $n_{\text{kv\_heads}} = 8$ vs. $n_{\text{heads}} = 32$, cutting KV cache by 4×; Qwen2.5-7B uses $n_{\text{kv\_heads}} = 4$, cutting it by 7×).
   - $L_{\text{total}} = L_{\text{ctx\_per\_slot}} \times n_{\text{slots}}$ is the total allocated KV token capacity.
   - $b_{\text{kv}}$ is effective bytes per KV element: **`2.0`** for `f16` (default), **`1.0625`** for `q8_0` (34 bytes / 32 elements, ~47% savings), **`0.5625`** for `q4_0` (18 bytes / 32 elements, ~72% savings).

### Reference GQA KV-Cache Footprints (GiB)

| Model | Geometry ($n_L \times n_{kv} \times d_h$) | Total Tokens ($L_{\text{total}}$) | KV `f16` (GiB) | KV `q8_0` (GiB) | KV `q4_0` (GiB) |
|---|---|---:|---:|---:|---:|
| **Qwen2.5-7B** | $28 \times 4 \times 128$ | 8,192 | 0.438 | 0.232 | 0.123 |
| **Qwen2.5-7B** | $28 \times 4 \times 128$ | 32,768 | 1.750 | 0.930 | 0.492 |
| **Qwen2.5-7B** | $28 \times 4 \times 128$ | 131,072 | 7.000 | 3.719 | 1.969 |
| **Llama-3.1-8B** | $32 \times 8 \times 128$ | 8,192 | 1.000 | 0.531 | 0.281 |
| **Llama-3.1-8B** | $32 \times 8 \times 128$ | 32,768 | 4.000 | 2.125 | 1.125 |
| **Llama-3.1-8B** | $32 \times 8 \times 128$ | 131,072 | **16.000** | 8.500 | 4.500 |
| **Qwen2.5-14B** | $48 \times 8 \times 128$ | 8,192 | 1.500 | 0.797 | 0.422 |
| **Qwen2.5-14B** | $48 \times 8 \times 128$ | 32,768 | 6.000 | 3.188 | 1.688 |
| **Llama-3.1-70B** | $80 \times 8 \times 128$ | 8,192 | 2.500 | 1.328 | 0.703 |
| **Llama-3.1-70B** | $80 \times 8 \times 128$ | 32,768 | 10.000 | 5.313 | 2.813 |

### Critical `llama-server` Context & Concurrency Rules
- **`--ctx-size` (`-c`) is the TOTAL KV pool across all `--parallel` (`-np`) slots.**
  - Passing `-c 32768 -np 4` gives **8,192 tokens per slot** (4.00 GiB FP16 KV on Llama-3.1-8B).
  - Wanting **32,768 tokens per slot across 4 slots** requires `-c 131072 -np 4` (**16.00 GiB FP16 KV** on Llama-3.1-8B — larger than a 16 GB machine's free RAM!).
- **KV quantization + Flash Attention coupling:** Passing `-ctv q8_0` or `-ctv q4_0` (quantizing the V cache) **requires Flash Attention enabled** (`-fa on` / `--flash-attn on`; verify exact flag syntax via `llama-server --help | grep flash-attn`).
- **Safe default:** `-ctk q8_0 -ctv q8_0` cuts KV RAM/VRAM nearly in half with negligible accuracy loss. Treat `q4_0` KV cache as opt-in after verifying long-context retrieval accuracy.
- **Compute buffers & OS overhead:** Reserve ~0.5–1.5 GiB for activation/compute scratchpads (scales with `-ub` micro-batch size and context length), ~0.5–0.8 GiB VRAM for display/CUDA/Vulkan driver context, and ~3–4.5 GiB host RAM for the OS.

---

## 4. Performance Physics: Prefill vs. Decode

LLM inference has two physically distinct regimes:

| Phase | Workload (`llama-bench` metric) | Bottleneck | What Accelerates It |
|---|---|---|---|
| **Prompt Processing (Prefill)** | Matrix–matrix multiply (`pp512`, `pp2048`) | **Compute-bound** (FLOPs / SIMD / tensor cores) | GPU offload (`-ngl`), larger `-b` / `-ub`, Flash Attention (`-fa`), AVX2/AVX-512/AMX/NEON, `-tb` (batch threads) |
| **Token Generation (Decode)** | Matrix–vector multiply (`tg128`) | **Memory-bandwidth-bound** (reads full active weights + KV cache *per token*) | Higher memory bandwidth (GDDR6 / unified memory / dual-channel DDR5), smaller quant (`Q4_K_M`/`IQ4_XS`), matching `-t` to **physical cores** |

### Decode Throughput Upper Bound

$$\text{tok/s}_{\text{decode}} \approx \frac{\eta \cdot \text{Memory Bandwidth (GB/s)}}{\text{Active Model Weights (GB)} + \text{Active KV Cache Read (GB)}}$$

Typical efficiency $\eta$ is ~0.65–0.75 on CPU RAM controllers and ~0.75–0.85 on GPU VRAM / Apple unified memory.

| Hardware Tier | Typical Peak Bandwidth | Practical 8B `Q4_K_M` (~4.9 GB) Decode Range |
|---|---:|---:|
| Single-channel DDR4 laptop | ~20–25 GB/s | ~2.5–3.5 tok/s |
| Dual-channel DDR4-3200 desktop/server | ~40–50 GB/s | ~5–8 tok/s |
| Dual-channel DDR5-5600 desktop | ~75–90 GB/s | ~10–14 tok/s |
| Apple Silicon M1 / M2 (base) | 68–100 GB/s | ~10–16 tok/s |
| Apple Silicon M2 / M3 Pro | 150–200 GB/s | ~22–32 tok/s |
| Modest discrete GPU (RTX 3060 / 4060, 8–12 GB) | 272–360 GB/s | ~45–65 tok/s |
| High-bandwidth GPU (RTX 3090 / 4090, 24 GB) | 936–1008 GB/s | ~130–170+ tok/s |

### Hybrid Offload (`-ngl`) Bottleneck Physics
When a model splits across GPU VRAM and CPU RAM ($f = \text{ngl} / n_{\text{layers}}$ offloaded):

$$t_{\text{token}} \approx \frac{f \cdot W_{\text{active}}}{\eta_{\text{gpu}} \cdot \text{BW}_{\text{vram}}} + \frac{(1 - f) \cdot W_{\text{active}}}{\eta_{\text{cpu}} \cdot \text{BW}_{\text{ram}}}$$

Because $\text{BW}_{\text{ram}}$ is 6–10× slower than $\text{BW}_{\text{vram}}$, **even 4 layers left on CPU (e.g., 28/32 layers offloaded on 6 GB VRAM) dominate decode latency**, capping speed around ~20–25 tok/s instead of ~55 tok/s—yet still giving a 4× speedup over pure CPU and massive prefill acceleration.

---

## 5. Modern `llama.cpp` Binary & CLI Flag Reference

Legacy binaries (`./main`, `./server`, `./quantize`) were renamed across modern `llama.cpp` builds:

| Legacy Name (Deprecated) | Modern Binary | Primary Role |
|---|---|---|
| `main` | `llama-cli` | Interactive / single-shot CLI inference and header inspection |
| `server` | `llama-server` | Production OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/embeddings`, `/health`) |
| `quantize` | `llama-quantize` | Convert FP16/BF16 GGUF to K-quants / IQ-quants |
| `imatrix` | `llama-imatrix` | Compute activation importance matrix for calibrated quantization |
| `perplexity` | `llama-perplexity` | Measure perplexity / KL divergence across quantizations |
| `llama-bench` | `llama-bench` | Reproducible `pp512` / `tg128` micro-benchmarking across flags |

### Key `llama-server` & `llama-bench` Flags
Always check your exact build's flags first (`llama-server --help`) because `llama.cpp` evolves rapidly:

| Flag | Long Form | Guidance |
|---|---|---|
| `-m <path>` | `--model` | Path to verified `.gguf` file |
| `-t <N>` | `--threads` | **Decode threads** — set to **physical CPU cores** (not hyperthreads; benchmark with `llama-bench`) |
| `-tb <N>` | `--threads-batch` | **Prefill threads** — can equal physical cores (or slightly higher on some Intel/AMD chips; verify via `pp512`) |
| `-ngl <N>` | `--gpu-layers` | Layers offloaded to GPU (`0` for CPU-only, `99` or `all` for full offload, `N` for partial hybrid offload) |
| `-c <N>` | `--ctx-size` | **Total** KV cache capacity across all `--parallel` slots |
| `-np <N>` | `--parallel` | Number of concurrent request slots (each slot receives `ctx-size / parallel` tokens) |
| `-b <N>` / `-ub <N>` | `--batch-size` / `--ubatch-size` | Logical prompt batch (default `2048`) & physical micro-batch (`512`; lower `-ub 256` to trim compute VRAM) |
| `-fa <mode>` | `--flash-attn` | Enable Flash Attention (`-fa on` / `--flash-attn on` in newer builds; older builds used bare `-fa`; `llama-bench` uses `-fa 1`) |
| `-ctk <type>` / `-ctv <type>` | `--cache-type-k` / `--cache-type-v` | KV cache precision (`f16`, `q8_0`, `q4_0`); `-ctv` below `f16` requires Flash Attention |
| `--mlock` | — | Locks weights in physical RAM to prevent OS paging (only use if safe RAM headroom exists; can freeze OS if tight) |
| `--no-mmap` | — | Disables memory-mapped file loading (slower startup, useful to verify true resident RAM or avoid NFS/slow-disk page faults) |
| `--numa <mode>` | — | Multi-socket servers: `distribute`, `isolate`, or `numactl` (critical on dual-socket Xeon/EPYC hosts) |
| `--host` / `--port` | — | Default to `--host 127.0.0.1` for local privacy; never bind `0.0.0.0` without authentication |
| `--api-key <key>` | — | Require `Authorization: Bearer <key>` on HTTP endpoints |
| `--metrics` | — | Expose Prometheus `/metrics` (KV usage, active slots, prompt/decode tok/s) for monitoring |
