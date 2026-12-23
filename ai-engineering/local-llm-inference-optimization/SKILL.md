---
name: local-llm-inference-optimization
description: Size, quantize, benchmark, and serve local LLMs using GGUF and modern llama.cpp (llama-server, llama-cli, llama-bench, llama-quantize, llama-imatrix) on CPU-only Linux/macOS, Apple Silicon Metal, or modest 4-12 GB consumer GPUs without assuming CUDA. Use when selecting K-quants (Q4_K_M, Q5_K_M, Q6_K) vs imatrix IQ-quants (IQ4_XS, IQ3_M), calculating exact weight + GQA KV-cache + compute-buffer budgets, resolving context/parallel OOMs with KV quantization (-ctk/-ctv) and Flash Attention (-fa), tuning physical CPU threads (-t), partial GPU layer offload (-ngl), mmap/mlock, or NUMA, and serving hardened OpenAI-compatible endpoints with JSON schema/grammar constraints. Hand off LoRA/QLoRA fine-tuning to transfer-learning-and-fine-tuning, end-to-end accuracy/faithfulness evaluation across quants to llm-evaluation-and-benchmarking, and PyTorch/ONNX classic ML sizing to hardware-aware-ml-training-and-inference.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: ai-engineering
---

# Local LLM Inference Optimization (GGUF & `llama.cpp`)

## 1. Purpose & Scope

Deploy open-weight LLMs locally with predictable memory footprints, honest latency/throughput expectations, and production-grade serving hygiene across **CPU-only hosts, Apple Silicon unified memory, and modest 4–12 GB discrete GPUs**. Never assume CUDA is available, and never recommend a model size or context window without calculating the full memory and bandwidth budget first.

### Explicit Scope Boundaries & Handoffs
| When You Need To... | Hand Off To |
|---|---|
| Quantify task accuracy, hallucination, or abstention drop across quantizations | `llm-evaluation-and-benchmarking` |
| Wire multi-step tool calling, retries, citations, or agent workflows on top of `/v1/chat/completions` | `llm-application-and-agent-engineering` |
| Fine-tune or merge LoRA/QLoRA adapters prior to GGUF conversion | `transfer-learning-and-fine-tuning` |
| Budget non-LLM PyTorch/ONNX training or classic ML inference hardware | `hardware-aware-ml-training-and-inference` |
| Build chunking, hybrid BM25/dense indexing, or reranking upstream of local generation | `rag-and-retrieval-engineering` / `retrieval-evaluation-and-reranking` |
| Audit benchmark fairness or comparative latency/quality claims before publication | `scientific-methodology-reviewer` |

---

## 2. When to Activate

- Sizing a local 3B–32B+ GGUF model for a 8–32 GB RAM CPU-only box, Apple Silicon laptop, or 4–12 GB VRAM GPU.
- Selecting between K-quants (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`) and `imatrix`-calibrated IQ-quants (`IQ4_XS`, `IQ4_NL`, `IQ3_M`).
- Diagnosing startup OOMs, severe disk swap thrashing, or sudden slowdowns after raising `--ctx-size` or `--parallel`.
- Tuning `llama-server` flags (`-t`, `-tb`, `-ngl`, `-c`, `-np`, `-ctk`, `-ctv`, `-fa`, `-b`, `-ub`, `--mlock`, `--numa`).
- Running reproducible `llama-bench` sweeps (`pp512` / `tg128`) or standing up a local OpenAI-compatible API with JSON schema/GBNF grammar constraints.

---

## 3. Prerequisites & Initial Inspection

Before downloading weights or proposing launch flags, inspect the exact host hardware, binary versions, and model geometry:

1. **Inspect CPU topology, SIMD, RAM, and GPU/VRAM** (do not confuse logical hyperthreads with physical cores):
   ```bash
   # Linux hardware & SIMD check (use sysctl hw.physicalcpu hw.memsize on macOS)
   lscpu | grep -E "Model name|Core\(s\) per socket|Thread\(s\) per core|NUMA"
   lscpu | grep -oE "avx2|avx512f|amx_tile|neon" | sort -u
   free -h
   nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv 2>/dev/null || \
     rocm-smi --showmeminfo vram 2>/dev/null || echo "No discrete CUDA/ROCm GPU detected"
   ```
2. **Verify modern `llama.cpp` binaries & flag syntax:** Modern builds replaced legacy `main` and `server` with **`llama-cli`** and **`llama-server`** (plus `llama-bench`, `llama-quantize`, `llama-imatrix`). Always inspect `--help` because `-fa` changed from a bare boolean flag to `-fa on|off|auto` in newer builds:
   ```bash
   llama-server --version
   llama-server --help | grep -E "flash-attn|cache-type|parallel|gpu-layers"
   ```
3. **Run the zero-dependency memory & bandwidth estimator first:** Execute [scripts/estimate_gguf_memory.py](scripts/estimate_gguf_memory.py) before downloading multi-GB GGUF files to verify weights, GQA KV cache, safe `-ngl`, and decode speed ceiling.

---

## 4. Decision-Making Framework

### Hardware Placement & Quantization Strategy
| Host Profile | Viable Model Tier | Default Quant | Placement (`-ngl`) | Expected Decode Regime |
|---|---|---|---|---|
| **8–16 GB RAM, CPU-only** | 3B–8B (14B only on 16 GB at tight ctx) | `Q4_K_M` (broad SIMD speed) or `IQ4_XS` (`imatrix`, AVX2+) | `-ngl 0` | Bandwidth-bound on DDR4/DDR5 (~5–15 tok/s on 8B) |
| **4–6 GB VRAM + 16 GB RAM** | 7B–8B | `Q4_K_M` (partial offload) or `IQ4_XS` (may full-fit 6 GB at 4K ctx) | Partial `-ngl` via estimator + `llama-bench` | Hybrid: fast prefill, decode capped by remaining CPU layers (~20–45 tok/s) |
| **8–12 GB VRAM + 16–32 GB RAM** | 7B–14B | `Q4_K_M` / `Q5_K_M` (8B); `IQ4_XS` / `Q4_K_M` (14B on 12 GB) | Full `-ngl 99` (8B); partial/full (14B) | Full VRAM GDDR6 bandwidth (~45–120+ tok/s on 8B) |
| **16–32 GB Apple Silicon (Metal)** | 7B–14B (16 GB), 14B–32B (32 GB) | `Q4_K_M` / `IQ4_XS` (`imatrix`) | Full `-ngl 99` within ~66–75% RAM wired cap | Unified memory bandwidth (~15–60 tok/s depending on M-tier) |
| **Dual-socket Server CPU (64+ GB RAM)** | 14B–70B | `Q4_K_M` / `Q5_K_M` | `-ngl 0` + `--numa distribute` or `isolate` | Multi-channel DDR4/DDR5 (~5–15 tok/s on 32B–70B) |

### Quantization Selection Rules & Trade-Offs
- **Sweet spot:** **`Q4_K_M`** (general CPU/GPU default) and **`IQ4_XS`** with `imatrix` calibration (~12% smaller than `Q4_K_M` with strong quality per bit).
- **Prefer a larger model at `Q4_K_M` over a smaller model at `F16`/`Q8_0`:** At ~4.5 GiB, an 8B `Q4_K_M` substantially beats a 3B `Q8_0` on reasoning and instruction fidelity.
- **CPU caveat for IQ-quants:** IQ formats (`IQ4_XS`, `IQ4_NL`, `IQ3_M`) use codebook lookups that can dequantize 10–25% slower on older CPUs lacking AVX2/AVX-512/NEON; always verify against `Q4_K_M` with `llama-bench`.
- **Avoid `Q2_*` / `IQ2_*` / uncalibrated `Q3_*` by default:** Below ~3.5 bpw, perplexity spikes and structured JSON, tool calling, and grounded abstention degrade sharply. Never adopt sub-4-bit quants without task-level accuracy checks via `llm-evaluation-and-benchmarking`.

Open [references/gguf-quants-and-kv-cache-math.md](references/gguf-quants-and-kv-cache-math.md) when comparing exact bpw/perplexity across K-quants and IQ-quants, looking up GQA KV-cache tables, or checking modern `llama.cpp` CLI flags.

---

## 5. Step-by-Step Optimization Workflow

1. **Audit Hardware & Latency Target:** Record physical cores, SIMD instruction set, free RAM, VRAM, memory bandwidth tier, required context per request, and peak concurrent requests (`--parallel`).
2. **Compute the Full Memory Budget:** Sum all four components—never size by GGUF file size alone:
   - **Weights:** $\approx P \times \text{bpw} / 8$
   - **GQA KV Cache:**
     $$\text{KV}_{\text{bytes}} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times L_{\text{ctx\_per\_slot}} \times n_{\text{slots}} \times b_{\text{kv}}$$
     where $b_{\text{kv}} = 2.0$ (`f16`), $1.0625$ (`q8_0`), or $0.5625$ (`q4_0`). Remember: in `llama-server`, **`--ctx-size` (`-c`) is the TOTAL KV pool divided across `--parallel` (`-np`) slots** (`per_slot = ctx_size / parallel`).
   - **Compute buffers:** ~0.5–1.5 GiB (scales with context and `-ub` micro-batch size).
   - **OS & driver headroom:** Reserve ≥3.0–4.5 GiB RAM (and ≥0.6 GiB discrete VRAM for display/driver).
3. **Apply KV Cache Compression When Context or Slots Grow:** Enable `-ctk q8_0 -ctv q8_0` paired with Flash Attention (`-fa on` / `--flash-attn on`) to cut KV memory ~47% with minimal quality impact. Note that quantizing the V cache (`-ctv`) **requires** Flash Attention.
4. **Verify Placement (`-ngl`) & Thread Count (`-t`) via `llama-bench`:**
   - Sweep `-t` up to **physical cores** (never blindly set `-t` to 2× logical hyperthreads—oversubscription degrades memory-bound decode).
   - On modest GPUs (4–12 GB VRAM), sweep `-ngl` upward until VRAM approaches `(VRAM - 0.6 GiB)` without spilling into slow shared host memory.
5. **Validate Quality & Serving Contract:** Run structured-output/grammar checks and representative domain prompts; if dropping below `Q4_K_M`, hand off to `llm-evaluation-and-benchmarking`.
6. **Deploy Hardened `llama-server`:** Bind to `127.0.0.1`, enforce `--api-key`, cap `--ctx-size` and `--parallel` to verified bounds, enable `--metrics`, and monitor resident RAM/VRAM under peak concurrent load.

---

## 6. Technical Implementation

### A. Pre-Flight Memory & Bandwidth Sizing (Stdlib CLI)
```bash
# Estimate weights, GQA KV cache (f16/q8_0/q4_0), safe -ngl, and tok/s ceiling
python3 scripts/estimate_gguf_memory.py \
  --preset llama3.1-8b --quant Q4_K_M --kv-type q8_0 \
  --ctx-per-slot 4096 --parallel 2 \
  --ram-gb 16 --vram-gb 6 --vram-bw-gbs 288 --ram-bw-gbs 45
```

### B. Reproducible Micro-Benchmarking (`llama-bench`)
```bash
# 1. CPU physical-core thread sweep (proves whether hyperthreads hurt tg128)
llama-bench -m model-Q4_K_M.gguf -p 512 -n 128 -t 4,6,8,16 -ngl 0 -fa 1 -r 3

# 2. Hybrid GPU offload sweep on modest 6-8 GB VRAM
llama-bench -m model-Q4_K_M.gguf -p 512 -n 128 -t 8 -ngl 0,20,26,28,32 -fa 1 -r 3
```

### C. Modern `llama-server` Launch & Structured JSON Enforcement
```bash
# Hardened local OpenAI-compatible server (2 slots x 4096 tok/slot = -c 8192 -np 2)
llama-server \
  -m model-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  --api-key "$LLAMA_API_KEY" \
  -ngl 28 -t 8 -tb 8 \
  -c 8192 -np 2 \
  -ctk q8_0 -ctv q8_0 -fa on \
  -b 1024 -ub 256 \
  --metrics
```
Enforce strict JSON outputs per request via OpenAI-compatible `response_format: {"type": "json_schema", "json_schema": {...}}` (or GBNF `--grammar-file` for custom DSLs). For complete worked deployment plans on an 8-core/16 GB CPU-only host, a 6 GB VRAM hybrid host resolving a 32K×4 OOM, and Apple Silicon Metal, open [examples/constrained-hardware-deployment.md](examples/constrained-hardware-deployment.md).

---

## 7. Validation & Quality Assurance

A server starting without crashing does not validate production readiness. Verify all five checks before sign-off:

- **Peak-load memory test:** Send `-np` simultaneous long-prompt requests filling ≥80% of per-slot context while watching `free -h` / `nvidia-smi` / `/metrics` to confirm zero swap activity (`si`/`so` = 0 in `vmstat`) and zero VRAM spillover.
- **Reproducible throughput logging:** Record exact `llama-bench` `pp512` (prefill) and `tg128` (decode) mean ± SD across ≥3 repetitions alongside model SHA256, `llama.cpp` build commit, `-t`, `-ngl`, `-fa`, and `-ctk/-ctv`.
- **Bandwidth sanity check:** Verify observed `tg128` against the theoretical ceiling $(\eta \cdot \text{BW}) / \text{Active Bytes}$. A >2× shortfall signals thread oversubscription, missing SIMD/GPU backend, thermal throttling, or swap paging.
- **Context & slot boundary test:** Confirm requests near `ctx_size / parallel` either succeed or return clean HTTP 400/context errors rather than crashing the server.
- **Quantization quality gate:** Whenever using `IQ4_XS` without verified `imatrix`, any `Q3`/`Q2` quant, or `q4_0` KV cache, verify structured JSON validity, citation faithfulness, and refusal/abstention accuracy on a golden test set (`llm-evaluation-and-benchmarking`).

---

## 8. Failure Modes & Troubleshooting

| Symptom | Root Cause | Diagnostic & Fix |
|---|---|---|
| Immediate OOM after raising `-c` or `-np` | KV cache scales linearly with `ctx × parallel` (e.g., 131K FP16 KV on 8B = **16.0 GiB**) | Run `estimate_gguf_memory.py`; lower `-c`/`-np`, add `-ctk q8_0 -ctv q8_0 -fa on`, lower `-ub 256`, reduce `-ngl`. |
| Decode collapses to `<0.5 tok/s` with heavy disk I/O | Model exceeds physical RAM and `mmap` pages weights from SSD on every token | Never rely on `mmap` swapping; downsize model/quant to fit physical RAM with ≥3 GiB headroom. |
| Raising `-t` from 8 to 16 or 32 slows `tg128` | Hyperthread/SMT oversubscription thrashes caches and memory controller queues | Set `-t` to **physical cores** (or fewer if memory channels saturate); verify with `llama-bench -t ...`. |
| `-ctv q8_0` fails at startup or falls back to F16 | Value-cache quantization requires Flash Attention | Enable `-fa on` (`--flash-attn on`; check `llama-server --help`). |
| `IQ4_XS` is slower than `Q4_K_M` on CPU | Older CPU lacks AVX2/AVX-512/NEON or heavy lookup-table dequant cost | Benchmark both with `llama-bench`; prefer `Q4_K_M` on legacy CPUs. |
| OS freezes or OOM-kills server with `--mlock` | Locked pages leave insufficient RAM for OS/page cache | Remove `--mlock` unless total footprint leaves ≥3–4 GiB free RAM. |
| Dual-socket server runs slower than single socket | Cross-NUMA memory access during decode | Pass `--numa distribute` (or `isolate` + `numactl`) and benchmark both. |

---

## 9. Performance & Resource Optimization

- **Separate prefill from decode tuning:** Prefill (`pp512`) is **compute-bound** (benefits from GPU offload, larger `-b`/`-ub`, Flash Attention, and `-tb`). Decode (`tg128`) is **memory-bandwidth-bound** (bounded by $\text{BW} / \text{Active Bytes}$—only higher memory bandwidth, tighter quants, or smaller active parameter counts like MoE/smaller dense models raise the ceiling).
- **Avoid half-measures on `-ngl`:** Offloading even a few layers speeds up compute-heavy prefill, but decode remains gated by the slowest (CPU) layers. When 1–2 layers spill off a 6–8 GB GPU, switching from `Q4_K_M` to `IQ4_XS` + `-ctk q8_0 -ctv q8_0 -fa on` + `-ub 256` often achieves full offload and a 2× decode jump.
- **Use continuous batching (`--cont-batching`, default on) conservatively:** More `--parallel` slots divide `--ctx-size` and multiply KV cache memory; size `-np` to actual concurrent local demand (typically `1–2` for desktops, `2–4` for small team boxes).
- **Prefer `--no-mmap` only for diagnostics or network storage:** Default `mmap` gives fast startup when the model fits in RAM; `--no-mmap` avoids NFS/slow-disk faults and makes resident memory explicit.

---

## 10. Security, Privacy & Responsible Engineering

- **Network & auth isolation:** Always bind `--host 127.0.0.1` by default and require `--api-key`. Never expose unauthenticated `llama-server` on `0.0.0.0` (anyone reachable can exfiltrate prompts, exhaust compute, or abuse `/slots` endpoints).
- **Multi-tenant ACLs & KV prefix isolation:** `llama-server` has **no built-in RBAC or document-level ACLs**. Enforce document ACL filtering upstream before prompt assembly, and disable or partition cross-tenant prompt/KV prefix caching (`--cache-reuse 0` or tenant-isolated instances) to prevent cross-tenant timing/side-channel leakage.
- **Prompt injection & grammar limits:** GBNF grammars and `json_schema` guarantee *syntactic* shape, **not** semantic safety—untrusted RAG passages or tool outputs can still inject malicious values into valid JSON fields. Validate tool arguments and isolate untrusted context downstream (`llm-application-and-agent-engineering`).
- **PII & swap hygiene:** Avoid logging raw prompts/completions containing PII to disk (`--log-disable` or gateway-level redaction). Where RAM headroom permits, `--mlock` prevents sensitive prompt KV caches from paging to unencrypted disk swap; otherwise use encrypted swap.
- **Supply-chain & abstention safety:** Verify GGUF SHA256 hashes from trusted publishers (inspect `tokenizer.chat_template` for unexpected Jinja logic), and verify that quantization has not eroded grounded abstention ("I don't know" when context lacks evidence) before deploying.

---

## 11. Output Expectations

Every local LLM deployment or troubleshooting deliverable must include:

1. **Hardware & Runtime Profile:** Physical cores, SIMD/GPU backend, RAM/VRAM totals, bandwidth tier, and verified `llama.cpp` binary version.
2. **Explicit Memory Budget:** Weights + GQA KV cache (showing `f16` vs. `q8_0`) + compute buffer + OS overhead, plus exact per-slot vs. total `--ctx-size` / `--parallel` math.
3. **Quantization & Offload Rationale:** Why the chosen quant (`Q4_K_M` / `IQ4_XS` / etc.) and `-ngl` / `-t` values fit the hardware and quality requirements.
4. **Measured or Bounded Performance:** Observed `llama-bench` `pp512`/`tg128` results (or clearly labeled theoretical bandwidth ceilings when hardware execution is unavailable).
5. **Reproducible Hardened Commands & Risks:** Exact `llama-server` command (`127.0.0.1`, `--api-key`), known accuracy/swap risks, and downstream handoffs (e.g., `llm-evaluation-and-benchmarking`).

---

## 12. References

### Bundled Skill Resources
- [references/gguf-quants-and-kv-cache-math.md](references/gguf-quants-and-kv-cache-math.md) — Open when comparing K-quant vs. IQ-quant accuracy/speed tradeoffs, computing GQA KV-cache tables, estimating memory-bandwidth decode ceilings, or checking modern `llama-server`/`llama-bench` flags.
- [examples/constrained-hardware-deployment.md](examples/constrained-hardware-deployment.md) — Open for complete worked deployment plans and commands covering an 8-core/16 GB CPU-only host, a 6 GB VRAM hybrid offload OOM fix, and Apple Silicon unified memory.
- [scripts/estimate_gguf_memory.py](scripts/estimate_gguf_memory.py) — Run before downloading or serving a GGUF model to calculate weights, GQA KV cache (`f16`/`q8_0`/`q4_0`), safe `-ngl`, max context/slots, and decode bandwidth ceilings.

### Verified Official Documentation
- `llama.cpp` Repository & CLI/Server Docs: https://github.com/ggml-org/llama.cpp
- `llama-server` Documentation: https://github.com/ggml-org/llama.cpp/tree/master/tools/server
- `llama-bench` Documentation: https://github.com/ggml-org/llama.cpp/tree/master/tools/bench
- GGUF Binary Format Specification (v3): https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
