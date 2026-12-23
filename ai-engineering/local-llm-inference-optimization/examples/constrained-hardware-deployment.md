# Worked Examples: Local LLM Deployment on Constrained Hardware

These end-to-end deployment plans demonstrate resource-first sizing using [scripts/estimate_gguf_memory.py](../scripts/estimate_gguf_memory.py), reproducible benchmarking with `llama-bench`, and hardened serving with `llama-server` without assuming datacenter GPUs or CUDA.

---

## Scenario A: 8-Core CPU / 16 GB DDR4 RAM Host (No GPU)

**Target:** Serve `Llama-3.1-8B-Instruct` locally on an 8-core / 16-thread Linux workstation with 16 GB dual-channel DDR4 RAM (~45 GB/s bandwidth), single-user interactive RAG/extraction workload needing 8,192 context tokens and structured JSON output.

### Step 1: Inspect Hardware & Installed Toolchain
```bash
# Confirm physical cores vs. logical threads (do NOT confuse Cores with CPUs/threads)
lscpu | grep -E "Model name|Socket|Core\(s\) per socket|Thread\(s\) per core|NUMA"
lscpu | grep -oE "avx2|avx512f|amx_tile|neon" | sort -u
free -h

# Verify modern llama.cpp binaries and flash-attn syntax
which llama-server llama-bench llama-cli
llama-server --version
llama-server --help | grep -E "flash-attn|cache-type"
```

### Step 2: Estimate Memory & Bandwidth Ceiling Before Downloading/Launching
Run the bundled estimator to confirm weights + KV cache + compute buffer + OS overhead fit cleanly in 16 GB RAM:

```bash
python3 scripts/estimate_gguf_memory.py \
  --preset llama3.1-8b \
  --quant Q4_K_M \
  --kv-type q8_0 \
  --ctx-per-slot 8192 \
  --parallel 1 \
  --ram-gb 16 \
  --ram-bw-gbs 45
```

**Observed Output:**
```text
=== GGUF Local Inference Budget: Llama-3.1-8B (Q4_K_M, 4.85 bpw) ===
Architecture : 8.03B params | 32 layers | n_kv_heads=8 | d_head=128
Context Plan : 8192 tokens/slot x 1 slots = 8192 total KV tokens (KV type: q8_0)

Memory Breakdown (GiB):
  Model weights          :   4.53 GiB
  KV cache (q8_0)        :  0.531 GiB  [f16=1.000 | q8_0=0.531 | q4_0=0.281]
  Compute buffer (est.)  :   0.69 GiB
  Subtotal model runtime :   5.76 GiB
  OS & process overhead  :   3.50 GiB
  Total host budget need :   9.26 GiB

Hardware Placement & Performance Ceiling:
  Verdict                : FITS SAFELY (cpu-only)
  Host hardware          : RAM=16.0 GiB | VRAM=0.0 GiB | unified=False
  Recommended -ngl       : 0 / 32 layers
  Estimated VRAM used    :   0.00 GiB
  Estimated RAM used     :   9.26 GiB
  Max safe total ctx     : 112128 tokens (~13 slots @ 8192 tok/slot)
  Decode ceiling (est.)  : ~5.9 tok/s (memory-bandwidth bound)
```

**Engineering decision:** `Q4_K_M` uses ~5.76 GiB runtime (~9.26 GiB total with OS), leaving >6.7 GiB safety margin against swapping. Expect ~5–6 tok/s decode due to DDR4 bandwidth physics; if higher CPU speed is required, pick a smaller 3B model (`llama3.2-3b` -> ~14–16 tok/s) or upgrade hardware rather than expecting flag magic to beat memory bandwidth.

### Step 3: Benchmark Physical Threads & Compare `Q4_K_M` vs. `IQ4_XS`
Never guess `-t`: sweep thread counts across physical cores (`4,6,8`) and hyperthreads (`12,16`) with `llama-bench`:

```bash
# Sweep decode/prefill threads (note: llama-bench uses -fa 1)
llama-bench \
  -m models/Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  -p 512 -n 128 \
  -t 4,6,8,12,16 \
  -ngl 0 -fa 1 -r 3

# Optional: compare Q4_K_M vs IQ4_XS on your exact CPU SIMD level
llama-bench \
  -m models/Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  -m models/Llama-3.1-8B-Instruct-IQ4_XS.gguf \
  -p 512 -n 128 -t 8 -ngl 0 -fa 1 -r 3
```

**What to verify in the table:** `tg128` typically peaks at physical core count (`-t 8`, or `-t 6` if memory channels saturate early) and **drops** at `-t 16` because hyperthreads contend on shared L1/L2 caches and memory bandwidth.

### Step 4: Launch Hardened `llama-server` & Call OpenAI-Compatible API
```bash
export LLAMA_API_KEY="$(openssl rand -hex 24)"

llama-server \
  -m models/Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  --api-key "$LLAMA_API_KEY" \
  -ngl 0 \
  -t 8 -tb 8 \
  -c 8192 -np 1 \
  -ctk q8_0 -ctv q8_0 -fa on \
  -b 1024 -ub 512 \
  --mlock \
  --metrics
```
*(Because ~6.7 GiB RAM remains free, `--mlock` safely pins model weights and KV cache in physical RAM, preventing OS swap thrashing and avoiding plaintext KV paging to disk.)*

Test structured JSON schema enforcement via Python stdlib (zero extra dependencies):
```python
import json, os, urllib.request

payload = {
    "model": "llama-3.1-8b-q4_k_m",
    "temperature": 0.0,
    "messages": [
        {"role": "system", "content": "Extract fields strictly from the provided text. Return null if absent."},
        {"role": "user", "content": "Invoice #4821 for $149.50 due 2026-05-01."},
    ],
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "invoice_extract",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "invoice_id": {"type": ["string", "null"]},
                    "amount_usd": {"type": ["number", "null"]},
                    "due_date": {"type": ["string", "null"]},
                },
                "required": ["invoice_id", "amount_usd", "due_date"],
                "additionalProperties": False,
            },
        },
    },
}

req = urllib.request.Request(
    "http://127.0.0.1:8080/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['LLAMA_API_KEY']}",
    },
)
with urllib.request.urlopen(req, timeout=120) as resp:
    result = json.loads(resp.read().decode("utf-8"))
print(result["choices"][0]["message"]["content"])
```

---

## Scenario B: 6 GB VRAM GPU + 16 GB RAM (Fixing Context/Parallel OOM via Hybrid Offload)

**Problem:** A developer tries to serve `Llama-3.1-8B-Instruct` (`Q4_K_M`) on a 6 GB VRAM consumer GPU (~288 GB/s GDDR6) + 16 GB DDR4 RAM (~45 GB/s) and hits an immediate OOM after requesting 32,768 tokens per slot across 4 parallel slots (`-c 131072 -np 4`) with default FP16 KV cache.

### Step 1: Diagnose the OOM with Exact GQA KV-Cache Math
```bash
python3 scripts/estimate_gguf_memory.py \
  --preset llama3.1-8b \
  --quant Q4_K_M \
  --kv-type f16 \
  --ctx-per-slot 32768 \
  --parallel 4 \
  --ram-gb 16 --vram-gb 6 \
  --vram-bw-gbs 288 --ram-bw-gbs 45
```

**Observed Output (exit code `2` — OOM / SWAP RISK):**
```text
Memory Breakdown (GiB):
  Model weights          :   4.53 GiB
  KV cache (f16 )        : 16.000 GiB  [f16=16.000 | q8_0=8.500 | q4_0=4.500]
  Compute buffer (est.)  :   1.89 GiB
  Subtotal model runtime :  22.42 GiB
  OS & process overhead  :   3.50 GiB
  Total host budget need :  25.92 GiB

Hardware Placement & Performance Ceiling:
  Verdict                : OOM / SWAP RISK (gpu-hybrid-offload)
  Recommended -ngl       : 5 / 32 layers
  Estimated VRAM used    :   5.27 GiB
  Estimated RAM used     :  21.33 GiB
```

**Root cause:** The model weights are only `4.53 GiB`, but `32768 × 4 = 131,072` total FP16 KV tokens consume **16.00 GiB** (`2 × 32 × 8 × 128 × 131072 × 2 bytes`) — 3.5× larger than the model itself! Switching to `Q2_K` would **not** fix this OOM and would destroy output quality.

### Step 2: Re-Size Context, Quantize KV Cache & Calculate Hybrid `-ngl`
Right-size to realistic local concurrency (`4,096` tokens/slot × `2` slots = `--ctx-size 8192 --parallel 2`) and quantize KV cache to `q8_0` with Flash Attention:

```bash
python3 scripts/estimate_gguf_memory.py \
  --preset llama3.1-8b \
  --quant Q4_K_M \
  --kv-type q8_0 \
  --ctx-per-slot 4096 \
  --parallel 2 \
  --ram-gb 16 --vram-gb 6 \
  --vram-bw-gbs 288 --ram-bw-gbs 45
```

**Observed Output (exit code `0` — FITS SAFELY):**
```text
Memory Breakdown (GiB):
  Model weights          :   4.53 GiB
  KV cache (q8_0)        :  0.531 GiB  [f16=1.000 | q8_0=0.531 | q4_0=0.281]
  Compute buffer (est.)  :   0.69 GiB
  Subtotal model runtime :   5.76 GiB
  OS & process overhead  :   3.50 GiB
  Total host budget need :   9.26 GiB

Hardware Placement & Performance Ceiling:
  Verdict                : FITS SAFELY (gpu-hybrid-offload)
  Recommended -ngl       : 28 / 32 layers
  Estimated VRAM used    :   5.29 GiB
  Estimated RAM used     :   4.63 GiB
  Decode ceiling (est.)  : ~24.3 tok/s (memory-bandwidth bound)
```

*(Note: Switching to `IQ4_XS` at `3.97 GiB` weights drops runtime to `5.19 GiB`, fitting **all 32/32 layers** inside 6 GB VRAM (`-ngl 99`) if display overhead is ≤0.6 GiB, jumping the theoretical decode ceiling from ~24 tok/s to ~45+ tok/s! Always verify with `llama-bench`.)*

### Step 3: Verify Safe `-ngl` Ceiling & Launch `llama-server`
```bash
# Sweep partial offload layers to find highest stable -ngl without VRAM spillover
llama-bench \
  -m models/Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  -p 512 -n 128 -t 8 -fa 1 \
  -ngl 0,20,26,28,30 -r 3

# Launch hybrid-offloaded server (use -ngl 28 if 30 spills into shared GPU memory)
llama-server \
  -m models/Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  --api-key "$LLAMA_API_KEY" \
  -ngl 28 \
  -t 8 -tb 8 \
  -c 8192 -np 2 \
  -ctk q8_0 -ctv q8_0 -fa on \
  -b 1024 -ub 256 \
  --metrics
```
*(Lowering `-ub 256` trims GPU compute scratchpad headroom so hybrid offload stays strictly below the 6 GB VRAM wall; avoid `--mlock` on tight hybrid hosts unless host RAM headroom is ample.)*

---

## Scenario C (Quick Check): Apple Silicon 16 GB Unified Memory (Metal)

On macOS Apple Silicon (unified RAM/VRAM), pass `--unified-memory` and reserve ≥4.5 GiB for macOS (Metal caps default GPU wired allocations around ~66–75% of RAM unless adjusted via `sysctl iogpu.wired_limit_mb`):

```bash
python3 scripts/estimate_gguf_memory.py \
  --preset qwen2.5-14b --quant IQ4_XS --kv-type q8_0 \
  --ctx-per-slot 8192 --parallel 1 \
  --ram-gb 16 --unified-memory --ram-bw-gbs 100 --os-overhead-gb 4.5
```
**Observed result:** `7.31 GiB` weights + `0.797 GiB` KV + `0.86 GiB` compute = **`8.96 GiB` Metal runtime** (`13.46 GiB` total), fitting safely with `-ngl 99` and a ~26.1 tok/s decode ceiling on 100 GB/s unified memory.
