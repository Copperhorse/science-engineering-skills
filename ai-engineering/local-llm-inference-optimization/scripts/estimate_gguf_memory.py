#!/usr/bin/env python3
"""Estimate GGUF weight memory, GQA KV-cache memory, safe offload layers, and decode speed.

Standard-library-only CLI designed for resource-first local LLM deployment with llama.cpp
across CPU-only Linux/macOS, Apple Silicon unified memory, and modest consumer GPUs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelPreset:
    name: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int
    max_native_ctx: int


MODEL_PRESETS: dict[str, ModelPreset] = {
    "llama3.2-3b": ModelPreset("Llama-3.2-3B", 3.21, 28, 8, 128, 131072),
    "qwen2.5-7b": ModelPreset("Qwen2.5-7B", 7.62, 28, 4, 128, 131072),
    "mistral-7b": ModelPreset("Mistral-7B-v0.3", 7.25, 32, 8, 128, 32768),
    "llama3.1-8b": ModelPreset("Llama-3.1-8B", 8.03, 32, 8, 128, 131072),
    "gemma2-9b": ModelPreset("Gemma-2-9B", 9.24, 42, 8, 256, 8192),
    "qwen2.5-14b": ModelPreset("Qwen2.5-14B", 14.77, 48, 8, 128, 131072),
    "phi4-14b": ModelPreset("Phi-4-14B", 14.66, 40, 10, 128, 16384),
    "qwen2.5-32b": ModelPreset("Qwen2.5-32B", 32.76, 64, 8, 128, 131072),
    "llama3.1-70b": ModelPreset("Llama-3.1-70B", 70.55, 80, 8, 128, 131072),
}

# Approximate effective bits-per-weight (bpw) including tensor scales and higher-precision
# token embedding / output head tensors in typical GGUF builds.
QUANT_BPW: dict[str, float] = {
    "F16": 16.00,
    "Q8_0": 8.50,
    "Q6_K": 6.57,
    "Q5_K_M": 5.68,
    "Q5_K_S": 5.54,
    "Q4_K_M": 4.85,
    "Q4_K_S": 4.58,
    "Q4_0": 4.50,
    "IQ4_NL": 4.55,
    "IQ4_XS": 4.25,
    "Q3_K_M": 3.91,
    "IQ3_M": 3.70,
    "IQ3_XS": 3.30,
    "Q2_K": 3.00,
    "IQ2_XS": 2.40,
    "IQ2_XXS": 2.10,
}

# Effective bytes per element for KV cache quantization (including block scales).
KV_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.00,
    "q8_0": 1.0625,  # 34 bytes per 32-element block
    "q4_0": 0.5625,  # 18 bytes per 32-element block
}

GIB = 1024 ** 3


@dataclass
class MemoryBreakdown:
    model_label: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int
    quant: str
    bpw: float
    kv_type: str
    ctx_per_slot: int
    parallel_slots: int
    total_ctx_tokens: int
    weights_gib: float
    kv_cache_gib: float
    kv_comparison_gib: dict[str, float]
    compute_buffer_gib: float
    total_model_runtime_gib: float
    os_overhead_gib: float
    total_required_gib: float
    ram_gib: float
    vram_gib: float
    unified_memory: bool
    deployment_mode: str
    recommended_ngl: int
    vram_used_gib: float
    ram_used_gib: float
    fits_memory: bool
    max_safe_total_ctx_tokens: int
    max_safe_parallel_slots: int
    theoretical_decode_tok_s: float
    warnings: list[str]


def compute_kv_bytes(
    layers: int,
    kv_heads: int,
    head_dim: int,
    total_ctx_tokens: int,
    kv_type: str,
) -> float:
    """Compute GQA KV cache size in bytes: 2 * L * n_kv_heads * d_head * ctx_total * b_kv."""
    b_kv = KV_BYTES_PER_ELEM[kv_type]
    return 2.0 * layers * kv_heads * head_dim * total_ctx_tokens * b_kv


def compute_compute_buffer_gib(params_b: float, total_ctx_tokens: int, ubatch: int = 512) -> float:
    """Heuristic compute graph + activation scratchpad overhead in GiB."""
    base = 0.35 + 0.025 * params_b
    ctx_term = 0.08 * (total_ctx_tokens / 8192.0)
    ubatch_term = 0.06 * (ubatch / 512.0)
    return round(base + ctx_term + ubatch_term, 3)


def estimate_deployment(
    model_label: str,
    params_b: float,
    layers: int,
    kv_heads: int,
    head_dim: int,
    quant: str,
    kv_type: str,
    ctx_per_slot: int,
    parallel_slots: int,
    ram_gib: float,
    vram_gib: float,
    unified_memory: bool,
    os_overhead_gib: float,
    ram_bw_gbs: float,
    vram_bw_gbs: float,
    vram_reserve_gib: float,
    ubatch: int,
) -> MemoryBreakdown:
    bpw = QUANT_BPW[quant]
    total_ctx_tokens = ctx_per_slot * parallel_slots

    # Weights in GiB: params * bpw / 8 bytes -> divide by 2^30
    weights_bytes = (params_b * 1e9) * (bpw / 8.0)
    weights_gib = weights_bytes / GIB

    kv_comparison_gib = {
        k: round(compute_kv_bytes(layers, kv_heads, head_dim, total_ctx_tokens, k) / GIB, 3)
        for k in ("f16", "q8_0", "q4_0")
    }
    kv_cache_gib = kv_comparison_gib[kv_type]
    compute_buffer_gib = compute_compute_buffer_gib(params_b, total_ctx_tokens, ubatch=ubatch)
    total_runtime_gib = weights_gib + kv_cache_gib + compute_buffer_gib
    total_required_gib = total_runtime_gib + os_overhead_gib

    warnings: list[str] = []
    if kv_type != "f16":
        warnings.append(
            f"KV cache quantization ({kv_type}) requires Flash Attention enabled "
            "(-fa on / --flash-attn on) in llama-server when quantizing V cache (-ctv)."
        )
    if bpw < 3.5:
        warnings.append(
            f"Quantization {quant} ({bpw:.2f} bpw) risks noticeable degradation in reasoning, "
            "code, and abstention; evaluate task accuracy before deploying."
        )
    if parallel_slots > 1:
        warnings.append(
            f"llama-server splits --ctx-size across --parallel slots: pass "
            f"--ctx-size {total_ctx_tokens} --parallel {parallel_slots} to grant "
            f"{ctx_per_slot} tokens per slot."
        )

    # Determine deployment mode, layer offload (-ngl), and memory placement
    per_layer_gib = weights_gib / max(layers, 1)
    # Output head + token embeddings typically add ~1-2 layers equivalent on GPU when offloading
    gpu_non_layer_overhead_gib = min(0.45, per_layer_gib * 1.2)

    if unified_memory:
        # Apple Silicon Metal: shared memory pool, leave OS headroom (~25% or os_overhead_gib)
        usable_pool = max(0.0, ram_gib - os_overhead_gib)
        fits_memory = total_runtime_gib <= usable_pool
        deployment_mode = "unified-gpu-metal"
        recommended_ngl = layers + 1 if fits_memory else 0
        vram_used_gib = total_runtime_gib if fits_memory else 0.0
        ram_used_gib = total_required_gib
        # Effective bandwidth for decode (token generation reads weights + active KV cache)
        active_bytes_gb = (weights_gib + kv_cache_gib * 0.5) * 1.073741824
        eff_bw = vram_bw_gbs if vram_bw_gbs > 0 else ram_bw_gbs
        # Practical efficiency ~70-80% of peak memory bandwidth on unified memory
        tok_s = (0.75 * eff_bw) / max(active_bytes_gb, 1e-6)
        usable_for_kv = usable_pool - weights_gib - compute_buffer_gib
    elif vram_gib <= 0.0:
        # Pure CPU deployment
        usable_ram = max(0.0, ram_gib - os_overhead_gib)
        fits_memory = total_runtime_gib <= usable_ram
        deployment_mode = "cpu-only"
        recommended_ngl = 0
        vram_used_gib = 0.0
        ram_used_gib = total_required_gib
        active_bytes_gb = (weights_gib + kv_cache_gib * 0.5) * 1.073741824
        # CPU memory controller achieves ~60-75% of theoretical bandwidth under decode
        tok_s = (0.68 * ram_bw_gbs) / max(active_bytes_gb, 1e-6)
        usable_for_kv = usable_ram - weights_gib - compute_buffer_gib
    else:
        usable_vram = max(0.0, vram_gib - vram_reserve_gib)
        usable_ram = max(0.0, ram_gib - os_overhead_gib)

        if total_runtime_gib <= usable_vram:
            deployment_mode = "gpu-full-offload"
            recommended_ngl = layers + 1
            vram_used_gib = total_runtime_gib
            ram_used_gib = os_overhead_gib + 0.5  # host process overhead
            fits_memory = ram_used_gib <= ram_gib
            active_bytes_gb = (weights_gib + kv_cache_gib * 0.5) * 1.073741824
            tok_s = (0.78 * vram_bw_gbs) / max(active_bytes_gb, 1e-6)
            usable_for_kv = usable_vram - weights_gib - compute_buffer_gib
        else:
            # Hybrid offload: fit as many transformer layers + KV cache slices as safe in VRAM
            deployment_mode = "gpu-hybrid-offload"
            kv_per_layer_gib = kv_cache_gib / max(layers, 1)
            layer_plus_kv_gib = per_layer_gib + kv_per_layer_gib
            vram_for_layers = max(0.0, usable_vram - compute_buffer_gib - gpu_non_layer_overhead_gib)
            recommended_ngl = min(layers, int(math.floor(vram_for_layers / max(layer_plus_kv_gib, 1e-6))))
            offloaded_frac = recommended_ngl / max(layers, 1)

            vram_used_gib = (
                recommended_ngl * layer_plus_kv_gib + compute_buffer_gib + gpu_non_layer_overhead_gib
                if recommended_ngl > 0
                else 0.0
            )
            ram_weights_kv_gib = (1.0 - offloaded_frac) * (weights_gib + kv_cache_gib)
            ram_used_gib = os_overhead_gib + ram_weights_kv_gib + (0.5 if recommended_ngl > 0 else compute_buffer_gib)
            fits_memory = (vram_used_gib <= usable_vram + 1e-6) and (ram_used_gib <= ram_gib)

            # Hybrid decode time per token = time reading GPU portion + time reading CPU portion
            gpu_active_gb = (offloaded_frac * (weights_gib + 0.5 * kv_cache_gib)) * 1.073741824
            cpu_active_gb = ((1.0 - offloaded_frac) * (weights_gib + 0.5 * kv_cache_gib)) * 1.073741824
            t_gpu = gpu_active_gb / max(0.78 * vram_bw_gbs, 1e-6)
            t_cpu = cpu_active_gb / max(0.68 * ram_bw_gbs, 1e-6)
            tok_s = 1.0 / max(t_gpu + t_cpu, 1e-6)

            usable_for_kv = (usable_vram + usable_ram) - weights_gib - compute_buffer_gib - gpu_non_layer_overhead_gib

    if not fits_memory:
        warnings.append(
            "DOES NOT FIT safely in available memory without swapping/OOM. "
            "Reduce model size, choose a tighter quant (e.g., Q4_K_M or IQ4_XS), "
            "enable KV cache quantization (-ctk q8_0 -ctv q8_0 -fa on), or lower --ctx-size / --parallel."
        )
    elif deployment_mode == "gpu-hybrid-offload":
        warnings.append(
            f"Partial GPU offload ({recommended_ngl}/{layers} layers): decode speed is capped by "
            f"the remaining {layers - recommended_ngl} CPU layers reading system RAM."
        )

    # Max safe total context tokens and parallel slots given current kv_type & ctx_per_slot
    bytes_per_token = compute_kv_bytes(layers, kv_heads, head_dim, 1, kv_type)
    if usable_for_kv > 0 and bytes_per_token > 0:
        max_safe_total_ctx = int((usable_for_kv * GIB) // bytes_per_token)
        # Round down to nearest 512 tokens for clean reporting
        max_safe_total_ctx = (max_safe_total_ctx // 512) * 512
        max_safe_slots = max(0, max_safe_total_ctx // max(ctx_per_slot, 1))
    else:
        max_safe_total_ctx = 0
        max_safe_slots = 0

    return MemoryBreakdown(
        model_label=model_label,
        params_b=round(params_b, 2),
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        quant=quant,
        bpw=bpw,
        kv_type=kv_type,
        ctx_per_slot=ctx_per_slot,
        parallel_slots=parallel_slots,
        total_ctx_tokens=total_ctx_tokens,
        weights_gib=round(weights_gib, 2),
        kv_cache_gib=round(kv_cache_gib, 3),
        kv_comparison_gib=kv_comparison_gib,
        compute_buffer_gib=round(compute_buffer_gib, 2),
        total_model_runtime_gib=round(total_runtime_gib, 2),
        os_overhead_gib=round(os_overhead_gib, 2),
        total_required_gib=round(total_required_gib, 2),
        ram_gib=ram_gib,
        vram_gib=vram_gib,
        unified_memory=unified_memory,
        deployment_mode=deployment_mode,
        recommended_ngl=recommended_ngl,
        vram_used_gib=round(vram_used_gib, 2),
        ram_used_gib=round(ram_used_gib, 2),
        fits_memory=fits_memory,
        max_safe_total_ctx_tokens=max_safe_total_ctx,
        max_safe_parallel_slots=max_safe_slots,
        theoretical_decode_tok_s=round(tok_s, 1),
        warnings=warnings,
    )


def format_report(b: MemoryBreakdown) -> str:
    status = "FITS SAFELY" if b.fits_memory else "OOM / SWAP RISK"
    ngl_str = (
        f"{b.recommended_ngl} (all {b.layers} layers + output head; or pass -ngl 99)"
        if b.recommended_ngl > b.layers
        else f"{b.recommended_ngl} / {b.layers} layers"
    )
    pool_note = " (RAM+VRAM pool)" if b.deployment_mode == "gpu-hybrid-offload" else ""
    lines = [
        f"=== GGUF Local Inference Budget: {b.model_label} ({b.quant}, {b.bpw:.2f} bpw) ===",
        f"Architecture : {b.params_b}B params | {b.layers} layers | n_kv_heads={b.kv_heads} | d_head={b.head_dim}",
        f"Context Plan : {b.ctx_per_slot} tokens/slot x {b.parallel_slots} slots = {b.total_ctx_tokens} total KV tokens (KV type: {b.kv_type})",
        "",
        "Memory Breakdown (GiB):",
        f"  Model weights          : {b.weights_gib:6.2f} GiB",
        f"  KV cache ({b.kv_type:<4})        : {b.kv_cache_gib:6.3f} GiB  "
        f"[f16={b.kv_comparison_gib['f16']:.3f} | q8_0={b.kv_comparison_gib['q8_0']:.3f} | q4_0={b.kv_comparison_gib['q4_0']:.3f}]",
        f"  Compute buffer (est.)  : {b.compute_buffer_gib:6.2f} GiB",
        f"  Subtotal model runtime : {b.total_model_runtime_gib:6.2f} GiB",
        f"  OS & process overhead  : {b.os_overhead_gib:6.2f} GiB",
        f"  Total host budget need : {b.total_required_gib:6.2f} GiB",
        "",
        "Hardware Placement & Performance Ceiling:",
        f"  Verdict                : {status} ({b.deployment_mode})",
        f"  Host hardware          : RAM={b.ram_gib:.1f} GiB | VRAM={b.vram_gib:.1f} GiB | unified={b.unified_memory}",
        f"  Recommended -ngl       : {ngl_str}",
        f"  Estimated VRAM used    : {b.vram_used_gib:6.2f} GiB",
        f"  Estimated RAM used     : {b.ram_used_gib:6.2f} GiB",
        f"  Max safe total ctx     : {b.max_safe_total_ctx_tokens} tokens{pool_note} "
        f"(~{b.max_safe_parallel_slots} slots @ {b.ctx_per_slot} tok/slot)",
        f"  Decode ceiling (est.)  : ~{b.theoretical_decode_tok_s:.1f} tok/s (memory-bandwidth bound)",
    ]
    if b.warnings:
        lines.append("")
        lines.append("Notes & Warnings:")
        for w in b.warnings:
            lines.append(f"  - {w}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Estimate GGUF weights, GQA KV cache, offload layers (-ngl), and decode speed ceiling."
    )
    p.add_argument(
        "--preset",
        choices=sorted(MODEL_PRESETS.keys()),
        help="Built-in model architecture preset (can be overridden by individual flags).",
    )
    p.add_argument("--params-b", type=float, help="Parameter count in billions (e.g., 8.03).")
    p.add_argument("--layers", type=int, help="Number of transformer layers (n_layers).")
    p.add_argument("--kv-heads", type=int, help="Number of GQA key/value heads (n_kv_heads).")
    p.add_argument("--head-dim", type=int, default=None, help="Attention head dimension (default: 128).")
    p.add_argument("--quant", choices=sorted(QUANT_BPW.keys()), default="Q4_K_M", help="GGUF quant type.")
    p.add_argument("--kv-type", choices=["f16", "q8_0", "q4_0"], default="f16", help="KV cache precision.")
    p.add_argument(
        "--ctx-per-slot",
        type=int,
        default=4096,
        help="Context tokens per concurrent slot (default: 4096).",
    )
    p.add_argument(
        "--total-ctx",
        type=int,
        default=None,
        help="Total KV cache tokens across all slots (llama-server --ctx-size). Overrides --ctx-per-slot.",
    )
    p.add_argument("--parallel", type=int, default=1, help="Number of parallel serving slots (-np).")
    p.add_argument("--ram-gb", type=float, default=16.0, help="Total system RAM in GiB (default: 16).")
    p.add_argument("--vram-gb", type=float, default=0.0, help="Discrete GPU VRAM in GiB (default: 0 for CPU-only).")
    p.add_argument(
        "--unified-memory",
        action="store_true",
        help="Treat system RAM as Apple Silicon / APU unified memory shared with GPU.",
    )
    p.add_argument("--os-overhead-gb", type=float, default=3.5, help="Reserved OS + desktop/app RAM in GiB.")
    p.add_argument("--vram-reserve-gb", type=float, default=0.6, help="Reserved VRAM for display/driver in GiB.")
    p.add_argument(
        "--ram-bw-gbs",
        type=float,
        default=45.0,
        help="System RAM bandwidth in GB/s (e.g., ~40-50 dual-ch DDR4, ~75-90 DDR5, ~100-400 Apple Silicon).",
    )
    p.add_argument(
        "--vram-bw-gbs",
        type=float,
        default=288.0,
        help="GPU VRAM bandwidth in GB/s (e.g., ~256-360 mid-range GDDR6, ~1000 high-end).",
    )
    p.add_argument("--ubatch", type=int, default=512, help="Physical micro-batch size -ub (default: 512).")
    p.add_argument("--json", action="store_true", help="Emit structured JSON instead of plain text.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.preset:
        preset = MODEL_PRESETS[args.preset]
        label = preset.name
        params_b = args.params_b if args.params_b is not None else preset.params_b
        layers = args.layers if args.layers is not None else preset.layers
        kv_heads = args.kv_heads if args.kv_heads is not None else preset.kv_heads
        head_dim = args.head_dim if args.head_dim is not None else preset.head_dim
    else:
        if args.params_b is None or args.layers is None or args.kv_heads is None:
            parser.error("Provide --preset OR specify --params-b, --layers, and --kv-heads.")
        label = f"Custom-{args.params_b:g}B"
        params_b = args.params_b
        layers = args.layers
        kv_heads = args.kv_heads
        head_dim = args.head_dim if args.head_dim is not None else 128

    if args.parallel < 1:
        parser.error("--parallel must be >= 1.")

    if args.total_ctx is not None:
        if args.total_ctx < args.parallel:
            parser.error("--total-ctx must be >= --parallel.")
        ctx_per_slot = args.total_ctx // args.parallel
    else:
        ctx_per_slot = args.ctx_per_slot

    breakdown = estimate_deployment(
        model_label=label,
        params_b=params_b,
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        quant=args.quant,
        kv_type=args.kv_type,
        ctx_per_slot=ctx_per_slot,
        parallel_slots=args.parallel,
        ram_gib=args.ram_gb,
        vram_gib=args.vram_gb,
        unified_memory=args.unified_memory,
        os_overhead_gib=args.os_overhead_gb,
        ram_bw_gbs=args.ram_bw_gbs,
        vram_bw_gbs=args.vram_bw_gbs,
        vram_reserve_gib=args.vram_reserve_gb,
        ubatch=args.ubatch,
    )

    if args.json:
        print(json.dumps(asdict(breakdown), indent=2))
    else:
        print(format_report(breakdown))

    return 0 if breakdown.fits_memory else 2


if __name__ == "__main__":
    sys.exit(main())
