#!/usr/bin/env python3
"""Hardware-aware training and inference memory estimator (stdlib-only).

Estimates peak RAM/VRAM usage in GiB for neural network training and inference
from parameter count, numerical precision, optimizer state, activation shape,
and runtime overhead, then evaluates feasibility against hardware budgets.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass

GIB = 1024**3

WEIGHT_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "amp-fp16": 2.0,
    "amp-bf16": 2.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    # 4-bit NF4/INT4 weights + quantization scales/zeros metadata (~0.55 B/param)
    "int4": 0.55,
}

# Bytes per trainable parameter for (gradients, master_weights, optimizer_states)
OPTIMIZER_TRAINABLE_BYTES: dict[tuple[str, str], tuple[float, float, float]] = {
    # Pure FP32 training
    ("fp32", "adamw"): (4.0, 0.0, 8.0),
    ("fp32", "adamw-8bit"): (4.0, 0.0, 2.0),
    ("fp32", "sgd"): (4.0, 0.0, 0.0),
    ("fp32", "sgd-momentum"): (4.0, 0.0, 4.0),
    # Standard mixed precision (AMP): 2B active weights + 2B grads + 4B FP32 master + states
    ("amp-fp16", "adamw"): (2.0, 4.0, 8.0),
    ("amp-bf16", "adamw"): (2.0, 4.0, 8.0),
    ("amp-fp16", "adamw-8bit"): (2.0, 4.0, 2.0),
    ("amp-bf16", "adamw-8bit"): (2.0, 4.0, 2.0),
    ("amp-fp16", "sgd"): (2.0, 4.0, 0.0),
    ("amp-bf16", "sgd"): (2.0, 4.0, 0.0),
    ("amp-fp16", "sgd-momentum"): (2.0, 4.0, 4.0),
    ("amp-bf16", "sgd-momentum"): (2.0, 4.0, 4.0),
    # Pure half-precision weights without FP32 master copy
    ("bf16", "adamw"): (2.0, 0.0, 8.0),
    ("fp16", "adamw"): (2.0, 0.0, 8.0),
    ("bf16", "adamw-8bit"): (2.0, 0.0, 2.0),
    ("fp16", "adamw-8bit"): (2.0, 0.0, 2.0),
    ("bf16", "sgd"): (2.0, 0.0, 0.0),
    ("fp16", "sgd"): (2.0, 0.0, 0.0),
    ("bf16", "sgd-momentum"): (2.0, 0.0, 4.0),
    ("fp16", "sgd-momentum"): (2.0, 0.0, 4.0),
}


@dataclass(frozen=True)
class MemoryBreakdown:
    mode: str
    params_total: int
    params_trainable: int
    precision: str
    optimizer: str
    weights_gib: float
    gradients_gib: float
    master_weights_gib: float
    optimizer_states_gib: float
    activations_gib: float
    runtime_overhead_gib: float
    safety_margin_gib: float
    total_gib: float
    bytes_per_trainable_param: float
    verdict_vram: str | None
    verdict_ram: str | None
    warnings: list[str]
    recommendations: list[str]


def parse_param_count(raw: str) -> int:
    """Parse parameter counts like '125M', '1.5B', '700K', or '350000000'."""
    text = raw.strip().upper().replace("_", "").replace(",", "")
    multipliers = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000, "T": 1_000_000_000_000}
    if text and text[-1] in multipliers:
        value = float(text[:-1])
        result = int(round(value * multipliers[text[-1]]))
    else:
        result = int(round(float(text)))
    if result <= 0:
        raise argparse.ArgumentTypeError("Parameter count must be > 0.")
    return result


def estimate_transformer_activations_bytes(
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    layers: int,
    num_heads: int,
    act_bytes: float,
    grad_checkpointing: bool,
    flash_attention: bool,
) -> float:
    """Estimate Transformer training activation memory in bytes.

    Uses the Korthikanti et al. (2022) per-layer activation model:
    - Without FlashAttention: B * S * H * (17 * b_a) + B * a * S^2 * (2.5 * b_a)
      (equals 34*B*S*H + 5*B*a*S^2 bytes in FP16/BF16).
    - With FlashAttention/SDPA: omits the O(S^2) attention score/mask term.
    - With gradient checkpointing: stores only 1 input tensor per layer
      (L * B * S * H * b_a) plus 1 active layer's recomputation workspace.
    """
    per_layer_linear = batch_size * seq_len * hidden_size * (17.0 * act_bytes)
    per_layer_attn = (
        0.0 if flash_attention else batch_size * num_heads * (seq_len**2) * (2.5 * act_bytes)
    )
    per_layer_total = per_layer_linear + per_layer_attn

    if grad_checkpointing:
        stored_checkpoints = layers * batch_size * seq_len * hidden_size * act_bytes
        return stored_checkpoints + per_layer_total
    return layers * per_layer_total


def classify_budget(total_gib: float, budget_gib: float | None) -> str | None:
    if budget_gib is None:
        return None
    utilization = total_gib / budget_gib
    if utilization <= 0.85:
        return f"FEASIBLE ({total_gib:.2f} / {budget_gib:.2f} GiB, {utilization * 100:.1f}%)"
    if utilization <= 1.0:
        return f"TIGHT - RISK OF OOM ({total_gib:.2f} / {budget_gib:.2f} GiB, {utilization * 100:.1f}%)"
    return f"INFEASIBLE - WILL OOM ({total_gib:.2f} / {budget_gib:.2f} GiB, {utilization * 100:.1f}%)"


def estimate_memory(
    params_total: int,
    mode: str,
    precision: str,
    optimizer: str,
    trainable_fraction: float,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    layers: int,
    num_heads: int,
    grad_checkpointing: bool,
    flash_attention: bool,
    overhead_gib: float,
    safety_margin: float,
    vram_gib: float | None,
    ram_gib: float | None,
) -> MemoryBreakdown:
    warnings: list[str] = []
    recommendations: list[str] = []

    if not (0.0 < trainable_fraction <= 1.0):
        raise ValueError("--trainable-fraction must be in (0, 1].")
    if batch_size <= 0 or seq_len <= 0 or hidden_size <= 0 or layers <= 0 or num_heads <= 0:
        raise ValueError("Batch size, sequence length, hidden size, layers, and heads must be > 0.")

    params_trainable = int(round(params_total * trainable_fraction))
    params_frozen = params_total - params_trainable
    act_bytes = 4.0 if precision == "fp32" else 2.0

    if mode == "infer":
        weights_bytes = params_total * WEIGHT_BYTES[precision]
        grads_bytes = 0.0
        master_bytes = 0.0
        opt_bytes = 0.0
        # Peak single-layer transient activations + output workspace (non-LLM KV cache)
        activations_bytes = batch_size * seq_len * hidden_size * act_bytes * 8.0
        bptp = 0.0
        warnings.append(
            "Inference activation estimate covers transient forward buffers only; "
            "for autoregressive LLM KV-cache sizing, use local-llm-inference-optimization."
        )
    else:
        if precision in ("int8", "int4"):
            if trainable_fraction >= 1.0:
                raise ValueError(
                    f"Full-parameter training in {precision} is unsupported. "
                    "Use amp-bf16/amp-fp16/fp32, or pass --trainable-fraction < 1.0 "
                    "to model quantized frozen base + LoRA/QLoRA adapters."
                )
            # Frozen quantized base + trainable adapter parameters in AMP BF16
            weights_bytes = params_frozen * WEIGHT_BYTES[precision] + params_trainable * 2.0
            grad_b, master_b, opt_b = OPTIMIZER_TRAINABLE_BYTES[("amp-bf16", optimizer)]
            warnings.append(
                f"Modeling quantized frozen base ({precision}) + {trainable_fraction * 100:.2f}% "
                "trainable adapter params in AMP BF16. Hand off LoRA/QLoRA training details "
                "to transfer-learning-and-fine-tuning."
            )
        else:
            weights_bytes = params_total * WEIGHT_BYTES[precision]
            grad_b, master_b, opt_b = OPTIMIZER_TRAINABLE_BYTES[(precision, optimizer)]
            if precision == "fp16":
                warnings.append(
                    "Pure FP16 training without FP32 master weights/GradScaler risks gradient "
                    "underflow and NaN loss; prefer amp-bf16 or amp-fp16."
                )

        grads_bytes = params_trainable * grad_b
        master_bytes = params_trainable * master_b
        opt_bytes = params_trainable * opt_b
        activations_bytes = estimate_transformer_activations_bytes(
            batch_size=batch_size,
            seq_len=seq_len,
            hidden_size=hidden_size,
            layers=layers,
            num_heads=num_heads,
            act_bytes=act_bytes,
            grad_checkpointing=grad_checkpointing,
            flash_attention=flash_attention,
        )
        active_weight_b = 2.0 if precision in ("int8", "int4") else WEIGHT_BYTES[precision]
        bptp = active_weight_b + grad_b + master_b + opt_b

    subtotal_gib = (
        (weights_bytes + grads_bytes + master_bytes + opt_bytes + activations_bytes) / GIB
        + overhead_gib
    )
    margin_gib = subtotal_gib * safety_margin
    total_gib = subtotal_gib + margin_gib

    verdict_vram = classify_budget(total_gib, vram_gib)
    verdict_ram = classify_budget(total_gib, ram_gib)

    needs_reduction = any(
        v is not None and (v.startswith("TIGHT") or v.startswith("INFEASIBLE"))
        for v in (verdict_vram, verdict_ram)
    )
    if needs_reduction and mode == "train":
        if precision == "fp32":
            recommendations.append("Switch from fp32 to amp-bf16 (or amp-fp16 with GradScaler) to halve activations.")
        if not grad_checkpointing and (activations_bytes / GIB) > 0.5:
            recommendations.append("Enable --grad-checkpointing (torch.utils.checkpoint) to cut activation memory 70-90%.")
        if not flash_attention and seq_len >= 512:
            recommendations.append("Use PyTorch SDPA / FlashAttention to eliminate O(S^2) attention activation buffers.")
        if batch_size > 1:
            recommendations.append(
                f"Reduce micro-batch size below {batch_size} and compensate with gradient accumulation."
            )
        if optimizer == "adamw":
            recommendations.append("Consider 8-bit AdamW (adamw-8bit) or SGD to cut optimizer state memory.")
        if trainable_fraction >= 1.0:
            recommendations.append(
                "Freeze backbone layers or use LoRA/QLoRA (hand off to transfer-learning-and-fine-tuning)."
            )
    elif needs_reduction and mode == "infer":
        if precision in ("fp32", "amp-fp16", "amp-bf16"):
            recommendations.append("Convert weights to fp16/bf16 (GPU) or dynamic/static int8 (CPU/ONNX Runtime).")
        if batch_size > 1:
            recommendations.append("Reduce inference batch size or evaluate a smaller distilled student model.")

    return MemoryBreakdown(
        mode=mode,
        params_total=params_total,
        params_trainable=params_trainable,
        precision=precision,
        optimizer=optimizer if mode == "train" else "none",
        weights_gib=round(weights_bytes / GIB, 4),
        gradients_gib=round(grads_bytes / GIB, 4),
        master_weights_gib=round(master_bytes / GIB, 4),
        optimizer_states_gib=round(opt_bytes / GIB, 4),
        activations_gib=round(activations_bytes / GIB, 4),
        runtime_overhead_gib=round(overhead_gib, 4),
        safety_margin_gib=round(margin_gib, 4),
        total_gib=round(total_gib, 4),
        bytes_per_trainable_param=round(bptp, 2),
        verdict_vram=verdict_vram,
        verdict_ram=verdict_ram,
        warnings=warnings,
        recommendations=recommendations,
    )


def format_report(b: MemoryBreakdown) -> str:
    lines = [
        "=" * 68,
        f"Hardware-Aware Memory Estimate ({b.mode.upper()})",
        "=" * 68,
        f"Parameters (total / trainable): {b.params_total:,} / {b.params_trainable:,}",
        f"Precision / Optimizer:          {b.precision} / {b.optimizer}",
    ]
    if b.mode == "train":
        lines.append(f"Static state per trainable param: {b.bytes_per_trainable_param:.1f} bytes")
    lines.extend(
        [
            "-" * 68,
            f"  Weights:               {b.weights_gib:8.3f} GiB",
            f"  Gradients:             {b.gradients_gib:8.3f} GiB",
            f"  FP32 Master Weights:   {b.master_weights_gib:8.3f} GiB",
            f"  Optimizer States:      {b.optimizer_states_gib:8.3f} GiB",
            f"  Activations / Buffer:  {b.activations_gib:8.3f} GiB",
            f"  Runtime Overhead:      {b.runtime_overhead_gib:8.3f} GiB",
            f"  Safety Margin:         {b.safety_margin_gib:8.3f} GiB",
            "-" * 68,
            f"  TOTAL ESTIMATED PEAK:  {b.total_gib:8.3f} GiB",
            "=" * 68,
        ]
    )
    if b.verdict_vram:
        lines.append(f"GPU VRAM Verdict: {b.verdict_vram}")
    if b.verdict_ram:
        lines.append(f"Host RAM Verdict: {b.verdict_ram}")
    if b.warnings:
        lines.append("\nWarnings:")
        for w in b.warnings:
            lines.append(f"  - {w}")
    if b.recommendations:
        lines.append("\nRecommended Mitigations:")
        for r in b.recommendations:
            lines.append(f"  - {r}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate training or inference RAM/VRAM budgets and check hardware feasibility."
    )
    parser.add_argument(
        "--params",
        type=parse_param_count,
        required=True,
        help="Total model parameters (e.g., 125M, 1B, 350000000).",
    )
    parser.add_argument(
        "--mode",
        choices=("train", "infer"),
        default="train",
        help="Workload mode (default: train).",
    )
    parser.add_argument(
        "--precision",
        choices=tuple(WEIGHT_BYTES.keys()),
        default="amp-bf16",
        help="Weight/compute precision (default: amp-bf16).",
    )
    parser.add_argument(
        "--optimizer",
        choices=("adamw", "adamw-8bit", "sgd", "sgd-momentum"),
        default="adamw",
        help="Optimizer for training mode (default: adamw).",
    )
    parser.add_argument(
        "--trainable-fraction",
        type=float,
        default=1.0,
        help="Fraction of parameters that are trainable in (0, 1] (default: 1.0).",
    )
    parser.add_argument("-b", "--batch-size", type=int, default=8, help="Micro-batch size (default: 8).")
    parser.add_argument("-s", "--seq-len", type=int, default=512, help="Sequence length (default: 512).")
    parser.add_argument("-H", "--hidden-size", type=int, default=768, help="Hidden dimension H (default: 768).")
    parser.add_argument("-L", "--layers", type=int, default=12, help="Number of layers L (default: 12).")
    parser.add_argument("--num-heads", type=int, default=12, help="Attention heads per layer (default: 12).")
    parser.add_argument(
        "--grad-checkpointing",
        action="store_true",
        help="Enable activation/gradient checkpointing.",
    )
    parser.add_argument(
        "--flash-attention",
        action="store_true",
        help="Assume fused SDPA/FlashAttention (no O(S^2) attention matrix storage).",
    )
    parser.add_argument(
        "--overhead-gb",
        type=float,
        default=1.0,
        help="CUDA/framework context & workspace overhead in GiB (default: 1.0).",
    )
    parser.add_argument(
        "--safety-margin",
        type=float,
        default=0.15,
        help="Allocator fragmentation safety margin fraction (default: 0.15).",
    )
    parser.add_argument("--vram-gb", type=float, default=None, help="Target GPU VRAM budget in GiB.")
    parser.add_argument("--ram-gb", type=float, default=None, help="Target host RAM budget in GiB.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output instead of formatted text.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = estimate_memory(
            params_total=args.params,
            mode=args.mode,
            precision=args.precision,
            optimizer=args.optimizer,
            trainable_fraction=args.trainable_fraction,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            hidden_size=args.hidden_size,
            layers=args.layers,
            num_heads=args.num_heads,
            grad_checkpointing=args.grad_checkpointing,
            flash_attention=args.flash_attention,
            overhead_gib=args.overhead_gb,
            safety_margin=args.safety_margin,
            vram_gib=args.vram_gb,
            ram_gib=args.ram_gb,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(asdict(result), indent=2))
    else:
        print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
