# Worked Example: PyTorch -> ONNX Export, Dynamic INT8 Quantization, and CPU Latency Benchmarking

This end-to-end executable example demonstrates how to:
1. Audit the local CPU/RAM/runtime environment.
2. Export a trained PyTorch sequence classifier (`nn.TransformerEncoder` + linear head) to ONNX.
3. Verify numerical parity between PyTorch and ONNX Runtime FP32.
4. Quantize the ONNX graph with **dynamic INT8 quantization** (appropriate for `Linear`/Attention-dominated CPU models).
5. Benchmark PyTorch eager FP32 vs. ONNX Runtime FP32 vs. ONNX Runtime INT8 with proper thread pinning, untimed warmups, `p50`/`p95`/`p99` latency, file size, and validation accuracy parity.

---

## Prerequisites

Inspect versions before running (verified for PyTorch 2.5+, ONNX 1.16+, ONNX Runtime 1.19+):

```bash
python3 -c "import torch, onnx, onnxruntime as ort; print('torch:', torch.__version__, 'onnx:', onnx.__version__, 'ort:', ort.__version__, 'providers:', ort.get_available_providers())"
```

---

## Complete Benchmark Script (`benchmark_onnx_int8.py`)

```python
#!/usr/bin/env python3
"""Export a PyTorch Transformer classifier to ONNX, quantize to dynamic INT8,
verify output/accuracy parity, and benchmark p50/p95/p99 CPU latency.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic


class CompactSequenceClassifier(nn.Module):
    """Compact Transformer encoder classifier (Linear/Attention heavy -> ideal for dynamic INT8)."""

    def __init__(
        self,
        vocab_size: int = 8000,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        x = self.encoder(x)
        pooled = x.mean(dim=1)
        return self.head(pooled)


def make_ort_session(model_path: Path, intra_threads: int) -> ort.InferenceSession:
    """Create a tuned CPU ONNX Runtime session with explicit thread pinning."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def summarize_latencies(latencies_ms: list[float], batch_size: int) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": mean_ms,
        "throughput_sps": (batch_size * 1000.0) / mean_ms,
    }


def benchmark_callable(
    fn,
    warmup_iters: int = 20,
    timed_iters: int = 100,
    use_cuda: bool = False,
) -> list[float]:
    """Run untimed warmups followed by synchronized wall-clock measurements."""
    for _ in range(warmup_iters):
        _ = fn()
    if use_cuda:
        torch.cuda.synchronize()

    latencies_ms: list[float] = []
    for _ in range(timed_iters):
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = fn()
        if use_cuda:
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return latencies_ms


def main() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # Pin physical cores (avoid oversubscribing SMT/logical threads in containers)
    logical_cpus = os.cpu_count() or 4
    intra_threads = max(1, min(4, logical_cpus // 2 or 1))
    torch.set_num_threads(intra_threads)

    batch_size = 1
    seq_len = 128
    val_samples = 64

    model = CompactSequenceClassifier().eval()
    sample_ids = torch.randint(0, 8000, (batch_size, seq_len), dtype=torch.long)
    val_ids_np = rng.integers(0, 8000, size=(val_samples, seq_len), dtype=np.int64)
    val_ids_torch = torch.from_numpy(val_ids_np)

    # Reference FP32 predictions on held-out validation batch
    with torch.inference_mode():
        ref_val_logits = model(val_ids_torch).numpy()
    ref_preds = ref_val_logits.argmax(axis=1)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fp32_onnx = tmp_dir / "classifier_fp32.onnx"
        int8_onnx = tmp_dir / "classifier_int8_dynamic.onnx"

        # 1. Export to ONNX with dynamic batch & sequence length
        with torch.inference_mode():
            torch.onnx.export(
                model,
                (sample_ids,),
                str(fp32_onnx),
                input_names=["input_ids"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "seq_len"},
                    "logits": {0: "batch"},
                },
                opset_version=17,
                do_constant_folding=True,
            )

        # 2. Structural & numerical parity verification
        onnx_model = onnx.load(str(fp32_onnx))
        onnx.checker.check_model(onnx_model)

        ort_fp32 = make_ort_session(fp32_onnx, intra_threads=intra_threads)
        ort_fp32_val_logits = ort_fp32.run(["logits"], {"input_ids": val_ids_np})[0]
        np.testing.assert_allclose(ref_val_logits, ort_fp32_val_logits, rtol=1e-3, atol=1e-4)

        # 3. Dynamic INT8 quantization (quantizes Linear/MatMul weights offline; activations dynamic)
        # Note: For Conv-heavy CNNs, run onnxruntime.quantization.shape_inference.quant_pre_process
        # followed by quantize_static with a representative calibration DataReader instead.
        quantize_dynamic(
            model_input=str(fp32_onnx),
            model_output=str(int8_onnx),
            weight_type=QuantType.QInt8,
        )
        ort_int8 = make_ort_session(int8_onnx, intra_threads=intra_threads)
        ort_int8_val_logits = ort_int8.run(["logits"], {"input_ids": val_ids_np})[0]

        # 4. Accuracy & logit drift check on held-out validation data
        int8_preds = ort_int8_val_logits.argmax(axis=1)
        pred_agreement = float((int8_preds == ref_preds).mean())
        max_logit_err = float(np.abs(ref_val_logits - ort_int8_val_logits).max())

        # 5. Latency benchmarks (batch_size=1 interactive SLA)
        sample_np = sample_ids.numpy()

        def run_torch_eager() -> torch.Tensor:
            with torch.inference_mode():
                return model(sample_ids)

        pt_stats = summarize_latencies(benchmark_callable(run_torch_eager), batch_size)
        fp32_stats = summarize_latencies(
            benchmark_callable(lambda: ort_fp32.run(["logits"], {"input_ids": sample_np})),
            batch_size,
        )
        int8_stats = summarize_latencies(
            benchmark_callable(lambda: ort_int8.run(["logits"], {"input_ids": sample_np})),
            batch_size,
        )

        print(f"CPU logical={logical_cpus}, pinned intra_op_num_threads={intra_threads}")
        print(f"FP32 ONNX size: {fp32_onnx.stat().st_size / 1e6:.2f} MB")
        print(f"INT8 ONNX size: {int8_onnx.stat().st_size / 1e6:.2f} MB")
        print(f"INT8 vs FP32 validation argmax agreement: {pred_agreement * 100:.2f}% (max |diff|={max_logit_err:.4f})")
        print("-" * 78)
        print(f"{'Runtime':<24} {'p50 (ms)':>10} {'p95 (ms)':>10} {'p99 (ms)':>10} {'Throughput':>14}")
        for label, s in [
            ("PyTorch Eager FP32", pt_stats),
            ("ONNX Runtime FP32", fp32_stats),
            ("ONNX Runtime INT8 Dyn", int8_stats),
        ]:
            print(
                f"{label:<24} {s['p50_ms']:>10.2f} {s['p95_ms']:>10.2f} "
                f"{s['p99_ms']:>10.2f} {s['throughput_sps']:>11.1f}/s"
            )
        print(f"Median speedup (INT8 vs PyTorch eager): {pt_stats['p50_ms'] / int8_stats['p50_ms']:.2f}x")


if __name__ == "__main__":
    main()
```

---

## How to Interpret Results & Promotion Criteria

Before promoting the quantized ONNX model to production:

1. **Metric retention:** Verify task metrics (F1, PR-AUC, macro-F1, and per-subgroup accuracy — not just top-1 argmax agreement on synthetic inputs) on your real held-out validation set. Reject dynamic INT8 if the drop exceeds your tolerance (e.g., $> 0.5\text{–}1.0\%$); switch to static PTQ with calibration or QAT.
2. **Thread sweep under production concurrency:** Re-run with your actual FastAPI/Gunicorn worker count $W$ and `intra_op_num_threads = max(1, physical_cores // W)` to ensure OpenMP threads do not oversubscribe CPU cores and blow up `p99`.
3. **Static PTQ upgrade for CNNs:** If your model is convolution-heavy rather than `Linear`/Transformer-heavy, dynamic INT8 will leave Conv layers in FP32. Run `quant_pre_process` + `quantize_static` using a representative calibration sample drawn strictly from training/validation data (never the held-out test set).
