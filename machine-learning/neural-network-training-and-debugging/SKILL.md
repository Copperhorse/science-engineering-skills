---
name: neural-network-training-and-debugging
description: Systematically diagnose and fix neural network training failures, convergence stalls, vanishing/exploding gradients, NaN/Inf loss spikes, and bias-vs-variance misdiagnoses in PyTorch. Use when training loss stays flat, diverges, or spikes; when choosing weight initialization (Kaiming, Xavier, 1/sqrt(2L) residual scaling), activations (ReLU/GELU/SiLU/SwiGLU), normalization (BatchNorm/GroupNorm/LayerNorm/RMSNorm, Pre-LN vs Post-LN), learning-rate schedules (LR range test, linear warmup, cosine decay), gradient clipping, mixed-precision stability (FP16 overflow vs BF16), or regularization (dropout, AdamW decoupled weight decay). Hand off clean training loop scaffolding to pytorch-model-development, VRAM/throughput/OOM budgeting to hardware-aware-ml-training-and-inference, pretrained adaptation/LoRA to transfer-learning-and-fine-tuning, and split/leakage audits to model-validation-and-data-leakage-audit.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: machine-learning
---

# Neural Network Training and Debugging

## 1. Purpose & Scope

Apply a **hypothesis-driven debugging ladder** to isolate and fix neural network optimization, gradient flow, numerical stability, and generalization failures—never blind hyperparameter sweeps. Separate **optimization bugs** (wiring, init, LR, norm, precision) from **underfitting** (high bias) and **overfitting** (high variance) using quantitative probes before changing architecture or regularization.

### Explicit Scope Boundaries & Handoffs
| When You Need To... | Hand Off To |
|---|---|
| Build clean `Dataset`/`DataLoader`, training loops, or checkpoint I/O | `pytorch-model-development` |
| Budget VRAM/RAM, fix OOMs, or tune throughput/grad accumulation | `hardware-aware-ml-training-and-inference` |
| Adapt pretrained backbones, freeze layers, or run LoRA/QLoRA | `transfer-learning-and-fine-tuning` |
| Justify deep learning vs. linear/tree/heuristic baselines | `ml-problem-framing-and-baselines` |
| Audit train/val/test split contamination or target leakage | `model-validation-and-data-leakage-audit` |
| Select operational metrics, calibrate probabilities, or tune thresholds | `model-evaluation-and-threshold-optimization` |
| Segment errors, inspect residuals, or audit subgroup fairness | `model-error-analysis-and-interpretability` |
| Track experiments, seeds, configs, and artifact lineage | `experiment-tracking-and-reproducibility` |
| Conduct an independent pre-launch audit of methodology and baselines | `scientific-methodology-reviewer` |

---

## 2. When to Activate

- Training loss stays flat, oscillates wildly, diverges, or turns `NaN`/`Inf` (immediately or mid-run).
- A model cannot overfit a tiny 2–16 example batch or shows worse training loss than a constant-prediction baseline.
- Suspected vanishing/exploding gradients, dead ReLUs, activation variance drift, or attention logit blowup.
- Train vs. eval metric collapse (e.g., BatchNorm running-stat drift or forgotten `model.eval()`).
- Selecting initialization, activation functions, normalization (BatchNorm vs. GroupNorm vs. LayerNorm/RMSNorm; Pre-LN vs. Post-LN), LR schedules, clipping, or regularization (`AdamW` weight decay, dropout).
- Mixed-precision instability (FP16 overflow/underflow vs. BF16) or post-warmup Transformer loss spikes.

---

## 3. Prerequisites & Initial Inspection

Before changing any model code, verify runtime capabilities, numerical types, and raw batch invariants:

```bash
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), \
  'bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

Inspect one batch of `(inputs, targets)` directly—never assume upstream preprocessing succeeded:
- **Shapes & dtypes:** Verify broadcast alignment (`[B, C]` logits vs. `[B]` `int64` class indices for `CrossEntropyLoss`; `[B, 1]` vs. `[B]` mismatch silently broadcasts in MSE/BCE!).
- **Value ranges & finiteness:** Assert `torch.isfinite(x).all()`, check input mean/std (unnormalized features in `[0, 255]` or `1e6` saturate activations immediately), and verify label min/max (`0 <= y < C`) and class balance.
- **Loss wiring:** Confirm raw unnormalized logits enter `CrossEntropyLoss` / `BCEWithLogitsLoss` (never pre-applied `softmax`/`sigmoid`).

---

## 4. Decision-Making Framework

### Failure-Mode Triage Decision Tree
1. **Does step-0 loss match analytical random-guessing loss** (e.g., $\ln(C)$ for uniform $C$-class CE)?
   - *No* -> Fix loss wiring, label range, input scaling, or output initialization **before training**.
2. **With dropout/augmentation OFF, can the model drive loss near 0 on 2–16 examples in <=200 steps?**
   - *No* -> **Optimization or wiring bug** (detached graph, missing `zero_grad()`, wrong LR, vanishing/exploding gradients, bad init/norm). **Never** add layers or regularization here.
3. **On full data, does training loss drop smoothly to target performance?**
   - *No* -> Check gradient norms, dead neurons, LR schedule/warmup, BatchNorm batch size, or capacity (underfitting).
4. **Does validation loss diverge while training loss drops?**
   - *Yes* -> **Overfitting** (high variance) or train/eval mode mismatch. Verify `model.eval()` and BatchNorm stats first, then apply decoupled weight decay, augmentation, dropout, or early stopping.

### Core Component Selection Matrix
| Decision | Recommended Default | When to Switch / Avoid |
|---|---|---|
| **Initialization** | Kaiming/He (`kaiming_normal_`) for ReLU/LeakyReLU/SiLU; Xavier/Glorot for tanh/sigmoid | Deep residual/Transformer output projections: scale std by $1/\sqrt{2L}$ ($L$ = residual blocks) to keep residual variance $O(1)$. |
| **Activation** | `GELU` / `SiLU` (Transformers/modern nets) or `ReLU` (simple CNNs/MLPs) | Switch from `ReLU` to `LeakyReLU`/`GELU`/`SiLU` if dead-ReLU fraction exceeds 20–30%. Use `SwiGLU` in modern LLM FFNs (adjust hidden width by $2/3$ for parameter parity). |
| **Normalization** | Vision large-batch (`B>=16`): `BatchNorm`; Vision small-batch (`B<16`): `GroupNorm`; Sequences/Transformers: `LayerNorm` or `RMSNorm` | Avoid `BatchNorm` on tiny batches (`B<=4`) or variable-length sequences. Use **Pre-LN** over **Post-LN** in deep Transformers for stable gradients without fragile warmup tuning. |
| **Optimizer & WD** | `AdamW` with decoupled weight decay (`1e-2` to `1e-4`), excluding biases and 1D norm/embedding weights | Avoid coupled L2 penalty in `Adam`; SGD+momentum (`0.9`) remains competitive for CNNs with strong cosine schedules. |
| **LR Schedule** | Linear warmup (1–10% steps) + cosine decay to `0.01x–0.1x` peak LR | Essential for `AdamW`, Transformers, and large batches. Use `ReduceLROnPlateau` only for irregular validation curves without fixed step budgets. Scale LR linearly (SGD) or by $\sqrt{k}$ (AdamW) when scaling batch size $k\times$. |
| **Mixed Precision** | `torch.bfloat16` on Ampere+ GPUs (no `GradScaler` needed) | Use `float16` only on older GPUs **with** `torch.amp.GradScaler`; FP16 overflows at $65{,}504$. Keep losses, softmax, and norm reductions in FP32. |
| **Grad Clipping** | Global L2 norm `clip_grad_norm_(params, max_norm=1.0)` | Prefer norm clipping (preserves gradient direction) over `clip_grad_value_` (distorts direction; reserve for extreme outlier elements). |

Open [references/nn-diagnostic-playbook.md](references/nn-diagnostic-playbook.md) when mapping specific training curves/symptoms to exact diagnostic probes, analytical initial-loss formulas, or Pre-LN/Post-LN and normalization details.

---

## 5. Step-by-Step Debugging Workflow

1. **Record a Simple Baseline:** Compute trivial constant/prior-class loss and verify the model's step-0 loss matches the analytical expectation (e.g., $\ln(C)$ for $C$-class uniform logits; see [references/nn-diagnostic-playbook.md](references/nn-diagnostic-playbook.md)).
2. **Isolate & Overfit One Tiny Batch (2–16 Examples):** Turn **off** dropout, stochastic depth, weight decay, and random data augmentation. Train on a single fixed batch. Loss must collapse near 0 (e.g., `< 1e-2`). If it fails, halt scaling and inspect graph wiring, labels, and gradients.
3. **Instrument Gradient & Activation Telemetry:** Attach forward/backward hooks logging per-layer activation mean/std, zero-activation (dead ReLU) fraction, per-layer gradient L2 norm, and update-to-weight ratio ($\|\Delta W\|_2 / \|W\|_2$, healthy ballpark $\approx 10^{-3}$).
4. **Calibrate Learning Rate & Warmup:** Run a short LR range test (exponential sweep over 100–300 steps on fresh weights) to locate the steepest loss descent before divergence; set peak LR ~3–10x below the divergence cliff and add linear warmup.
5. **Scale Up & Separate Bias vs. Variance:** Re-enable full dataset and logging every $N$ steps. Diagnose underfitting vs. overfitting using train/val gap **only after** confirming healthy gradient flow and clean `eval()` behavior.
6. **Change One Hypothesis at a Time:** Log the exact hypothesis, single change, seed, and before/after metrics for every intervention.

---

## 6. Technical Implementation (PyTorch 2.5+)

Inspect [examples/systematic-nn-debugging.md](examples/systematic-nn-debugging.md) for a complete, runnable end-to-end debugging session (broken model -> telemetry diagnosis -> verified fixes). Core reusable probes:

```python
import math
import torch
import torch.nn as nn

def check_initial_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                       criterion: nn.Module, num_classes: int) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = criterion(logits, y).item()
    expected = math.log(num_classes)  # uniform-logit CrossEntropy baseline
    return {"observed_loss": loss, "expected_uniform_ce": expected,
            "abs_diff": abs(loss - expected), "logit_std": logits.std().item()}

def build_adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]

def grad_norm_snapshot(model: nn.Module) -> dict[str, float]:
    stats: dict[str, float] = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            g = p.grad.detach()
            stats[name] = float(g.norm(2).item()) if torch.isfinite(g).all() else float("nan")
    return stats
```

Modern mixed-precision + gradient clipping step (PyTorch 2.5+/2.6+ API):

```python
device_type = "cuda" if torch.cuda.is_available() else "cpu"
use_bf16 = device_type == "cuda" and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = torch.amp.GradScaler(device_type, enabled=(device_type == "cuda" and not use_bf16))

optimizer.zero_grad(set_to_none=True)
with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
    logits = model(x)
    loss = criterion(logits.float(), y)  # keep loss reduction in FP32

scaler.scale(loss).backward()
scaler.unscale_(optimizer)  # MUST unscale before clipping or inspecting grad norms
total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
scaler.step(optimizer)
scaler.update()
```

For targeted NaN backward tracing (debug runs **only**, never production):
```python
with torch.autograd.detect_anomaly(check_nan=True):
    loss.backward()
```

---

## 7. Validation & Quality Assurance

Every debugging fix must pass objective gates before resuming full training:
- **Initial-Loss Gate:** Step-0 loss is finite and within ~10–20% of the analytical baseline (accounting for class prior bias init if applied).
- **Single-Batch Overfit Gate:** On 2–16 fixed examples (regularization off), loss converges near zero (`< 1e-2` for CE, `< 1e-4` normalized MSE) and accuracy hits ~100%.
- **Gradient Health Gate:** All trainable layers receive non-zero, finite gradients (`1e-5 <= layer_grad_norm <= 1e2`), ratio between first and last layer stays within ~$10^2$–$10^3$, and no `NaN`/`Inf` appears in weights or grads.
- **Train/Eval Parity Gate:** Evaluating the *same* training batch under `model.train()` vs. `model.eval()` yields consistent predictions once BatchNorm running stats warm up; no unintended dropout remains active in eval.
- **Step-Order Gate:** Confirm `optimizer.step()` precedes `scheduler.step()`, `zero_grad()` runs each step, and `scaler.unscale_(optimizer)` precedes `clip_grad_norm_`.

---

## 8. Failure Modes & Troubleshooting

| Symptom | Most Likely Root Cause | First Diagnostic Probe |
|---|---|---|
| **Loss stuck at $\ln(C)$ from step 0** | Detached tensor, wrong LR, `softmax` before `CrossEntropyLoss`, or zeroed/frozen params | Verify `p.grad` non-zero on first/last layers; run 8-sample overfit test. |
| **Loss explodes / `NaN` within <50 steps** | LR too high, unnormalized inputs, bad init, or log/div-by-zero in custom loss | Log `x.abs().max()`, `logits.abs().max()`, and per-layer grad norms; test FP32 + 10x lower LR. |
| **Sudden Transformer spike / `NaN` at step 300–2000** | FP16 overflow (>65,504), Post-LN instability, missing warmup, or attention logit growth | Check `total_grad_norm` trend & `scaler.get_scale()`; switch to BF16 + Pre-LN + warmup + clipping. |
| **Train loss high, val loss lower** | Dropout active in train only, heavy train augmentation, or epoch-averaged train loss vs. end-of-epoch val loss | Evaluate train subset in `model.eval()` without augmentation to compare apples-to-apples. |
| **Good train accuracy, terrible eval accuracy** | BatchNorm running-stat mismatch (`B` too small, huge momentum, or domain shift) or leaked eval bug | Compare `eval()` vs. `train()` on validation batch; switch to `GroupNorm`/`LayerNorm` if `B < 16`. |

For the complete 10-symptom matrix, exact formulas, and architectural trade-offs, open [references/nn-diagnostic-playbook.md](references/nn-diagnostic-playbook.md).

---

## 9. Performance & Resource Optimization

- **Never leave `torch.autograd.detect_anomaly(True)` enabled in production:** It slows backward passes by 2–10x and inflates memory; wrap only a short reproducing slice (`<= 20` steps).
- **Avoid per-step GPU-to-CPU sync stalls:** Calling `.item()` on every layer norm every step forces CUDA synchronization. Log detailed per-layer histograms every `N` steps (e.g., `N = 50–200`) and compute global grad norm on-device.
- **Debug on small, fast slices first:** Run initial-loss, single-batch overfit, and hook probes on CPU or a single GPU before launching multi-hour runs.
- **Prefer BF16 over FP16 on Ampere+ hardware:** Eliminates `GradScaler` skipped steps and FP16 dynamic-range underflow/overflow without sacrificing throughput. Hand off full VRAM/OOM/batching budgets to `hardware-aware-ml-training-and-inference`.

---

## 10. Security, Privacy & Responsible Engineering

- **Safe checkpoint inspection:** Always load checkpoints with `torch.load(path, map_location="cpu", weights_only=True)` (PyTorch 2.6+ default) to prevent arbitrary code execution via untrusted pickle payloads.
- **Protect sensitive inputs in debug dumps:** Never write raw PII, medical/financial text, or unredacted user images into diagnostic logs, TensorBoard/W&B artifacts, or crash dumps—log tensor statistics (shape, dtype, min/max/quantiles, finite counts) instead.
- **Guard against silent minority-class collapse:** During imbalance debugging (weighted CE, focal loss, clipping), monitor per-class recall and loss slices—overall loss can drop smoothly while the network collapses to predicting majority classes.

---

## 11. Output Expectations

Every debugging response or diagnostic report must strictly separate observed evidence from hypotheses and deliver:
1. **Observed Telemetry:** Exact runtime versions, dtype/precision, step-0 loss vs. analytical baseline, single-batch overfit result, and measured per-layer gradient/activation statistics.
2. **Root-Cause Diagnosis:** Ranked hypotheses tied directly to measured anomalies (distinguishing wiring/optimization failure from bias or variance).
3. **Minimal Targeted Fix:** Exact code diff or parameter change (one variable per hypothesis) with rationale.
4. **Verification Evidence:** Re-run command/probe outputs confirming the pass gates (initial loss, single-batch overfit, finite gradients, stabilized full-run curve) and explicit remaining risks or handoffs.

---

## 12. References

### Local Skill Resources
- **[references/nn-diagnostic-playbook.md](references/nn-diagnostic-playbook.md)** — Open when mapping a specific training failure symptom to probes and fixes, verifying analytical initial-loss formulas, tuning Pre-LN vs. Post-LN / normalization layers, or separating bias, variance, and optimization failure.
- **[examples/systematic-nn-debugging.md](examples/systematic-nn-debugging.md)** — Open when you need an executable PyTorch 2.5+ diagnostic template implementing analytical initial-loss checks, single-batch overfit probes, forward/backward hook telemetry, and verified fixes for both collapsing MLPs and spiking FP16 Transformers.

### Verified Official Documentation & Foundational Literature
- PyTorch Autograd & Numerical Stability (`detect_anomaly`, `clip_grad_norm_`): https://pytorch.org/docs/stable/autograd.html
- PyTorch Automatic Mixed Precision (`torch.amp`): https://pytorch.org/docs/stable/amp.html
- PyTorch Initialization (`torch.nn.init`) & Optimizers (`AdamW`, schedulers): https://pytorch.org/docs/stable/nn.init.html
- He et al. (2015), *Delving Deep into Rectifiers* (Kaiming Init); Glorot & Bengio (2010), *Understanding the Difficulty of Training Deep Feedforward Neural Networks*; Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture* (Pre-LN vs. Post-LN); Loshchilov & Hutter (2019), *Decoupled Weight Decay Regularization* (`AdamW`); Smith (2017), *Cyclical Learning Rates for Training Neural Networks* (LR Range Test).
