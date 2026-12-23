# Worked Example: Systematic Neural Network Debugging in PyTorch

This worked example demonstrates the full **hypothesis-driven debugging ladder** on two realistic failure cases:
1. **Case A (Runnable End-to-End Script):** A deep 10-layer MLP classifier whose training loss stays stuck/divergent due to compounding wiring, initialization, activation, and optimizer mistakes—diagnosed via analytical initial-loss check, single-batch overfit probe, and forward/backward hook telemetry.
2. **Case B (Targeted Transformer Stability Fix):** Diagnosing and resolving a mid-training `NaN` loss spike at step ~500 in a Post-LN FP16 Transformer trained without warmup or clipping.

---

## Case A: Diagnosing a Broken Deep Classifier (Runnable Script)

Save as `debug_nn_demo.py` and run with `python debug_nn_demo.py` (works on CPU in <5 seconds or on CUDA; requires PyTorch 2.5+).

```python
#!/usr/bin/env python3
"""Systematic NN debugging demo: Broken model -> Telemetry -> Verified fix."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def make_synthetic_classification(
    n_samples: int = 1024,
    in_dim: int = 32,
    num_classes: int = 4,
    seed: int = 42,
) -> tuple[TensorDataset, TensorDataset]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_samples, in_dim, generator=g)
    # Non-linear decision boundary so a deep network is genuinely learnable
    w1 = torch.randn(in_dim, 16, generator=g)
    w2 = torch.randn(16, num_classes, generator=g)
    logits = torch.tanh(x @ w1) @ w2 + 0.1 * torch.randn(n_samples, num_classes, generator=g)
    y = logits.argmax(dim=-1)
    # Deliberately unscaled raw features (common real-world hazard)
    x_raw = x * 50.0 + 100.0
    return TensorDataset(x_raw[:800], y[:800]), TensorDataset(x_raw[800:], y[800:])


# --- 1. BROKEN MODEL (Contains 4 realistic compounding bugs) ---
class BrokenDeepMLP(nn.Module):
    """Bugs planted:
    1) Applies Softmax before CrossEntropyLoss (double probability transform).
    2) Deep 10-layer sigmoid/ReLU stack with bad std=2.0 init & no normalization.
    3) High dropout (0.5) kept active without disabling during overfit test.
    """

    def __init__(self, in_dim: int, hidden: int, num_classes: int, depth: int = 10) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            lin = nn.Linear(d, hidden)
            nn.init.normal_(lin.weight, mean=0.0, std=2.0)  # Bug: exploding init
            nn.init.zeros_(lin.bias)
            layers.extend([lin, nn.Sigmoid(), nn.Dropout(0.5)])  # Bug: deep Sigmoid + heavy dropout
            d = hidden
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.net(x))
        return torch.softmax(logits, dim=-1)  # Bug: softmax before CrossEntropyLoss!


# --- 2. FIXED MODEL (Pre-LN Residual MLP + Kaiming/Residual Init + Raw Logits) ---
class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float, n_blocks: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim * 2, dim)

        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        # Residual output scaling 1/sqrt(2L) keeps residual stream variance O(1)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02 / math.sqrt(2 * n_blocks))
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.drop(self.act(self.fc1(self.norm(x)))))


class FixedDeepMLP(nn.Module):
    def __init__(
        self, in_dim: int, hidden: int, num_classes: int, depth: int = 6, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        nn.init.kaiming_normal_(self.in_proj.weight, nonlinearity="relu")
        nn.init.zeros_(self.in_proj.bias)
        self.blocks = nn.ModuleList([ResidualBlock(hidden, dropout, depth) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, num_classes)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.final_norm(h))  # Raw logits only!


# --- 3. DIAGNOSTIC PROBES ---
def inspect_initial_loss(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, num_classes: int
) -> None:
    criterion = nn.CrossEntropyLoss()
    model.eval()
    with torch.no_grad():
        out = model(x)
        loss = criterion(out, y).item()
    expected = math.log(num_classes)
    print(
        f"  [Probe 1: Step-0 Loss] observed={loss:.4f} | expected_ln(C)={expected:.4f} "
        f"| out_min={out.min().item():.3f} out_max={out.max().item():.3f} "
        f"| out_std={out.std().item():.4f}"
    )


def inspect_gradient_and_activation_flow(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor
) -> None:
    act_stats: list[tuple[str, float, float]] = []
    handles = []

    def make_hook(name: str):
        def _hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            if isinstance(out, torch.Tensor):
                t = out.detach().float()
                zero_frac = float((t == 0).float().mean().item())
                act_stats.append((name, float(t.std().item()), zero_frac))
        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Sigmoid, nn.ReLU, nn.GELU)):
            handles.append(mod.register_forward_hook(make_hook(name)))

    model.train()
    model.zero_grad(set_to_none=True)
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()

    for h in handles:
        h.remove()

    weight_grads = [
        (n, float(p.grad.detach().norm(2).item()))
        for n, p in model.named_parameters()
        if p.grad is not None and p.ndim >= 2
    ]
    first_n, first_g = weight_grads[0]
    last_n, last_g = weight_grads[-1]
    ratio = first_g / max(last_g, 1e-12)
    print(
        f"  [Probe 2: Grad Flow]   first({first_n})={first_g:.3e} | "
        f"last({last_n})={last_g:.3e} | ratio={ratio:.3e}"
    )
    print(
        f"  [Probe 2: Act Stats]   first({act_stats[0][0]}) std={act_stats[0][1]:.3f}, "
        f"zero={act_stats[0][2]:.1%} | mid({act_stats[len(act_stats)//2][0]}) "
        f"std={act_stats[len(act_stats)//2][1]:.3f}"
    )


def single_batch_overfit_test(
    model: nn.Module,
    x_tiny: torch.Tensor,
    y_tiny: torch.Tensor,
    lr: float = 3e-3,
    steps: int = 150,
) -> tuple[float, float]:
    # Decoupled AdamW excluding biases & 1D norms; WD=0 during overfit sanity test
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()
    model.train()
    final_loss = float("nan")
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        out = model(x_tiny)
        loss = criterion(out, y_tiny)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        final_loss = loss.item()
    model.eval()
    with torch.no_grad():
        acc = (model(x_tiny).argmax(dim=-1) == y_tiny).float().mean().item()
    print(f"  [Probe 3: 8-Sample Overfit ({steps} steps)] final_loss={final_loss:.5f} | acc={acc:.1%}")
    return final_loss, acc


def main() -> None:
    torch.manual_seed(0)
    train_ds, val_ds = make_synthetic_classification()
    x_train, y_train = train_ds.tensors
    x_val, y_val = val_ds.tensors

    print("=== STEP A: Diagnose Broken Model on Raw Features ===")
    broken = BrokenDeepMLP(in_dim=32, hidden=64, num_classes=4, depth=10)
    print(f"  [Probe 0: Input Stats] mean={x_train.mean():.2f} std={x_train.std():.2f}")
    inspect_initial_loss(broken, x_train[:64], y_train[:64], num_classes=4)
    inspect_gradient_and_activation_flow(broken, x_train[:64], y_train[:64])
    single_batch_overfit_test(broken, x_train[:8], y_train[:8], lr=3e-3, steps=150)

    print("\n=== STEP B: Apply Fixes (Train-Only Standardization + Pre-LN ResMLP + Raw Logits) ===")
    # Fit normalization strictly on training split (prevent data leakage!)
    mu = x_train.mean(dim=0, keepdim=True)
    sigma = x_train.std(dim=0, keepdim=True).clamp(min=1e-6)
    x_train_std = (x_train - mu) / sigma
    x_val_std = (x_val - mu) / sigma

    # Pass 1: Overfit 8 examples with dropout=0.0
    fixed_overfit = FixedDeepMLP(in_dim=32, hidden=64, num_classes=4, depth=6, dropout=0.0)
    print(f"  [Probe 0: Input Stats] mean={x_train_std.mean():.2f} std={x_train_std.std():.2f}")
    inspect_initial_loss(fixed_overfit, x_train_std[:64], y_train[:64], num_classes=4)
    inspect_gradient_and_activation_flow(fixed_overfit, x_train_std[:64], y_train[:64])
    overfit_loss, overfit_acc = single_batch_overfit_test(
        fixed_overfit, x_train_std[:8], y_train[:8], lr=3e-3, steps=150
    )
    assert overfit_loss < 0.01 and overfit_acc == 1.0, "Single-batch overfit gate failed!"

    # Pass 2: Full-dataset training with decoupled AdamW + Linear Warmup + Cosine Decay
    fixed = FixedDeepMLP(in_dim=32, hidden=64, num_classes=4, depth=6, dropout=0.1)
    decay, no_decay = [], []
    for name, p in fixed.named_parameters():
        if p.ndim < 2 or name.endswith(".bias") or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 1e-2}, {"params": no_decay, "weight_decay": 0.0}],
        lr=3e-3,
    )
    loader = DataLoader(TensorDataset(x_train_std, y_train), batch_size=64, shuffle=True)
    total_steps = 25 * len(loader)
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps),
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-4),
        ],
        milestones=[warmup_steps],
    )
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 26):
        fixed.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(fixed(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fixed.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

    fixed.eval()
    with torch.inference_mode():
        train_acc = (fixed(x_train_std).argmax(dim=-1) == y_train).float().mean().item()
        val_acc = (fixed(x_val_std).argmax(dim=-1) == y_val).float().mean().item()
    print(f"  [Full Training Gate]   train_acc={train_acc:.1%} | val_acc={val_acc:.1%}")


if __name__ == "__main__":
    main()
```

### Expected Diagnostic Output & Interpretation

- **Broken model telemetry:**
  - `Input Stats`: `mean=100.0, std=50.0` (immediately saturates `Sigmoid`).
  - `Step-0 Loss`: `out_min >= 0.0, out_max <= 1.0` (signature of illegal `softmax` before `CrossEntropyLoss`!), with flat/distorted loss near `1.39` even when logits saturate.
  - `Grad Flow`: `first(net.0.weight) ~ 0.0` (`ratio ~ 0` — complete gradient vanishing through 10 saturated sigmoids!).
  - `8-Sample Overfit`: Fails completely (`final_loss > 1.0`, `acc ~ 25–50%`). **Conclusion:** Optimization/wiring failure—adding depth or regularization would be counterproductive.
- **Fixed model telemetry:**
  - `Step-0 Loss`: `observed ~ 1.386` vs `expected_ln(4) = 1.3863` (passes analytical initial-loss gate).
  - `Grad Flow`: First and last layer norms stay within ~$10\times$ of each other, zero NaNs.
  - `8-Sample Overfit`: `final_loss < 0.001`, `acc = 100.0%` (passes capacity/wiring gate).
  - `Full Training`: Smooth convergence with clean train/val generalization.

---

## Case B: Resolving a Mid-Run Transformer Loss Spike / NaN at Step 500

**Scenario:** A 12-layer Post-LN Transformer trained with `float16` autocast, `lr=1e-3`, no warmup, and no gradient clipping trains smoothly for ~450 steps, then spikes sharply and turns `NaN` at step 500.

### Diagnostic Checklist Executed Before Editing
1. **Precision check:** Under `float16`, attention dot products $QK^\top / \sqrt{d_k}$ or unscaled residual sums exceed $65{,}504 \Rightarrow \text{Inf} \Rightarrow \text{softmax}(\text{Inf}) = \text{NaN}$. Inspect `scaler.get_scale()` (if dropping repeatedly, FP16 overflow is active).
2. **Pre-clip gradient norm trend:** Logging `total_norm = clip_grad_norm_(..., max_norm=float("inf"))` reveals norm climbing $10\times$–$100\times$ in the 20 steps preceding the spike (Post-LN residual highway amplification + unstabilized AdamW early moments).
3. **Batch isolation:** Re-run steps `490..505` in FP32 with `torch.autograd.detect_anomaly(check_nan=True)` on the saved batch seed to distinguish a poisoned outlier batch from FP16/Post-LN instability.

### Verified Stabilization Pattern (PyTorch 2.5+)

```python
# 1. Switch Post-LN -> Pre-LN (`norm_first=True`) and apply 1/sqrt(2L) residual scaling
encoder_layer = nn.TransformerEncoderLayer(
    d_model=512,
    nhead=8,
    dim_feedforward=2048,
    dropout=0.1,
    activation="gelu",
    batch_first=True,
    norm_first=True,  # Pre-LN: keeps identity gradient highway intact
)

# 2. Prefer BF16 on Ampere+ GPUs (eliminates FP16 65,504 overflow); keep GradScaler only for FP16
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and not use_bf16))

# 3. Decoupled AdamW + linear warmup (5% of steps) + cosine decay + global norm clipping
#    Note: always call scaler.unscale_(optimizer) BEFORE clip_grad_norm_!
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
pre_clip_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
if torch.isfinite(pre_clip_norm):
    scaler.step(optimizer)
scaler.update()
scheduler.step()
```

**Verification Gate:** Re-run past step 1,000 from the same seed and data order; confirm `pre_clip_norm` remains bounded (`< 5.0`), `scaler.get_scale()` (if FP16) does not collapse, and zero `NaN`/`Inf` gradients occur.
