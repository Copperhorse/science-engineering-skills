# Neural Network Diagnostic Playbook & Technical Reference

Use this reference alongside `SKILL.md` whenever diagnosing non-trivial convergence failures, computing analytical initial-loss baselines, auditing normalization/initialization math, or distinguishing optimization bugs from bias/variance issues.

---

## 1. Symptom -> Root Cause -> Probe -> Fix Matrix

| # | Observed Symptom | Probable Root Causes | Exact Diagnostic Probes | Verified Fixes |
|---|---|---|---|---|
| 1 | **Loss stuck flat at random baseline ($\approx \ln C$) from step 0** | Broken computation graph (`.detach()`, `.item()`, in-place overwrite), missing `optimizer.step()` or `zero_grad()`, wrong parameter list passed to optimizer, `softmax` applied before `CrossEntropyLoss`, LR $100\times$ too small, or shuffled/unaligned labels. | Inspect `logits.requires_grad`, check `p.grad` norm on first & last layer after 1 backward pass, compare weight tensors before/after `step()` (`(w_after - w_before).abs().max()`), and run 8-sample overfit test. | Remove `softmax`/`sigmoid` before logit losses; ensure all trainable submodules are registered (`nn.ModuleList`, not Python `list`); verify label-input alignment; run LR range test. |
| 2 | **Loss diverges / `NaN` within 1–50 steps** | LR too large, unnormalized inputs (values in $10^3$–$10^6$), bad weight init (`std=1.0`), `log(0)` or `sqrt(0)` backward (`d/dx sqrt(x)` at $x=0$ is $\infty$), or `y` containing `NaN`/out-of-range class index. | Check `torch.isfinite(x).all()`, `x.std()`, `logits.abs().max()`, `y.min()/y.max()`. Run 10 steps in FP32 with `torch.autograd.detect_anomaly(check_nan=True)`. | Standardize inputs using train-split stats; use Kaiming/Xavier init; clamp epsilons (`torch.clamp(p, min=1e-6)` or `sqrt(x + 1e-8)`); cut LR by $10\times$; enable `clip_grad_norm_`. |
| 3 | **Loss drops early, then spikes or hits `NaN` at step 200–5000 (common in Transformers)** | FP16 overflow (max finite value $65{,}504$) in attention scores or residuals, Post-LN Transformer without long warmup, growing QK dot-product logits (attention entropy collapse), unclipped gradient spikes, or corrupted mini-batch outlier. | Log `total_grad_norm` (pre-clip), `scaler.get_scale()`, max activation magnitude per block, and exact batch indices/IDs at spike step. | Switch FP16 -> BF16 (Ampere+) or keep FP16 with `GradScaler` + FP32 softmax/loss; switch Post-LN -> Pre-LN; add linear warmup (2–10% of steps); add `clip_grad_norm_(..., 1.0)`; add QK-Norm (`LayerNorm`/`RMSNorm` on Q and K); inspect outlier batch. |
| 4 | **Loss decreases extremely slowly, first layers barely move** | Vanishing gradients (deep sigmoid/tanh without Xavier/norm, deep plain MLP without residuals, dead ReLUs >30%, overly aggressive `clip_grad_value_`, or tiny LR). | Compare `grad_norm(first_layer) / grad_norm(last_layer)`; log per-layer activation std and fraction of outputs `== 0` (dead ReLU rate). | Replace sigmoid/tanh with `GELU`/`SiLU`/`LeakyReLU`; add `LayerNorm`/`BatchNorm` + residual skips with $1/\sqrt{2L}$ output projection scaling; verify Kaiming init; switch `clip_grad_value_` to `clip_grad_norm_`. |
| 5 | **Single-batch overfit (8 samples) fails to reach near-zero loss** | Fundamental wiring bug, loss-target shape broadcast bug (e.g., `[B, 1]` vs `[B]` in MSE/BCE), dropout/augmentation left active, huge weight decay, or severe capacity bottleneck. | Disable dropout, weight decay, and augmentation; assert exact tensor shapes (`assert pred.shape == target.shape`); print predictions vs targets after 100 steps. | Fix shape mismatch (`squeeze(-1)` explicitly), remove double activation before loss, fix label mapping, and confirm near-zero loss before touching full dataset. |
| 6 | **Train loss drops to near 0, validation loss rises steadily** | True overfitting (high variance), memorization of small dataset, label noise, or duplicate/leaked near-copies distorting split dynamics. | Check train-vs-val gap across epochs; inspect worst validation errors; verify split integrity (`model-validation-and-data-leakage-audit`). | Add decoupled `AdamW` weight decay (`1e-2` to `1e-1` on 2D+ weights), data augmentation, dropout (`0.1–0.3`), label smoothing (`0.05–0.1`), early stopping, or reduce capacity. |
| 7 | **Validation loss is *lower* than training loss** | Dropout/strong augmentation active during training only, training loss averaged across entire epoch (early high-loss steps) while validation runs at end of epoch, or validation split is easier / leaked. | Evaluate a fixed clean training slice under `model.eval()` with no augmentation at the same checkpoint step as validation. | Compare apples-to-apples (`eval()` clean train vs `eval()` val). If val is still suspiciously better, audit data splits for leakage or distribution mismatch. |
| 8 | **Strong training accuracy, collapsed validation/test accuracy** | Forgotten `model.eval()`, BatchNorm running mean/var drift (tiny batch size `B<=8`, high BN `momentum`, or train/val domain shift), or train/eval preprocessing mismatch. | Run the validation batch in `model.train()` vs `model.eval()` (without updating weights) and compare logits/accuracy; inspect `bn.running_mean` & `bn.running_var`. | Call `model.eval()` + `torch.inference_mode()`; for small batches replace `BatchNorm` with `GroupNorm`/`LayerNorm`; unify preprocessing pipeline; lower BN momentum (`0.05`) or recompute BN stats on train set. |
| 9 | **Loss oscillates wildly around a plateau** | LR above stability boundary (especially AdamW without decay/warmup), noisy tiny batch size with BatchNorm, or high gradient variance from unscaled targets/outliers. | Plot step-level (not epoch-level) loss and pre-clip grad norm; test $3\times$ lower LR and/or $2\times$ larger effective batch size via gradient accumulation. | Add cosine decay after warmup; increase effective batch size; standardize regression targets (or use Huber/SmoothL1 loss for heavy-tailed outliers). |
| 10 | **Overall loss drops, but minority-class recall stays near 0** | Severe class imbalance where predicting majority prior minimizes unweighted CE; focal loss $\gamma$ too high with poor bias init causing near-zero gradients. | Log per-class confusion matrix, precision/recall, and mean predicted probability per class. | Initialize final classifier bias to log-prior $b_k = \ln(p_k)$; apply mild class weights or balanced sampling; tune thresholds on validation set (`model-evaluation-and-threshold-optimization`). |

---

## 2. Analytical Initial-Loss Sanity Formulas

Before running step 1, verify that **step-0 loss** (with fresh weights and zero bias or log-prior bias) matches theory. A mismatch >20–30% almost always indicates a bug in loss wiring, target scaling, or initialization scale.

| Task & Loss Function | Analytical Step-0 Expectation (Zero-Centered Small Logits) | Common Bug Revealed by Mismatch |
|---|---|---|
| **Balanced $C$-class Cross-Entropy** (`nn.CrossEntropyLoss`) | $L_0 \approx \ln(C)$ (e.g., $C=2 \Rightarrow 0.693$, $C=10 \Rightarrow 2.303$, $C=1000 \Rightarrow 6.908$) | $L_0 \gg \ln(C)$ -> logits have huge initial std (bad init / unnormalized inputs). $L_0 \approx 1.5$ for $C=10$ -> `softmax` applied before `CrossEntropyLoss`! |
| **Imbalanced $C$-class CE with prior bias init** ($b_k = \ln p_k$) | $L_0 \approx H(p) = -\sum_{k=1}^{C} p_k \ln(p_k)$ | Loss much higher than entropy -> sign/base error (`log10` vs `ln`) or wrong class index mapping. |
| **Binary Classification** (`BCEWithLogitsLoss`, balanced) | $L_0 \approx \ln(2) \approx 0.6931$ | Applying `torch.sigmoid` before `BCEWithLogitsLoss` shifts $L_0$ and flattens gradients; `[B, 1]` vs `[B]` shape mismatch broadcasts to `[B, B]`. |
| **Imbalanced Binary CE with prior bias** ($b = \ln\frac{p}{1-p}$) | $L_0 \approx -p\ln(p) - (1-p)\ln(1-p)$ | Without prior bias when $p=0.01$, step-0 loss is $0.693$ instead of $0.056$, creating massive early gradient shock. |
| **Regression MSE** (`nn.MSELoss`) | Predicting $\hat{y} \approx \bar{y} \Rightarrow L_0 \approx \text{Var}(y)$ (or $1.0$ if $y$ is z-scored); predicting $\hat{y} \approx 0 \Rightarrow L_0 \approx \mathbb{E}[y^2]$ | $L_0 \approx 10^8$ -> unscaled targets causing exploding gradients; standardize $y$ on train split only. |
| **Regression L1 / MAE** (`nn.L1Loss`) | Predicting median $\Rightarrow L_0 \approx \text{MAD}_{\text{raw}} = \mathbb{E}[|y - \text{median}(y)|]$ | Extreme mismatch reveals target units or corrupted outliers. |
| **Causal / Autoregressive LM CE** (vocab $V$) | $L_0 \approx \ln(V)$ (e.g., $V=50{,}257 \Rightarrow 10.825$) | Padding tokens (`ignore_index=-100`) accidentally included in loss drops or distorts $L_0$; off-by-one shift leak makes $L_0$ drop abnormally fast to near 0! |
| **Focal Loss** ($-\alpha (1 - p_t)^\gamma \ln p_t$) | For balanced binary with $p_t=0.5$: $L_0 \approx \alpha (0.5)^\gamma \ln(2)$ | Without log-prior bias init $b = -\ln((1-\pi)/\pi)$ on dense detection/rare events, focal loss can produce tiny unstable gradients early. |

### Logits vs. Probabilities & Numerical Stability
- Always compute losses in **logit space** (`CrossEntropyLoss`, `BCEWithLogitsLoss`, `KLDivLoss(log_target=True)`), which internally use the **log-sum-exp trick**:
  $$\ln \sum_j e^{z_j} = m + \ln \sum_j e^{z_j - m}, \quad m = \max_j z_j$$
- Never write `-torch.log(torch.softmax(logits, dim=-1))` manually: when `logits` reach $\pm 88$ in FP32 (or $\pm 11$ in FP16), `exp()` overflows/underflows to `Inf`/`0`, yielding `log(0) = -Inf` and `NaN` gradients.
- **Label smoothing** (`CrossEntropyLoss(label_smoothing=0.1)`) prevents overconfident logit growth and improves calibration, but raises the minimum achievable loss above $0$ (minimum = $H(q) > 0$). Disable label smoothing during the single-batch overfit check!

---

## 3. Weight Initialization & Residual Scaling Math

Poor initialization breaks signal propagation at step 0 before the optimizer ever takes a step. Maintain $\text{Var}(a^{(l)}) \approx \text{Var}(a^{(l-1)})$ forward and $\text{Var}(\frac{\partial L}{\partial z^{(l)}}) \approx \text{Var}(\frac{\partial L}{\partial z^{(l+1)}})$ backward:

| Activation / Layer | Recommended Init | Variance Formula | PyTorch Call |
|---|---|---|---|
| **ReLU / LeakyReLU($\alpha$)** | Kaiming / He | $\text{Var}(W) = \frac{2}{(1 + \alpha^2)\,n_{\text{in}}}$ | `nn.init.kaiming_normal_(w, a=alpha, mode="fan_in", nonlinearity="leaky_relu")` |
| **GELU / SiLU (Swish)** | Kaiming (`a=0` or small negative slope) or `std = sqrt(2/n_in)` | $\text{Var}(W) \approx \frac{2}{n_{\text{in}}}$ | `nn.init.kaiming_normal_(w, nonlinearity="relu")` (or Transformer standard `N(0, 0.02)` with residual scaling) |
| **Tanh / Sigmoid / Linear** | Xavier / Glorot | $\text{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$ | `nn.init.xavier_uniform_(w, gain=nn.init.calculate_gain("tanh"))` |
| **Deep Residual / Transformer Output Projections** ($L$ blocks, 2 sublayers/block) | Residual variance scaling | $\sigma_{\text{proj}} = \frac{\sigma_{\text{base}}}{\sqrt{2L}}$ | `nn.init.normal_(proj.weight, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))` |
| **Embedding Tables** | Small zero-mean normal | $\sigma \approx 0.02$ (or $1/\sqrt{d}$ if not scaled by $\sqrt{d}$) | `nn.init.normal_(emb.weight, mean=0.0, std=0.02)` |
| **Normalization Layers** | Identity | $\gamma = 1, \beta = 0$ | `nn.init.ones_(norm.weight); nn.init.zeros_(norm.bias)` |
| **Output Classification Head** | Small weights + optional log-prior bias | $b_k = \ln(p_k)$ for severe imbalance | `nn.init.normal_(head.weight, std=0.01)` |

**Why Residual Scaling Matters:** In a Pre-LN residual network $x_{l+1} = x_l + f_l(\text{Norm}(x_l))$ with $2L$ residual additions (attention + FFN per block), unscaled residual variance grows linearly as $1 + 2L\sigma^2$. Scaling each block's output projection (`o_proj`, `down_proj`) by $1/\sqrt{2L}$ keeps the residual stream variance bounded at $O(1)$ regardless of depth $L$.

---

## 4. Normalization Architecture Guide

### Normalization Layer Comparison
| Layer | Normalizes Over | Batch-Size Dependent? | Train vs. Eval Behavior | Best Use Cases & Caveats |
|---|---|---|---|---|
| **BatchNorm** (`BatchNorm1d/2d`) | $(N, H, W)$ per channel $C$ | **Yes** (breaks when $N < 8$–$16$) | Uses batch stats in `train()`, EMA running stats in `eval()`. | Strong for medium/large-batch CNNs. Fails on tiny batches, variable sequence lengths, or strong train/test shift. Use `SyncBatchNorm` only when per-GPU batch is tiny across multi-GPU DDP. |
| **GroupNorm** (`GroupNorm`) | $(C/G, H, W)$ per sample | **No** | Identical in `train()` and `eval()`. | Drop-in BatchNorm replacement for small-batch vision (object detection, segmentation, diffusion). Typical $G = 32$ (ensure $C \bmod G = 0$). |
| **LayerNorm** (`LayerNorm`) | Feature dim $D$ per token/sample | **No** | Identical in `train()` and `eval()`. | Standard for Transformers, NLP, tabular MLPs, and RNNs. Computes both mean subtraction and variance division. |
| **RMSNorm** (`nn.RMSNorm`, PyTorch 2.4+) | Feature dim $D$ via RMS only (no mean centering) | **No** | Identical in `train()` and `eval()`. | ~10–30% faster than LayerNorm with equivalent LLM/Transformer stability; zero-centering is omitted because re-scaling provides the dominant stabilization effect. |

### Pre-LN vs. Post-LN Transformer Stability
- **Post-LN:** $x_{l+1} = \text{LN}(x_l + \text{Sublayer}(x_l))$
  - **Failure mode:** Gradients pass through the normalization Jacobian on the residual highway; expected gradient norm near the output is $O(1)$ while early layers suffer distorted/exploding gradients at initialization. Requires long, carefully tuned warmup and easily spikes or diverges in deep networks ($L \ge 12$).
- **Pre-LN:** $x_{l+1} = x_l + \text{Sublayer}(\text{LN}(x_l))$ (plus one final `LN`/`RMSNorm` before the output head)
  - **Advantage:** Preserves a clean identity shortcut $\frac{\partial x_L}{\partial x_0} = I + \dots$ across all layers, bounding gradient norms smoothly from step 0 and tolerating much larger LRs and shorter warmups.
  - **Caveat:** Deep Pre-LN blocks can still experience attention logit growth over thousands of steps—add **QK-Norm** (applying `LayerNorm`/`RMSNorm` to $Q$ and $K$ before dot-product attention) if attention entropy collapses or late-stage loss spikes appear.

---

## 5. Activations, LR Schedules, Clipping & Precision

### Activation Function Trade-Offs
- **ReLU:** Fast and simple, but zero gradient for $x < 0$ causes **dying ReLUs** under high LR or negative bias shift. Audit dead fraction (`(act == 0).float().mean()`): >20–30% sustained dead units indicates dying neurons.
- **LeakyReLU / PReLU:** Non-zero negative slope (e.g., `0.01`–`0.1`) prevents permanent neuron death in GANs and deep plain MLPs.
- **GELU / SiLU (Swish):** Smooth non-monotonic gates with non-zero negative gradient near 0; default for Transformers and modern ConvNets.
- **SwiGLU:** $\text{SiLU}(xW_1) \odot (xW_3)$ followed by $W_2$; strong quality/compute Pareto frontier in Transformer FFNs (scale inner dimension by $\frac{2}{3}$ of standard $4d$ to match parameter count).

### Learning-Rate Schedules & Batch-Size Scaling
1. **LR Range Test (Leslie Smith):** Starting from a very small LR (e.g., `1e-7`), exponentially multiply LR every step up to `1.0` over 100–300 steps on a fresh copy of model/optimizer; plot smoothed loss vs. $\log_{10}(\text{LR})$. Choose peak LR roughly $3\times$–$10\times$ below the divergence minimum (steepest downward slope).
2. **Linear Warmup:** Ramp LR linearly from $\approx 0$ (or `1e-6`) to $\text{LR}_{\max}$ over the first 1–10% of total steps (typically 500–2000 steps for Transformers). Critical for `AdamW` because second-moment estimates $v_t$ have high variance in early steps.
3. **Decay Schedule:**
   - **Cosine Decay** (`CosineAnnealingLR` to $0.01\times$–$0.1\times \text{LR}_{\max}$): Strong default when total training steps are known.
   - **Warmup-Stable-Decay (WSD):** Constant plateau followed by short decay cooldown—ideal when total token/step horizon is open-ended.
   - **`ReduceLROnPlateau`:** Useful for noisy/small datasets without fixed epoch budgets; always monitor validation metric with explicit `patience` and `min_lr`.
4. **Batch-Size LR Scaling (changing batch size by factor $k$):**
   - **SGD + Momentum:** Linear scaling $\text{LR}' \approx k \cdot \text{LR}$ (up to critical batch size), paired with warmup.
   - **Adam / AdamW:** Square-root scaling $\text{LR}' \approx \sqrt{k} \cdot \text{LR}$ (conservative) up to empirical saturation; tune $\beta_2$ carefully (`0.95` often stabilizes large-batch Transformers better than `0.999`).

### Gradient Clipping: Norm vs. Value
- **`clip_grad_norm_(params, max_norm)` (Preferred):** Rescales the *entire* gradient vector $g \leftarrow g \cdot \min\left(1, \frac{\tau}{\|g\|_2}\right)$. Preserves optimization direction while bounding step magnitude. Log the **pre-clip** norm returned by `clip_grad_norm_`: if clipping fires on >50% of steps, your LR, loss scaling, or architecture is miscalibrated—clipping is a seatbelt, not a steering wheel.
- **`clip_grad_value_(params, clip_value)`:** Clamps each scalar element independently to $[-\tau, \tau]$, altering gradient direction. Reserve for rare element-wise outlier spikes.

### FP16 vs. BF16 vs. FP32 Numerical Dynamics
| Precision | Exponent Bits | Mantissa Bits | Max Finite Value | Key Stability Behavior |
|---|---|---|---|---|
| **FP32** | 8 | 23 | $\approx 3.4 \times 10^{38}$ | Gold-standard debugging baseline; run FP32 first to isolate precision bugs from algorithmic bugs. |
| **BF16** | 8 | 7 | $\approx 3.4 \times 10^{38}$ | Same dynamic range as FP32—almost never overflows; **no `GradScaler` needed**. Default for Ampere+ GPUs (A100, H100, RTX 30/40/50 series). Keep master weights & optimizer states in FP32. |
| **FP16** | 5 | 10 | $65{,}504$ | Narrow dynamic range causes frequent gradient underflow ($< 6\times 10^{-5}$) and activation/attention overflow ($> 65{,}504$). **Requires** `torch.amp.GradScaler`; watch for `scaler.get_scale()` collapsing toward `1.0`. |

---

## 6. Separating Underfitting, Overfitting, and Optimization Failure

Never add regularization or extra layers without first classifying the regime:

| Regime | Single-Batch Overfit (8 samples) | Full Train Loss | Val vs. Train Gap | Correct Action | Wrong Action (Trap!) |
|---|---|---|---|---|---|
| **Optimization / Wiring Bug** | **FAILS** (stuck or explodes) | High / `NaN` / flat | Irrelevant | Fix loss wiring, labels, init, norm, LR, or precision first. | Adding layers, dropout, weight decay, or more data. |
| **Underfitting (High Bias)** | **PASSES** (near 0) | High (plateaus well above Bayes/baseline error) | Small (`Val ≈ Train`) | Increase model capacity, train longer, reduce excessive regularization/dropout/WD, improve features/architecture. | Increasing dropout, weight decay, or early stopping. |
| **Overfitting (High Variance)** | **PASSES** (near 0) | Very low | Large & growing (`Val >> Train`) | Verify `model.eval()` & split hygiene; add data/augmentation, `AdamW` decoupled weight decay, dropout, label smoothing, early stopping. | Blindly making the network deeper/wider or raising LR. |
| **Train/Eval Mismatch** | **PASSES** | Low | Sudden collapse at `eval()` | Audit `model.eval()`, BatchNorm running stats (switch to GroupNorm/LayerNorm), and preprocessing parity. | Retraining for more epochs or adding regularization. |
