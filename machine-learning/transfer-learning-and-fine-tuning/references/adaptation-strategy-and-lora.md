# Adaptation Strategy, LoRA/QLoRA Math, LLRD & Normalization Reference

This reference provides quantitative decision rules, memory calculations, layer-wise learning-rate decay (LLRD) formulas, normalization freezing mechanics, and catastrophic forgetting checklists supporting `transfer-learning-and-fine-tuning`.

---

## 1. Comprehensive Adaptation Decision Matrix

Choose the lowest-complexity rung that meets task quality under your data, freshness, and hardware constraints:

| Dimension | Prompting / Few-Shot / RAG (LLM) | Frozen Features + Linear Probe | Partial Fine-Tuning (Top $N$ Blocks + LLRD) | LoRA (BF16/FP16 Base) | QLoRA (4-bit NF4 Base) | Full Fine-Tuning |
|---|---|---|---|---|---|---|
| **Primary Use Case** | Dynamic facts, policies, FAQs, rapid prototyping | Tiny labeled sets, strong pretrained features, fast sanity baseline | Vision/encoder classification or regression with moderate shift | Task/style/format SFT, multi-tenant adapters, moderate VRAM | Single-GPU (8–24 GB CUDA) LLM SFT | Major domain/modality shift with large clean corpora |
| **Typical Labeled Data** | 0–50 examples (+ document corpus for RAG) | 50–1,000 samples | 1,000–50,000 samples | 500–100,000 examples | 500–50,000 examples | 20,000+ high-quality examples |
| **Trainable Weights** | 0% | 0.01%–1% (head only) | 5%–40% (top blocks + head) | 0.2%–3% (low-rank matrices) | 0.2%–3% (BF16/FP16 adapters) | 100% |
| **Factual Freshness** | Instant (update index/prompt) | Retrain linear head (seconds) | Retrain top blocks | Retrain/swap adapter | Retrain/swap adapter | Expensive retrain |
| **Forgetting Risk** | None | None (backbone frozen) | Low–Moderate (controlled via LLRD) | Low–Moderate | Low–Moderate | High without replay mix |
| **Typical Learning Rate** | N/A | `1e-3` – `1e-2` (head) | Head `5e-4`–`1e-3`; backbone `1e-5`–`1e-4` | `1e-4` – `3e-4` | `1e-4` – `2e-4` | `5e-6` – `5e-5` |
| **Hardware Requirement** | Inference-only (API or local) | CPU viable (especially cached features) | Single small GPU or CPU (small CNN/BERT) | 16–80 GB GPU (model-dependent) | 8–24 GB **CUDA** GPU (`bitsandbytes`) | Multi-GPU / high-VRAM node for 7B+ |

### When Prompting / RAG Beats Fine-Tuning for LLMs
Fine-tuning updates parametric weights slowly and imperfectly; it excels at **behavior** (output schema, tone, concise clinical notes, domain-specific reasoning chains, tool-use discipline, domain vocabulary). It is a poor mechanism for **volatile facts** (pricing tables, weekly FAQ updates, inventory, employee directories) because:
1. Updating facts requires re-curating data, re-training, re-evaluating, and re-deploying weights.
2. Small fact sets (e.g., 50–500 documents) either fail to generalize across paraphrased queries or cause severe overfitting/hallucination.
3. Parametric recall provides no verifiable source citations or per-user access control (ACLs).

Use RAG first for knowledge injection; combine RAG + LoRA SFT only when the model retrieves the right passages yet fails to synthesize, cite, or format them reliably.

---

## 2. LoRA & QLoRA Mechanics and Memory Math

### 2.1 Low-Rank Update Formulation
For a frozen pretrained linear projection $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, LoRA parameterizes the weight update as a low-rank product:

$$h = W_0 x + \frac{\alpha}{r} B A x$$

where $A \in \mathbb{R}^{r \times d_{\text{in}}}$ is initialized with random Gaussian/Kaiming weights and $B \in \mathbb{R}^{d_{\text{out}} \times r}$ is initialized to **zeros** so that $\Delta W = B A = 0$ at step 0 (preserving the exact pretrained function at initialization).

- **Rank $r$:** Capacity of the update subspace.
  - `r = 8`: Lightweight formatting, tone, or small datasets (< 2k samples).
  - `r = 16` or `32`: Default starting point for general SFT and instruction/domain adaptation.
  - `r = 64`: Complex reasoning or substantial domain shift (watch overfitting on small datasets).
- **Scaling $\alpha$:** Effective step multiplier is $\alpha / r$. Standard practice sets $\alpha = 2r$ (e.g., `r=16, lora_alpha=32`) or $\alpha = r$ (scaling factor 1.0). Changing $r$ while holding $\alpha/r$ constant keeps update magnitude roughly stable across rank ablations.
- **Target Modules:** Dettmers et al. (QLoRA, 2023) demonstrated that adapting **all linear transformer layers**—attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) **and** MLP projections (`gate_proj`, `up_proj`, `down_proj` for SwiGLU architectures like Llama/Qwen/Mistral; `fc1`/`fc2` or `c_fc`/`c_proj` for older blocks)—consistently matches full fine-tuning much more closely than adapting `q_proj`/`v_proj` alone, even at a smaller rank.
- **Trainable Parameter Count:** For one adapted layer of shape $(d_{\text{out}}, d_{\text{in}})$, LoRA adds $r(d_{\text{in}} + d_{\text{out}})$ parameters. Across $L$ transformer layers with hidden size $d$ and MLP intermediate size $d_{\text{ff}}$:
  $$P_{\text{LoRA}} \approx L \cdot r \cdot \Big[ (d + d) + 2(d + d_{kv}) + (d + d) + 3(d + d_{\text{ff}}) \Big]$$
  For a 7B–8B GQA model ($L=32$, $d=4096$, $d_{kv}=1024$, $d_{\text{ff}}=14336$) at $r=16$: $P_{\text{LoRA}} \approx 42\text{M}$ trainable parameters (~0.5% of 8B).

### 2.2 Training Memory Budget Comparison (Rule-of-Thumb Estimates)

Let $N$ be total base parameters (in billions) and $P_{\text{LoRA}}$ be trainable adapter parameters (typically $0.005N$ to $0.02N$).

1. **Full Fine-Tuning (Mixed-Precision BF16/FP16 with FP32 Master Weights + AdamW):**
   - Model weights (BF16): $2N$ GB
   - Gradients (BF16 or FP32): $2N$–$4N$ GB
   - AdamW states (FP32 master weights + $m$ + $v$): $12N$ GB
   - **Static Weight + Optimizer Floor:** $\approx 16N\text{ to }18N$ GB **before activations and KV/buffer overhead**.
     - 7B full FT: **~112–126 GB** static floor (plus activations → multi-GPU required).
     - 70B full FT: **~1,120–1,260 GB** static floor (16× 80 GB GPUs minimum with ZeRO-3/FSDP).

2. **BF16 LoRA (Frozen BF16 Base + AdamW on Adapters Only):**
   - Frozen base weights (BF16): $2N$ GB
   - Adapter weights + grads + FP32 AdamW states: $\approx 16 P_{\text{LoRA}}$ GB (e.g., ~0.7 GB for 42M params)
   - Activations (with gradient checkpointing, seq_len=2048, micro_batch=1–2): ~2–5 GB
   - **7B–8B BF16 LoRA Total:** **~18–22 GB VRAM** (fits comfortably on a 24 GB GPU).

3. **4-bit QLoRA (NF4 + Double Quantization + Gradient Checkpointing + `paged_adamw_8bit`):**
   - Frozen base weights (4-bit NF4 + double quant overhead): $\approx 0.55N$ GB (e.g., ~4.2 GB for 7B–8B, ~7.8 GB for 14B)
   - Adapter weights + grads + 8-bit paged optimizer states: $\approx 0.3\text{–}0.8$ GB
   - Activations (gradient checkpointing enabled, seq_len=2048, micro_batch=1) + CUDA allocator fragmentation: ~2.5–4.5 GB
   - **7B–8B QLoRA Total:** **~7.5–10.5 GB VRAM** (fits on a 12 GB GPU at `seq_len <= 2048`, micro-batch 1–2!).
   - **14B QLoRA Total:** **~12–16 GB VRAM** (fits on a 16–24 GB GPU).
   - **70B QLoRA Total:** **~44–52 GB VRAM** (fits on a single 80 GB GPU or dual 48 GB GPUs).

*Hardware Caveat:* Standard `bitsandbytes` 4-bit NF4 requires an NVIDIA CUDA GPU (compute capability $\ge 7.0$ for optimal Tensor Core support; BF16 requires Ampere/SM80+). On CPU or Apple Silicon MPS, do not use CUDA `bitsandbytes`; instead use frozen feature extraction + linear probe, BF16/FP32 LoRA on a smaller backbone (0.5B–3B), or platform-native tools where appropriate.

### 2.3 Safe Adapter Merging Rule
Never call `merge_and_unload()` directly on a 4-bit quantized QLoRA model—dequantizing 4-bit weights, adding FP16/BF16 $\frac{\alpha}{r}BA$, and re-quantizing introduces compound rounding error. Instead:
1. Reload the **original unquantized** base model in `torch.bfloat16` or `torch.float16` (using CPU RAM if VRAM is tight: `device_map="cpu"`).
2. Attach the saved LoRA adapter via `PeftModel.from_pretrained(base_model, adapter_dir)`.
3. Call `merged = peft_model.merge_and_unload()`.
4. Save with `merged.save_pretrained(out_dir, safe_serialization=True)` and verify logit parity against the unmerged PEFT model on a test batch.

---

## 3. Layer-Wise Learning-Rate Decay (LLRD) & Hyperparameter Rules

### 3.1 Why Fine-Tuning LRs Are Much Lower
Pretrained weights already lie in a sharp, informative basin of the loss landscape. Using from-scratch LRs (`1e-3` to `1e-2` on backbone weights) causes large initial gradient steps—especially from a randomly initialized classification head—that destroy low-level features before the head aligns.

**Two-Stage Warm-Start Protocol (Vision & Encoder Backbones):**
1. **Stage 1 (Linear Probe / Head Warmup):** Freeze backbone (`requires_grad=False`), train only the new head with `lr=1e-3` to `5e-3` for 3–10 epochs until validation loss plateaus.
2. **Stage 2 (Partial or Full Unfreeze with LLRD):** Unfreeze top $N$ blocks (or full backbone), reduce head LR (`2e-4` to `5e-4`), and assign geometrically decaying LRs to deeper layers:

$$\eta_\ell = \eta_{\text{top}} \cdot \gamma^{(L - \ell)}, \quad \gamma \in [0.65, 0.90]$$

where $\ell = L$ is the topmost transformer/residual block closest to the head and $\ell = 0$ is the embedding/stem layer. Typical values:
- ViT / DeBERTa / RoBERTa: $\eta_{\text{top}} = 2\times 10^{-5}$ to $5\times 10^{-5}$, $\gamma = 0.80\text{–}0.90$, warmup 5–10% of total steps, cosine decay to $0.05\eta$, AdamW weight decay `0.01` (excluded on bias and LayerNorm/BatchNorm parameters).
- ResNet / ConvNeXt: $\eta_{\text{head}} = 10^{-3}$, Stage 4 $\eta = 10^{-4}$, Stage 3 $\eta = 3\times 10^{-5}$, stem/Stage 1–2 frozen unless dataset $> 20\text{k}$ with strong domain shift.

---

## 4. Normalization Layers During Fine-Tuning

| Normalization Type | Behavior in `.train()` Mode | Fine-Tuning Rule |
|---|---|---|
| **`BatchNorm1d/2d`** (ResNet, EfficientNet, MobileNet) | Computes batch mean/variance across the mini-batch and updates `running_mean`/`running_var` via EMA (`momentum=0.1`) | **Critical trap:** When per-GPU batch size is small ($< 16$), batch statistics are noisy and corrupt pretrained `running_mean`/`running_var`, causing validation collapse. Pin `bn.eval()` after `model.train()` on frozen/low-batch backbones (keeping affine `weight`/`bias` trainable only if unfreezing that block with sufficient batch size). |
| **`LayerNorm` / `RMSNorm`** (Transformers, ViT, ConvNeXt, Llama, Qwen) | Normalizes per-sample across channels/hidden dimension; no cross-batch running statistics | Safe at micro-batch size 1! No eval-pinning needed; exclude norm weights from weight decay. |
| **`GroupNorm`** | Normalizes per-sample across channel groups | Safe at small batch sizes; preferred when replacing BatchNorm in small-batch detection/segmentation fine-tuning. |

---

## 5. SFT Dataset Hygiene, Chat Templates & Catastrophic Forgetting

### 5.1 Prompt-Token Loss Masking Checklist
- **Consistent Serialization:** Always render conversations with `tokenizer.apply_chat_template(...)` using the exact same system prompt, role names, and generation prompt flags in training and inference.
- **Mask Prompt Tokens (`-100`):** PyTorch `CrossEntropyLoss(ignore_index=-100)` skips masked positions. Mask all system, user, and assistant-header prefix tokens so gradient updates reflect only desired assistant outputs (and the terminating `eos_token`).
- **Multi-Turn Conversations:** Mask every user turn and assistant prefix turn; compute loss strictly on each assistant response span (or the final assistant turn if single-response SFT).
- **Avoid Silent Truncation:** Measure token length percentiles (`p50`, `p95`, `p99`, `max`) before training. If truncation slices off assistant responses or `eos_token`, the model learns to generate endless unclosed responses. Filter or chunk oversized records rather than blindly truncating completions.

### 5.2 Catastrophic Forgetting Evaluation Protocol
Always evaluate **both** dimensions on a fixed seed/temperature (`temperature=0.0` or greedy decoding for deterministic comparison):
1. **Target-Domain Held-Out Set:** Primary task metrics (exact match, F1, JSON schema validity, Macro-F1, AUROC, task rubric score) compared against the Rung 0/1 baseline.
2. **General-Capability / Retention Suite (20–100 items):**
   - General instruction following & formatting outside the fine-tuning template.
   - Basic reasoning / world-knowledge sanity checks.
   - Refusal / safety / "I don't know" behavior on unanswerable or out-of-scope queries (SFT frequently makes models overconfident on unanswerable prompts!).
3. **Mitigation Levers if Forgetting > 3–5%:** Reduce epochs (often 1–2 epochs suffice), lower LR by $2\times$, reduce LoRA rank (`r=8`), add 5–15% general instruction replay data, or step back to RAG + prompting.
