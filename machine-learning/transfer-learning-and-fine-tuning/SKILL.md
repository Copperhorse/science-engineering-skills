---
name: transfer-learning-and-fine-tuning
description: Adapts pretrained vision, text, multimodal, and LLM backbones using a minimalist, resource-aware progression from zero-shot prompting/RAG and frozen linear probes to partial fine-tuning with layer-wise learning rates (LLRD), LoRA, QLoRA, and full fine-tuning. Covers backbone selection, dataset hygiene, chat-template and prompt-token loss masking, BatchNorm freezing, parameter/VRAM budgeting, catastrophic forgetting checks, and safe adapter merging. Activate when fine-tuning pretrained weights, designing PEFT/SFT pipelines, or deciding between RAG, linear probing, LoRA, and full fine-tuning; hand off post-training GGUF serving to local-llm-inference-optimization and general PyTorch boilerplate to pytorch-model-development.
license: Apache-2.0
metadata:
  version: "1.0.0"
  category: machine-learning
---

# Transfer Learning and Fine-Tuning

## Purpose & Scope

Adapt pretrained models to target tasks with the smallest weight-update footprint that meets quality, latency, and hardware constraints. Always establish a zero-shot, retrieval, or frozen-backbone baseline before modifying pretrained weights, and verify both target-domain gains and retention of general capabilities.

**Scope Boundaries & Handoffs:**
- **Upstream:** Use `ml-problem-framing-and-baselines` to validate problem framing and simple non-DL baselines; `data-quality-and-validation` and `model-validation-and-data-leakage-audit` to lock clean, deduplicated, leak-free splits; `hardware-aware-ml-training-and-inference` for deep VRAM/throughput profiling across heterogeneous hardware.
- **When NOT to Fine-Tune:** If the goal is injecting volatile or frequently updated factual knowledge into an LLM (FAQs, catalogs, policies), hand off to `rag-and-retrieval-engineering` and `llm-application-and-agent-engineering` first—SFT teaches format, style, and domain reasoning, not reliable factual memory.
- **Downstream / Adjacent:** Hand off base PyTorch `Dataset`/`DataLoader`/loop scaffolding to `pytorch-model-development`; gradient/loss divergence diagnostics to `neural-network-training-and-debugging`; run lineage and checkpoint tracking to `experiment-tracking-and-reproducibility`; task metric calibration to `model-evaluation-and-threshold-optimization` or `llm-evaluation-and-benchmarking`; post-training GGUF quantization and `llama.cpp` serving to `local-llm-inference-optimization`; final methodological audits to `scientific-methodology-reviewer`.

---

## When to Activate

- Adapting a pretrained vision (`torchvision`, `timm`), encoder (`DeBERTa`, `RoBERTa`, `ModernBERT`), or causal LLM (`Llama`, `Qwen`, `Mistral`, `Gemma`) backbone to a downstream task.
- Deciding between zero-shot prompting/RAG, frozen feature extraction + linear probe, partial unfreezing, LoRA/QLoRA, or full fine-tuning.
- Preparing supervised fine-tuning (SFT) datasets with exact chat-template formatting and prompt-token loss masking.
- Configuring fine-tuning hyperparameters: low learning rates, warmup/cosine decay, layer-wise learning-rate decay (LLRD), and BatchNorm eval freezing.
- Configuring PEFT adapters (`LoraConfig`, `BitsAndBytesConfig`), merging LoRA weights cleanly, or diagnosing catastrophic forgetting.

---

## Prerequisites & Initial Inspection

Before selecting a backbone or launching training, inspect the hardware, installed libraries, dataset size, and licensing constraints:

1. **Hardware & Accelerator Check:** Measure GPU count, VRAM per GPU, BF16/FP16 support, system RAM, and disk space (needed for base weights + checkpoints + merged exports). Verify whether CUDA is available—`bitsandbytes` 4-bit QLoRA requires CUDA on Linux/Windows (CPU and Apple Silicon MPS do not support standard CUDA `bitsandbytes` NF4 kernels; use full-precision/BF16 LoRA, MPS-native MLX, or smaller backbones instead).
2. **Data & Domain Audit:** Record labeled sample count per class/task, label noise, near-duplicates across splits, sequence length distribution (95th/99th percentile tokens), or image resolution distribution.
3. **Backbone & License Audit:** Verify model license (Apache-2.0, MIT, Llama Community License, non-commercial restrictions), pretraining domain alignment, context window or native image resolution, and deployment target size.
4. **Runtime Version Inspection:** Verify installed versions before writing version-sensitive calls:

```python
import torch, transformers, peft
print(f"torch={torch.__version__}, cuda={torch.cuda.is_available()}, "
      f"bf16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}")
print(f"transformers={transformers.__version__}, peft={peft.__version__}")
```

*(Baseline assumptions: PyTorch 2.5+, Transformers 4.45+, PEFT 0.13+. Verify `bitsandbytes` and `torchvision`/`timm` versions when used.)*

---

## Decision-Making Framework

Follow the **Ponytail Adaptation Ladder**—move down a rung only when measured validation performance on the current rung is demonstrably insufficient. Open [references/adaptation-strategy-and-lora.md](references/adaptation-strategy-and-lora.md) for full VRAM formulas, rank/alpha math, LLRD schedules, and BatchNorm freezing rules.

| Rung / Strategy | Best Fit Conditions | Unsuitable When | Compute / VRAM Profile | Key Trade-Off |
|---|---|---|---|---|
| **0. Prompting / Few-Shot / RAG (LLMs)** | Dynamic facts, policies, FAQs, < 200 examples, rapid iteration | Strict low-latency/small-model style or specialized domain reasoning failing after prompt+RAG tuning | Inference only; zero training cost | Highest factual freshness; longer prompt latency/cost |
| **1. Frozen Backbone + Linear Probe** | Tiny datasets (< 500–1,000 samples), sanity baseline, CPU-only training, strong pretraining match | Large domain shift (e.g., ImageNet → medical X-ray) where frozen features separate poorly | Minimal; features can be cached to disk once | Zero forgetting of backbone; ceiling bounded by frozen features |
| **2. Partial Fine-Tuning (Top $N$ Blocks + LLRD)** | Vision/encoder backbones with 1k–50k samples and moderate domain shift | Very large LLMs where optimizer states still exceed VRAM | Moderate; only unfrozen blocks hold gradients/optimizer states | Preserves low-level features while adapting high-level semantics |
| **3. LoRA (BF16/FP16 Base)** | 1B–32B LLMs/ViTs, multi-tenant adapter serving, tight VRAM, moderate-to-large SFT data | Extreme pretraining mismatch (e.g., new language/modality) requiring full weight reorganization | Base weights (2 bytes/param) + tiny adapter states (~0.5–3% params) | Modular MB-scale adapters; near-full-FT quality on style/task SFT |
| **4. QLoRA (4-bit NF4 Base + BF16 Adapters)** | Single consumer GPU (8–24 GB VRAM) adapting 7B–14B+ LLMs on CUDA | Non-CUDA hardware (CPU/MPS), high-throughput training where dequantization overhead hurts | ~0.55 bytes/param base + activations + tiny LoRA states | Enables 7B–14B SFT on 12–16 GB VRAM; ~25–40% slower step time |
| **5. Full Fine-Tuning** | Large domain shift, substantial clean dataset (tens of thousands+ examples), ample multi-GPU VRAM | Small datasets (severe overfitting/forgetting) or single-GPU 7B+ LLM budgets | ~16–18 bytes/param in mixed-precision AdamW + activations | Maximum representational plasticity; highest forgetting & compute risk |

**Backbone Selection Criteria:**
1. **Domain Pretraining Match:** Prefer domain-aligned checkpoints (e.g., biomedical encoders, code LLMs, self-supervised ViTs like DINOv2 for fine-grained vision) over generic larger models.
2. **Deployment Envelope First:** Choose parameter count, architecture, and native input size (image resolution or context length) that satisfy serving RAM/VRAM and latency budgets before training.
3. **License & Provenance:** Reject checkpoints with incompatible commercial/redistribution terms or unverified safetensors provenance.

---

## Step-by-Step Workflow

1. **Lock Splits & Prevent Leakage:** Partition data by entity, group, or time first; deduplicate exact and near-duplicate texts/images across train/val/test so pretrained models cannot memorize leaked items.
2. **Run Rung 0 / Rung 1 Baseline:**
   - **LLMs:** Evaluate zero-shot / few-shot prompting (and RAG if knowledge-intensive) on the validation set.
   - **Vision / Encoders:** Freeze the backbone, match its exact pretraining preprocessing (`weights.transforms()` or matching `AutoTokenizer`), and train a regularized linear head (or logistic regression on cached embeddings).
3. **Prepare Adaptation Dataset & Format Hygiene:**
   - Check class balance; apply class-weighted loss, focal loss, or controlled resampling rather than duplicating test items.
   - **For LLM SFT:** Apply the model's exact `tokenizer.apply_chat_template(...)` consistently across train, validation, and inference. Mask prompt/system/user tokens with `label = -100` so cross-entropy loss trains **only on assistant completions**.
4. **Configure Minimal Adaptation Stage:**
   - **Vision / Encoder Partial FT:** Unfreeze the top $N$ blocks after linear-probe convergence; assign lower LR to backbone than head (e.g., head `1e-3`, top blocks `1e-4` decaying by LLRD factor `0.65–0.90`). Keep `BatchNorm` layers in `.eval()` mode when per-GPU batch size is small ($< 16$).
   - **LLM LoRA / QLoRA:** Target all linear attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), start with `r=16`, `lora_alpha=32` ($\alpha / r = 2$), `lora_dropout=0.05`, `lr=1e-4` to `2e-4`, linear warmup (3–10% of steps), and cosine decay.
5. **Train with Conservative Hyperparameters & Early Stopping:**
   - Full fine-tuning LR is typically $10\times$–$50\times$ smaller than from-scratch training (`1e-5` to `5e-5` for transformers/ViTs); LoRA uses `1e-4` to `3e-4`.
   - Monitor train vs. val loss every fraction of an epoch; fine-tuning often converges in 1–5 epochs—more epochs commonly induce memorization and forgetting.
6. **Evaluate Target Gain & Catastrophic Forgetting:** Compare adapted model against the Rung 0/1 baseline on (a) held-out target metrics and (b) a small general-capability / prior-task retention suite.
7. **Export & Hand Off:** Keep adapters separate for multi-tenant serving, or merge into a BF16/FP16 base model via `merge_and_unload()` (never merge directly into 4-bit weights) and save as `safetensors`. For local GGUF quantization and serving, hand off to `local-llm-inference-optimization`.

---

## Technical Implementation

Open [examples/vision-and-lora-finetuning.md](examples/vision-and-lora-finetuning.md) for complete, executable end-to-end scripts covering (1) PyTorch vision linear-probe → partial unfreeze with LLRD and BatchNorm eval freezing, and (2) QLoRA SFT with exact chat-template prompt masking and clean FP16/BF16 adapter merging.

### 1. Vision Partial Unfreezing: BatchNorm Pinning & Discriminative LRs

```python
import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

def freeze_batchnorm_stats(module: nn.Module) -> None:
    """Keep BatchNorm running mean/var fixed during small-batch fine-tuning."""
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()

weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights)
model.fc = nn.Linear(model.fc.in_features, 5)  # 5 target classes

# Stage 2: keep stem/early stages frozen; unfreeze layer4 + head with discriminative LRs
for p in model.parameters():
    p.requires_grad = False
for p in list(model.layer4.parameters()) + list(model.fc.parameters()):
    p.requires_grad = True

optimizer = torch.optim.AdamW(
    [
        {"params": model.layer4.parameters(), "lr": 1e-4, "weight_decay": 1e-2},
        {"params": model.fc.parameters(), "lr": 1e-3, "weight_decay": 1e-2},
    ]
)
# Inside each epoch after model.train(), re-call freeze_batchnorm_stats(model) if batch_size < 16.
```

### 2. PEFT LoRA / QLoRA Configuration & Prompt-Token Loss Masking

```python
import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

assert torch.cuda.is_available(), "4-bit bitsandbytes QLoRA requires CUDA; use BF16 LoRA or smaller model on CPU/MPS."
compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=compute_dtype,
)
model_id = "Qwen/Qwen2.5-7B-Instruct"  # Verify license and local access first
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb_config, device_map="auto", torch_dtype=compute_dtype
)
model.config.use_cache = False  # Required when gradient checkpointing is enabled
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

lora_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

def tokenize_sft_example(messages: list[dict[str, str]], max_len: int = 2048) -> dict[str, list[int]]:
    """Mask prompt tokens with -100 so loss applies only to assistant completion tokens."""
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_len)
    n_prompt = min(len(prompt_ids), len(full["input_ids"]))
    labels = [-100] * n_prompt + full["input_ids"][n_prompt:]
    return {"input_ids": full["input_ids"], "attention_mask": full["attention_mask"], "labels": labels}
```

---

## Validation & Quality Assurance

Run these mandatory checks before promoting any fine-tuned checkpoint or adapter:

1. **Baseline Dominance Test:** Confirm the adapted model beats the Rung 0 (prompt/RAG) or Rung 1 (frozen linear probe) baseline on identical validation/test splits with uncertainty intervals (bootstrap/paired test).
2. **Prompt Masking & Template Unit Test:** Decode tokens where `labels != -100` on 3–5 sample records and assert **zero** system/user prompt tokens leak into active loss targets, and that `eos_token` is present at completion end.
3. **Catastrophic Forgetting / Retention Check:** Evaluate the fine-tuned model alongside the unmodified base model on a compact retention suite (20–100 general instruction, safety/refusal, or prior-domain examples). Flag any > 3–5% absolute regression or format collapse.
4. **Adapter Merge Parity Check:** After loading the BF16/FP16 base model + adapter and calling `merge_and_unload()`, verify max logit difference vs. unmerged PEFT forward pass is near floating-point tolerance (`< 1e-2` in BF16/FP16) on a fixed test batch.

---

## Failure Modes & Troubleshooting

| Symptom | Root Cause | Concrete Fix |
|---|---|---|
| Validation loss rises after epoch 1 while train loss collapses | LR too high, dataset too small/duplicated, or too many epochs | Drop LR $3\times$–$5\times$, deduplicate dataset, step down to linear probe or lower LoRA rank (`r=8`), stop at epoch 1–2 |
| SFT LLM echoes prompts, rambles endlessly, or ignores stop tokens | Prompt tokens not masked (`-100`), missing `eos_token`, or chat-template mismatch between train and inference | Enforce `apply_chat_template` identically in train/eval; verify `labels != -100` ends with `eos_token_id` |
| Vision partial FT degrades vs. frozen linear probe on batch size 4–8 | `BatchNorm2d` running mean/variance corrupted by tiny-batch statistics | Call `freeze_batchnorm_stats(model)` after every `model.train()`, or switch to `GroupNorm`/ViT (`LayerNorm`) |
| Fine-tuned LLM loses general instruction following / refuses poorly | Catastrophic forgetting from full FT or narrow single-format SFT | Switch to LoRA, lower LR/epochs, mix 5–15% general instruction replay data, verify retention suite |
| `bitsandbytes` import/CUDA error on Mac/CPU | QLoRA 4-bit NF4 requires CUDA GPU | Fall back to BF16/FP32 LoRA on smaller backbone, frozen embeddings + linear probe, or hardware-native path |
| Merged QLoRA model degrades sharply vs. adapter during eval | Merged LoRA directly into 4-bit quantized weights | Reload base model in BF16/FP16, attach adapter with `PeftModel.from_pretrained`, then `merge_and_unload()` |

---

## Performance & Resource Optimization

- **Cache Frozen Embeddings First:** For Rung 1 linear probes on vision/text encoders, extract backbone features once under `torch.inference_mode()` and save to disk—training linear heads then takes seconds on CPU.
- **VRAM Reduction Stack for LLM SFT:** Combine (1) 4-bit NF4 + double quantization (`BitsAndBytesConfig`), (2) gradient checkpointing (`model.config.use_cache = False`), (3) `paged_adamw_8bit` optimizer (pages optimizer spikes to CPU RAM), (4) BF16 compute dtype (no `GradScaler` needed on Ampere+ GPUs), and (5) small micro-batch + gradient accumulation. See [references/adaptation-strategy-and-lora.md](references/adaptation-strategy-and-lora.md) for exact GB calculations.
- **Serve Unmerged vs. Merged Adapters:** Keep adapters unmerged when serving multiple task-specific LoRAs over one shared base model; merge into BF16/FP16 (`merge_and_unload()`) when deploying a single task model for minimum inference overhead or GGUF conversion.

---

## Security, Privacy & Responsible Engineering

- **Safe Weight Loading:** Prefer `safetensors` (`safe_serialization=True`) and PyTorch `torch.load(..., weights_only=True)`. Keep `trust_remote_code=False` unless the exact commit hash (`revision=...`) and custom modeling code have been audited.
- **PII & Secret Memorization:** Fine-tuned LLMs can regurgitate verbatim training strings. Scrub PII, credentials, customer secrets, and proprietary keys from SFT corpora *before* tokenization; never train on raw production logs unredacted.
- **Data Poisoning & Backdoors:** Treat external SFT/fine-tuning datasets as untrusted inputs; audit label distributions, anomalous trigger strings, and outlier lengths before training.
- **Inherited Bias & License Compliance:** Pretrained backbones carry demographic and domain biases—evaluate subgroup metrics before deployment (hand off deep subgroup audits to `model-error-analysis-and-interpretability`) and honor upstream model licenses and attribution notices.

---

## Output Expectations

Every transfer-learning or fine-tuning deliverable should report:
1. **Selected Rung & Justification:** Why prompting/RAG, linear probe, partial FT, LoRA/QLoRA, or full FT was chosen over simpler/heavier alternatives, given dataset size and hardware budget.
2. **Backbone & Data Provenance:** Exact checkpoint ID/revision, license, preprocessing/chat template, split counts, deduplication summary, and prompt-mask verification result.
3. **Hyperparameters & Resource Usage:** Trainable vs. total parameters, LR schedule/LLRD, precision, effective batch size, peak VRAM/RAM, and wall-clock runtime.
4. **Comparative Evaluation:** Target-domain metrics vs. Rung 0/1 baseline (with uncertainty intervals) **plus** catastrophic-forgetting / retention check results and explicit limitations.

---

## References

- **Local Deep-Dive Reference:** Open [references/adaptation-strategy-and-lora.md](references/adaptation-strategy-and-lora.md) when sizing VRAM/parameter budgets, picking LoRA rank/alpha/target modules, computing LLRD layer groups, or checking BatchNorm/LayerNorm rules.
- **Local Worked Examples:** Open [examples/vision-and-lora-finetuning.md](examples/vision-and-lora-finetuning.md) when implementing PyTorch two-stage vision fine-tuning or Hugging Face PEFT QLoRA SFT with prompt-token loss masking and safe merging.
- **Official Documentation & Papers:**
  - PyTorch Transfer Learning & AMP: https://pytorch.org/docs/stable/
  - Hugging Face Transformers: https://huggingface.co/docs/transformers/
  - Hugging Face PEFT (LoRA / QLoRA): https://huggingface.co/docs/peft/
  - Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*: https://arxiv.org/abs/2106.09685
  - Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs*: https://arxiv.org/abs/2305.14314
