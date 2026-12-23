# Worked Examples: Vision Two-Stage Fine-Tuning & QLoRA SFT

These worked examples illustrate verified, modern PyTorch (2.5+) and Hugging Face Transformers (4.45+) / PEFT (0.13+) patterns for transfer learning and fine-tuning.

---

## Example 1: PyTorch Vision Transfer Learning (Linear Probe → Partial Unfreeze + LLRD)

**Scenario:** Classifying 3,200 industrial surface-defect images across 4 imbalanced classes on a single 8 GB GPU (or CPU fallback). Domain shift from ImageNet is moderate (textures and defects rather than natural objects), so we follow the Ponytail Adaptation Ladder:
- **Stage 1 (Baseline):** Frozen `ResNet50` backbone + linear probe with exact `ResNet50_Weights.DEFAULT.transforms()` preprocessing and class-weighted cross-entropy.
- **Stage 2 (Partial Unfreeze):** Unfreeze `layer4` and `layer3` with layer-wise learning-rate decay (LLRD), pinning `BatchNorm2d` layers in `.eval()` mode because micro-batch size is 8.

```python
from __future__ import annotations

import copy
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet50_Weights, resnet50


@dataclass(frozen=True)
class TrainConfig:
    num_classes: int = 4
    batch_size: int = 8
    stage1_epochs: int = 2
    stage2_epochs: int = 2
    head_lr_stage1: float = 1e-3
    head_lr_stage2: float = 3e-4
    llrd_decay: float = 0.3  # layer4 = 0.3x head, layer3 = 0.09x head
    weight_decay: float = 1e-2
    seed: int = 42


def pin_batchnorm_eval(model: nn.Module) -> None:
    """Prevent small-batch statistics from corrupting pretrained BatchNorm running stats."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def build_resnet50_classifier(num_classes: int) -> tuple[nn.Module, object]:
    weights = ResNet50_Weights.DEFAULT
    preprocess = weights.transforms()  # Guarantees exact ImageNet resize/crop/mean/std
    model = resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model, preprocess


def set_stage1_linear_probe(model: nn.Module) -> list[dict]:
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    return [{"params": [p for p in model.fc.parameters() if p.requires_grad]}]


def set_stage2_partial_unfreeze_llrd(
    model: nn.Module, head_lr: float, decay: float, weight_decay: float
) -> list[dict]:
    """Unfreeze layer3, layer4, and fc with geometrically decaying LRs and no decay on biases/norms."""
    for p in model.parameters():
        p.requires_grad = False

    stage_specs = [
        (model.fc, head_lr),
        (model.layer4, head_lr * decay),
        (model.layer3, head_lr * (decay ** 2)),
    ]
    param_groups: list[dict] = []
    for module, lr in stage_specs:
        decay_params, no_decay_params = [], []
        for name, p in module.named_parameters():
            p.requires_grad = True
            if p.ndim <= 1 or name.endswith(".bias"):
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        if decay_params:
            param_groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0})
    return param_groups


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.inference_mode():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            total_loss += criterion(logits, yb).item() * yb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += yb.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def run_stage(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epochs: int,
    device: torch.device,
    freeze_bn: bool,
) -> tuple[dict, float]:
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and amp_dtype == torch.float16))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs * len(train_loader), 1))

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        if freeze_bn:
            pin_batchnorm_eval(model)
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"  epoch={epoch} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    return best_state, best_val_loss


def main() -> None:
    cfg = TrainConfig()
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Replace synthetic normalized tensors with real ImageFolder/Dataset using `preprocess`.
    x_train = torch.randn(32, 3, 224, 224)
    y_train = torch.randint(0, cfg.num_classes, (32,))
    x_val = torch.randn(16, 3, 224, 224)
    y_val = torch.randint(0, cfg.num_classes, (16,))

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=cfg.batch_size, shuffle=False)

    # Inverse-frequency class weights computed strictly on training labels
    counts = torch.bincount(y_train, minlength=cfg.num_classes).float().clamp(min=1.0)
    class_weights = (counts.sum() / (cfg.num_classes * counts)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model, _preprocess = build_resnet50_classifier(cfg.num_classes)
    model.to(device)

    print("Stage 1: Frozen backbone linear probe baseline")
    opt1 = torch.optim.AdamW(
        set_stage1_linear_probe(model), lr=cfg.head_lr_stage1, weight_decay=cfg.weight_decay
    )
    best_s1_state, best_s1_loss = run_stage(
        model, train_loader, val_loader, opt1, criterion, cfg.stage1_epochs, device, freeze_bn=True
    )
    model.load_state_dict(best_s1_state)

    print("Stage 2: Partial unfreeze (layer3 + layer4 + fc) with LLRD and pinned BatchNorm")
    groups2 = set_stage2_partial_unfreeze_llrd(model, cfg.head_lr_stage2, cfg.llrd_decay, cfg.weight_decay)
    opt2 = torch.optim.AdamW(groups2)
    best_s2_state, best_s2_loss = run_stage(
        model, train_loader, val_loader, opt2, criterion, cfg.stage2_epochs, device, freeze_bn=(cfg.batch_size < 16)
    )

    # Promote Stage 2 only if it beats the Stage 1 linear-probe baseline
    final_state = best_s2_state if best_s2_loss < best_s1_loss else best_s1_state
    winner = "stage2_partial_ft" if best_s2_loss < best_s1_loss else "stage1_linear_probe"
    print(f"Selected model: {winner} (s1_val_loss={best_s1_loss:.4f}, s2_val_loss={best_s2_loss:.4f})")
    torch.save({"model_state_dict": final_state, "config": cfg.__dict__}, "best_defect_classifier.pt")


if __name__ == "__main__":
    main()
```

---

## Example 2: QLoRA SFT on a 12 GB CUDA GPU with Prompt-Token Loss Masking & Clean Merging

**Scenario:** Adapting a 7B instruct LLM to extract structured JSON incident summaries from engineering tickets (3,500 curated, PII-scrubbed, deduplicated train/val examples) on a single **12 GB NVIDIA RTX GPU** after verifying zero-shot prompting misses edge-case schema constraints.

**Key Invariants Enforced:**
1. **Hardware gate:** Checks CUDA availability (explicitly blocks non-CUDA `bitsandbytes` execution).
2. **VRAM budget (~8.5–10.5 GB peak):** 4-bit NF4 + double quantization (~4.2 GB) + gradient checkpointing + `max_len=1536` + `micro_batch=1` + `grad_accum=16` + `paged_adamw_8bit`.
3. **Exact prompt-token loss masking (`-100`)** with a unit assertion verifying only assistant tokens + `eos_token` receive gradient signal.
4. **Catastrophic forgetting check & safe BF16/FP16 merge** (reloading base weights in BF16/FP16 on CPU/GPU before `merge_and_unload()`, never merging into 4-bit weights).

```python
from __future__ import annotations

import json
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


def build_masked_sft_record(
    messages: list[dict[str, str]], tokenizer: AutoTokenizer, max_len: int = 1536
) -> dict[str, list[int]]:
    """Format with exact chat template and mask all prompt tokens with -100."""
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("SFT example must end with an assistant message.")

    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_len)
    input_ids = full["input_ids"]

    # Ensure completion wasn't silently truncated away
    if len(prompt_ids) >= len(input_ids):
        raise ValueError(f"Prompt length ({len(prompt_ids)}) >= max_len ({max_len}); drop or shorten example.")

    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]
    return {"input_ids": input_ids, "attention_mask": full["attention_mask"], "labels": labels}


def assert_prompt_masking_correct(record: dict[str, list[int]], tokenizer: AutoTokenizer) -> None:
    """QA check: confirm loss targets start strictly at assistant completion and include EOS."""
    active_ids = [tok for tok, lbl in zip(record["input_ids"], record["labels"]) if lbl != -100]
    assert len(active_ids) > 0, "No unmasked target tokens found!"
    decoded_target = tokenizer.decode(active_ids, skip_special_tokens=False)
    assert "system" not in decoded_target[:32].lower(), f"Prompt leaked into labels: {decoded_target[:60]!r}"
    if tokenizer.eos_token_id is not None:
        assert tokenizer.eos_token_id in active_ids, "Missing eos_token_id in active target labels!"


def train_qlora_adapter(
    model_id: str,
    train_examples: list[list[dict[str, str]]],
    val_examples: list[list[dict[str, str]]],
    adapter_out_dir: str,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "4-bit bitsandbytes QLoRA requires CUDA. On CPU/MPS, use a smaller model with BF16/FP32 LoRA "
            "or frozen embeddings + linear probe."
        )

    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_records = [build_masked_sft_record(msgs, tokenizer) for msgs in train_examples]
    val_records = [build_masked_sft_record(msgs, tokenizer) for msgs in val_examples]
    assert_prompt_masking_correct(train_records[0], tokenizer)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # DataCollatorForSeq2Seq pads input_ids with pad_token_id and labels with -100 automatically.
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)

    args = TrainingArguments(
        output_dir=adapter_out_dir,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,  # Effective batch size = 16
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="paged_adamw_8bit",
        bf16=use_bf16,
        fp16=not use_bf16,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        logging_steps=10,
        seed=42,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(train_records),
        eval_dataset=Dataset.from_list(val_records),
        data_collator=collator,
    )
    trainer.train()
    model.save_pretrained(adapter_out_dir)
    tokenizer.save_pretrained(adapter_out_dir)


def merge_adapter_cleanly(model_id: str, adapter_dir: str, merged_out_dir: str) -> None:
    """Reload unquantized BF16/FP16 base model on CPU/GPU before merging—never merge into 4-bit."""
    merge_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=merge_dtype, device_map="cpu"
    )
    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
    merged = peft_model.merge_and_unload()
    Path(merged_out_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(merged_out_dir)
    # Next step for local deployment: convert merged safetensors to GGUF via local-llm-inference-optimization.
```

### Post-Training Evaluation Checklist (Target + Retention)
Before deploying `merged_out_dir`, run deterministic greedy evaluation (`do_sample=False`) comparing the unmodified base model vs. merged fine-tuned model on:
1. **Target Held-Out Set (200+ tickets):** JSON parse success rate, schema conformance (Pydantic validation), field-level exact/F1 match.
2. **Catastrophic Forgetting / Retention Set (50 general prompts):** General Q&A accuracy, instruction following outside JSON format, and refusal/abstention rate on unanswerable tickets. Reject the checkpoint if general retention drops by more than 3–5% absolute or if the model forces JSON output on non-JSON general requests.
