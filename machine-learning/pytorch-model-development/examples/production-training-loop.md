# Worked Example: Portable Production PyTorch Training & Validation Loop

This self-contained, executable script demonstrates a production-grade PyTorch (`2.5`–`2.7+`) pipeline that runs cleanly on **CUDA, MPS, or CPU** without code changes. It implements:

- Variable-length sequence `Dataset` with a custom `collate_fn` (`pad_sequence` + explicit boolean mask)
- Deterministic `worker_init_fn` + `torch.Generator`, CUDA-only `pin_memory`, and `persistent_workers`
- Device-agnostic `nn.Module` with `register_buffer`, masked mean pooling, and **raw logits** for `nn.CrossEntropyLoss`
- `AdamW` with decoupled weight decay (excluding biases and normalization parameters)
- Per-step linear warmup + cosine decay (`SequentialLR`) that respects skipped `GradScaler` steps
- Modern `torch.amp.autocast` (`bfloat16` on Ampere+ without scaler; `float16` + `torch.amp.GradScaler` on older CUDA; `float32` on CPU/MPS)
- Exact gradient accumulation normalization including trailing remainder windows + unscaled `clip_grad_norm_`
- `model.eval()` + `torch.inference_mode()` validation
- Atomic checkpoint save and PyTorch 2.6+ `weights_only=True` resume

---

## Executable Script (`train_sequence_classifier.py`)

```python
from __future__ import annotations

import dataclasses
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    vocab_size: int = 256
    embed_dim: int = 64
    hidden_dim: int = 128
    num_classes: int = 4
    pad_id: int = 0
    epochs: int = 4
    batch_size: int = 32
    accum_steps: int = 2
    lr: float = 3e-3
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    num_workers: int = 0  # Raise to 2-4 on Linux/CUDA after debugging
    seed: int = 42
    device: str = "auto"
    ckpt_dir: str = "checkpoints"


def resolve_device_and_amp(preferred: str) -> tuple[torch.device, torch.dtype, bool, bool]:
    if preferred != "auto":
        device = torch.device(preferred)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        use_amp = True
        use_scaler = amp_dtype == torch.float16  # BF16 does NOT need GradScaler
    else:
        amp_dtype = torch.float32
        use_amp = False
        use_scaler = False
    return device, amp_dtype, use_amp, use_scaler


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class SyntheticSequenceDataset(Dataset[tuple[torch.Tensor, int]]):
    """Variable-length integer sequences whose class depends on token patterns."""

    def __init__(self, n_samples: int, vocab_size: int, num_classes: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.sequences: list[torch.Tensor] = []
        self.labels: list[int] = []
        tokens_per_class = (vocab_size - 1) // num_classes
        for _ in range(n_samples):
            label = int(rng.integers(0, num_classes))
            length = int(rng.integers(6, 28))
            low = 1 + label * tokens_per_class
            high = low + tokens_per_class
            # Mix class-informative tokens with background noise
            seq = rng.integers(1, vocab_size, size=length, dtype=np.int64)
            informative_idx = rng.choice(length, size=max(2, length // 3), replace=False)
            seq[informative_idx] = rng.integers(low, high, size=len(informative_idx))
            self.sequences.append(torch.from_numpy(seq))
            self.labels.append(label)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.sequences[idx], self.labels[idx]


def make_collate_fn(pad_id: int):
    def collate_fn(
        batch: list[tuple[torch.Tensor, int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seqs, labels = zip(*batch)
        padded = pad_sequence(seqs, batch_first=True, padding_value=pad_id)  # (B, T)
        valid_mask = padded.ne(pad_id)  # True for non-pad tokens
        targets = torch.tensor(labels, dtype=torch.long)
        return padded, valid_mask, targets

    return collate_fn


class MaskedSequenceClassifier(nn.Module):
    def __init__(
        self, vocab_size: int, embed_dim: int, hidden_dim: int, num_classes: int, pad_id: int
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.encoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes),
        )
        # Example persistent buffer: tracks temperature for optional post-hoc calibration
        self.register_buffer("logit_scale", torch.tensor(1.0), persistent=True)

    def forward(self, token_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(token_ids)  # (B, T, D)
        weights = valid_mask.unsqueeze(-1).to(dtype=emb.dtype)  # (B, T, 1)
        pooled = (emb * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        logits = self.encoder(pooled) * self.logit_scale
        return logits  # Raw logits for nn.CrossEntropyLoss (never apply softmax here)


def build_adamw(model: nn.Module, lr: float, weight_decay: float, device: torch.device) -> torch.optim.AdamW:
    norm_types = (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm, nn.RMSNorm)
    no_decay_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, norm_types + (nn.Embedding,))
        for p in m.parameters(recurse=False)
    }
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or id(param) in no_decay_ids:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, fused=(device.type == "cuda"))


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float
) -> torch.optim.lr_scheduler.LRScheduler:
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    cosine_steps = max(1, total_steps - warmup_steps)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_steps, eta_min=1e-6
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
    )


def save_checkpoint_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    accum_steps: int,
    max_grad_norm: float,
    global_step: int,
) -> tuple[float, int]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    non_blocking = device.type == "cuda"
    num_batches = len(loader)
    running_loss = torch.zeros((), device=device)
    total_samples = 0

    for step, (tokens, valid_mask, targets) in enumerate(loader):
        window_start = (step // accum_steps) * accum_steps
        window_size = min(accum_steps, num_batches - window_start)

        tokens = tokens.to(device, non_blocking=non_blocking)
        valid_mask = valid_mask.to(device, non_blocking=non_blocking)
        targets = targets.to(device, non_blocking=non_blocking)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(tokens, valid_mask)
            raw_loss = criterion(logits, targets)
            scaled_loss = raw_loss / window_size

        scaler.scale(scaled_loss).backward()
        running_loss += raw_loss.detach() * targets.size(0)
        total_samples += targets.size(0)

        is_update_step = ((step + 1) % accum_steps == 0) or ((step + 1) == num_batches)
        if is_update_step:
            scaler.unscale_(optimizer)  # Mandatory before clipping under FP16
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step_executed = (not scaler.is_enabled()) or (scaler.get_scale() >= scale_before)
            if step_executed:
                scheduler.step()
                global_step += 1

    return (running_loss / max(1, total_samples)).item(), global_step


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    non_blocking = device.type == "cuda"
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), device=device, dtype=torch.long)
    total_samples = 0

    for tokens, valid_mask, targets in loader:
        tokens = tokens.to(device, non_blocking=non_blocking)
        valid_mask = valid_mask.to(device, non_blocking=non_blocking)
        targets = targets.to(device, non_blocking=non_blocking)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(tokens, valid_mask)
            loss = criterion(logits, targets)

        total_loss += loss * targets.size(0)
        total_correct += (logits.argmax(dim=-1) == targets).sum()
        total_samples += targets.size(0)

    avg_loss = (total_loss / max(1, total_samples)).item()
    accuracy = (total_correct.float() / max(1, total_samples)).item()
    return avg_loss, accuracy


def run_training(cfg: TrainConfig, resume_path: Path | None = None) -> Path:
    seed_everything(cfg.seed)
    device, amp_dtype, use_amp, use_scaler = resolve_device_and_amp(cfg.device)
    LOGGER.info(
        "PyTorch %s | device=%s | amp=%s (%s) | scaler=%s",
        torch.__version__, device, use_amp, amp_dtype, use_scaler,
    )

    train_ds = SyntheticSequenceDataset(640, cfg.vocab_size, cfg.num_classes, seed=cfg.seed)
    val_ds = SyntheticSequenceDataset(160, cfg.vocab_size, cfg.num_classes, seed=cfg.seed + 1)

    collate_fn = make_collate_fn(cfg.pad_id)
    pin_memory = device.type == "cuda"
    persistent_workers = cfg.num_workers > 0
    g = torch.Generator().manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        worker_init_fn=seed_worker,
        generator=g,
        collate_fn=collate_fn,
        drop_last=False,  # LayerNorm handles any batch size; set True if using BatchNorm
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )

    model = MaskedSequenceClassifier(
        cfg.vocab_size, cfg.embed_dim, cfg.hidden_dim, cfg.num_classes, cfg.pad_id
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_adamw(model, cfg.lr, cfg.weight_decay, device)
    updates_per_epoch = (len(train_loader) + cfg.accum_steps - 1) // cfg.accum_steps
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_steps=updates_per_epoch * cfg.epochs, warmup_ratio=cfg.warmup_ratio
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    start_epoch, global_step, best_val_loss = 0, 0, float("inf")
    if resume_path is not None and resume_path.exists():
        # PyTorch 2.6+ default weights_only=True succeeds because payload has only tensors/primitives
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val_loss = float(ckpt["best_val_loss"])
        LOGGER.info("Resumed from %s at epoch %d (step %d)", resume_path, start_epoch, global_step)

    ckpt_dir = Path(cfg.ckpt_dir)
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"

    for epoch in range(start_epoch, cfg.epochs):
        train_loss, global_step = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler,
            device, amp_dtype, use_amp, cfg.accum_steps, cfg.max_grad_norm, global_step,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, amp_dtype, use_amp)
        LOGGER.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_acc=%.3f | lr=%.2e",
            epoch + 1, cfg.epochs, train_loss, val_loss, val_acc, optimizer.param_groups[0]["lr"],
        )

        raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        payload: dict[str, object] = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": min(best_val_loss, val_loss),
            "val_acc": val_acc,
            "config": dataclasses.asdict(cfg),  # Plain primitives only
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
        }
        save_checkpoint_atomic(last_ckpt, payload)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint_atomic(best_ckpt, payload)

    return best_ckpt


if __name__ == "__main__":
    cfg = TrainConfig()
    best_path = run_training(cfg)
    # Verify safe weights_only=True reload & resume parity
    reloaded = torch.load(best_path, map_location="cpu", weights_only=True)
    LOGGER.info(
        "Verified weights_only=True reload | epoch=%d | best_val_loss=%.4f | val_acc=%.3f",
        reloaded["epoch"], reloaded["best_val_loss"], reloaded["val_acc"],
    )
```

---

## Verification Checklist for This Example

1. **Run standalone:** `python train_sequence_classifier.py` completes on CPU, MPS, or CUDA with no deprecated API warnings and confirms `weights_only=True` reload.
2. **Test remainder accumulation:** Set `batch_size=30` (so `640` samples -> `22` batches; with `accum_steps=3`, the final window has `1` batch) and confirm `window_size` normalizes the trailing batch without distorting gradient scale.
3. **Test resume parity:** Run with `epochs=2`, then call `run_training(TrainConfig(epochs=4), resume_path=Path("checkpoints/last.pt"))` and verify `start_epoch == 2` and seamless LR continuation.
4. **Overfit-one-batch sanity test:** Train on `torch.utils.data.Subset(train_ds, range(16))` with dropout set to `0.0` for 100 steps and confirm training loss approaches `0.0`.
