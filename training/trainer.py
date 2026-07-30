"""
Training loop and checkpointing for GPT models.

Provides:
  • Mixed-precision training (AMP) with GradScaler
  • Gradient clipping
  • Warmup + cosine LR scheduling
  • Per-step throughput tracking (tokens/sec)
  • Periodic evaluation and best-model checkpointing
  • Resume from checkpoint
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from configs.config import GPTConfig
from models.gpt import GPT
from training.dataset import get_batch
from training.optimizer import configure_optimizers
from training.scheduler import get_lr


# ═════════════════════════════════════════════════════════════════════════
# Loss estimation  (used during evaluation)
# ═════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    cfg: GPTConfig,
) -> dict[str, float]:
    """Average loss over ``eval_iters`` batches for train and val."""
    out: dict[str, float] = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            xb, yb = get_batch(
                split, train_data, val_data,
                cfg.batch_size, cfg.block_size, cfg.device,
            )
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = float(losses.mean().item())
    model.train()
    return out


# ═════════════════════════════════════════════════════════════════════════
# Checkpoint helpers
# ═════════════════════════════════════════════════════════════════════════


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: GPTConfig,
    step: int,
    loss: float,
    tokenizer_state: dict[str, Any] | None = None,
    filename: str | None = None,
) -> Path:
    """Save a training checkpoint to disk."""
    checkpoint_dir = Path(cfg.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = f"gpt_step_{step:06d}_loss_{loss:.4f}.pt"

    path = checkpoint_dir / filename
    checkpoint: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": cfg,
        "step": step,
        "loss": loss,
    }
    if tokenizer_state is not None:
        checkpoint["tokenizer"] = tokenizer_state

    torch.save(checkpoint, path)
    return path


def load_checkpoint(
    path: Path | str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint and restore model / optimizer state."""
    path = Path(path)
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    # Filter out causal_mask buffers — shapes depend on block_size
    state_dict = {
        k: v for k, v in checkpoint["model_state_dict"].items()
        if "causal_mask" not in k
    }
    model.load_state_dict(state_dict, strict=False)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint


# ═════════════════════════════════════════════════════════════════════════
# Main training function
# ═════════════════════════════════════════════════════════════════════════


def train(
    model: GPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    cfg: GPTConfig,
    tokenizer_state: dict[str, Any] | None = None,
    resume_path: Path | str | None = None,
) -> GPT:
    """Main training loop with all Phase 6 optimisations.

    Parameters
    ----------
    model : GPT
        The model to train.
    train_data, val_data : torch.Tensor
        Encoded token sequences.
    cfg : GPTConfig
        Training configuration.
    tokenizer_state : dict or None
        Tokenizer state dict for checkpointing.
    resume_path : Path or None
        Path to a checkpoint to resume from.

    Returns
    -------
    GPT — the trained model.
    """
    device_type = "cuda" if cfg.device.startswith("cuda") else "cpu"
    model = model.to(cfg.device)

    # ── Optimiser ─────────────────────────────────────────────────────────
    optimizer = configure_optimizers(
        model,
        weight_decay=cfg.weight_decay,
        learning_rate=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        device_type=device_type,
    )

    # ── Mixed-precision context ───────────────────────────────────────────
    #   CUDA → autocast with bfloat16 for forward pass.
    #   CPU  → no-op (nullcontext).
    if device_type == "cuda":
        autocast_context = torch.amp.autocast(
            device_type="cuda",
            dtype=torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float16,
        )
        scaler = torch.cuda.amp.GradScaler(enabled=(cfg.dtype == "float16"))
    else:
        autocast_context = nullcontext()
        scaler = None

    # ── State tracking ───────────────────────────────────────────────────
    start_step = 0
    best_val_loss = float("inf")
    tokens_per_step = cfg.batch_size * cfg.block_size

    # ── Resume from checkpoint ──────────────────────────────────────────
    if resume_path is not None:
        ckpt = load_checkpoint(resume_path, model, optimizer, cfg.device)
        start_step = ckpt.get("step", 0) + 1
        best_val_loss = ckpt.get("loss", float("inf"))
        print(f"[train] Resumed from step {start_step} "
              f"(best val loss: {best_val_loss:.4f})")

    # ── Log header ──────────────────────────────────────────────────────
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] Parameters: {n_params:,}  |  Device: {cfg.device}  |  "
          f"Tokens/step: {tokens_per_step:,}")
    print(f"[train] {'step':<7} {'lr':<10} {'train loss':<11} "
          f"{'val loss':<11} {'val ppl':<8} {'grad norm':<10} {'tok/s':<9}")
    print(f"[train] {'─' * 68}")

    # ── Training loop ───────────────────────────────────────────────────
    step = start_step
    for step in range(start_step, cfg.max_iters):
        t0 = time.time()

        # ── Learning rate schedule ─────────────────────────────────────
        lr = get_lr(
            step, cfg.max_iters, cfg.warmup_iters,
            cfg.learning_rate, cfg.min_lr,
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # ── Train step ─────────────────────────────────────────────────
        xb, yb = get_batch(
            "train", train_data, val_data,
            cfg.batch_size, cfg.block_size, cfg.device,
        )

        optimizer.zero_grad(set_to_none=True)

        with autocast_context:
            _, loss = model(xb, yb)

        if scaler is not None:
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.grad_clip,
                )
            else:
                grad_norm = 0.0
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.grad_clip > 0.0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.grad_clip,
                )
            else:
                grad_norm = 0.0
            optimizer.step()

        dt = time.time() - t0
        throughput = tokens_per_step / dt

        # ── Evaluate & log ─────────────────────────────────────────────
        if step % cfg.eval_interval == 0 or step == cfg.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, cfg)
            val_ppl = 2.0 ** losses["val"]

            print(
                f"[train] {step:<7} {lr:<10.2e} {losses['train']:<11.4f} "
                f"{losses['val']:<11.4f} {val_ppl:<8.2f} "
                f"{grad_norm:<10.4f} {throughput:<9.0f}"
            )

            # Save best model
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(
                    model, optimizer, cfg, step, losses["val"],
                    tokenizer_state, filename="gpt_best.pt",
                )

    # ── Save final model ────────────────────────────────────────────────
    save_checkpoint(
        model, optimizer, cfg, step, best_val_loss, tokenizer_state,
        filename="gpt_final.pt",
    )
    print(f"[train] Training complete.  Best val loss: {best_val_loss:.4f}")
    print(f"[train] Checkpoints saved to {cfg.checkpoint_dir}/")

    return model
