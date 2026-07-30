"""
Fine-tuning utilities.

Provides functions to load a pre-trained checkpoint and continue training
on new data, with options to freeze layers, change learning rates, etc.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from configs.config import GPTConfig
from models.gpt import GPT
from training.trainer import load_checkpoint, train


def freeze_layers(model: GPT, n_freeze: int) -> None:
    """Freeze the first ``n_freeze`` transformer blocks (no gradient updates).

    Parameters
    ----------
    model : GPT
        The model to modify in-place.
    n_freeze : int
        Number of initial blocks to freeze.  ``0`` freezes nothing.
    """
    n_freeze = min(n_freeze, len(model.blocks))
    for i, block in enumerate(model.blocks):
        if i < n_freeze:
            for param in block.parameters():
                param.requires_grad = False
        else:
            for param in block.parameters():
                param.requires_grad = True

    n_frozen = sum(
        p.numel() for p in model.parameters() if not p.requires_grad
    )
    n_trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(
        f"[finetune] Frozen {n_freeze} / {len(model.blocks)} blocks.  "
        f"Frozen params: {n_frozen:,}  |  Trainable: {n_trainable:,}"
    )


def load_for_finetuning(
    checkpoint_path: Path | str,
    cfg_override: dict[str, Any] | None = None,
    n_freeze: int = 0,
    device: str = "cpu",
) -> tuple[GPT, GPTConfig]:
    """Load a pre-trained model for fine-tuning.

    Parameters
    ----------
    checkpoint_path : Path | str
        Path to a saved checkpoint (``.pt`` file).
    cfg_override : dict or None
        Override configuration fields (e.g. ``{"learning_rate": 1e-5}``).
    n_freeze : int
        Number of initial transformer blocks to freeze.
    device : str
        Device to load the model onto.

    Returns
    -------
    model : GPT
        Loaded model ready for fine-tuning.
    cfg : GPTConfig
        Config (possibly overridden).
    """
    # Load checkpoint metadata
    ckpt = torch.load(
        checkpoint_path, map_location=device, weights_only=False,
    )
    cfg: GPTConfig = ckpt["config"]

    # Apply overrides
    if cfg_override:
        for key, value in cfg_override.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
            else:
                print(f"[finetune] Warning: unknown config field {key!r}")

    # Build model
    model = GPT(
        vocab_size=cfg.vocab_size,
        block_size=cfg.block_size,
        n_embd=cfg.n_embd,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        dropout=cfg.dropout,
    )
    # Filter out causal_mask buffers — shapes depend on block_size
    state_dict = {
        k: v for k, v in ckpt["model_state_dict"].items()
        if "causal_mask" not in k
    }
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    print(f"[finetune] Loaded checkpoint from {checkpoint_path}")
    print(f"[finetune] {model}")

    # Freeze layers if requested
    if n_freeze > 0:
        freeze_layers(model, n_freeze)

    return model, cfg


def finetune(
    model: GPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    cfg: GPTConfig,
    tokenizer_state: dict[str, Any] | None = None,
    resume_path: Path | str | None = None,
) -> GPT:
    """Fine-tune a pre-trained model on new data.

    This is a thin wrapper around ``training.trainer.train()`` with logging
    customised for fine-tuning runs.
    """
    print(f"\n{'=' * 60}")
    print("  FINE-TUNING")
    print(f"{'=' * 60}\n")

    model = train(
        model, train_data, val_data, cfg,
        tokenizer_state=tokenizer_state,
        resume_path=resume_path,
    )

    print("[finetune] Fine-tuning complete.\n")
    return model
