"""
AdamW optimiser with GPT-2 style decoupled weight decay.

Separates parameters into two groups:
  1. **High-dimensional** (``ndim ≥ 2``) — weight *decay* applied.
  2. **Low-dimensional** (biases, LayerNorm scales/shifts) — no decay.

This is the standard practice introduced in "Decoupled Weight Decay
Regularization" (Loshchilov & Hutter, 2019) and used in GPT-2.
Biases and normalisation gains are typically one-dimensional and should
not be regularised with weight decay.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn


def configure_optimizers(
    model: nn.Module,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float],
    device_type: str = "cpu",
) -> torch.optim.AdamW:
    """Build an AdamW optimiser with separate parameter groups.

    Parameters
    ----------
    model : nn.Module
        The model whose parameters to optimise.
    weight_decay : float
        Weight-decay coefficient for high-dimensional parameters.
    learning_rate : float
        Peak learning rate.
    betas : tuple[float, float]
        Adam ``(β₁, β₂)`` coefficients.
    device_type : str
        Used to apply ``torch.compile`` optimiser fork if available
        (exposed for future CUDA usage).

    Returns
    -------
    torch.optim.AdamW
    """
    # Collect parameters with and without weight decay.
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Biases and all LayerNorm / one-dimensional parameters
        # should *not* receive weight decay.
        if param.ndim < 2:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optim_groups = [
        {
            "params": decay_params,
            "weight_decay": weight_decay,
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0,
        },
    ]

    # Logging — report how many parameters are in each group
    n_decay = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)
    print(
        f"[optim] {len(decay_params)} tensors with decay  ({n_decay:,} params), "
        f"{len(no_decay_params)} tensors without  ({n_no_decay:,} params)"
    )

    # Create fused AdamW on CUDA if available (faster kernel).
    use_fused = device_type == "cuda"
    optimizer = torch.optim.AdamW(
        optim_groups, lr=learning_rate, betas=betas, fused=use_fused,
    )
    return optimizer
