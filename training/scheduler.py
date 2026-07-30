"""
Learning-rate scheduler with linear warmup + cosine decay.

Standard practice for transformer training (see "Attention Is All You
Need" and GPT-2 / nanoGPT):

    1. **Warmup** (first ``warmup_iters`` steps):
           lr = max_lr * (step / warmup_iters)

    2. **Cosine decay** (remaining steps):
           lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(π * progress))

where *progress* = (step - warmup_iters) / (max_iters - warmup_iters).

The cosine schedule smoothly decreases the learning rate, allowing the
optimiser to settle into a good minimum without the sharp drops of
step-based decay.
"""

import math


def get_lr(
    step: int,
    max_iters: int,
    warmup_iters: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Compute the learning rate for *step* using warmup + cosine decay.

    Parameters
    ----------
    step : int
        Current training step (0-indexed).
    max_iters : int
        Total number of training steps.
    warmup_iters : int
        Number of warmup steps (linear ramp from 0 → max_lr).
    max_lr : float
        Peak learning rate (reached at step == warmup_iters).
    min_lr : float
        Minimum learning rate (floor of cosine decay).

    Returns
    -------
    float — the learning rate for this step.
    """
    # 1) Linear warmup
    if step < warmup_iters:
        return max_lr * (step + 1) / warmup_iters

    # 2) Cosine decay — only if we have remaining steps
    if step >= max_iters:
        return min_lr

    # Progress beyond warmup, normalised to [0, 1]
    progress = (step - warmup_iters) / (max_iters - warmup_iters)
    # Cosine: 1 → -1 over progress ∈ [0, 1]
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine
