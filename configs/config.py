"""
Central configuration system.

All hyperparameters live in one place so the codebase stays
DRY and experiments are reproducible.  Add new fields here
whenever a component needs a tunable parameter.
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class GPTConfig:
    # ── Data ──────────────────────────────────────────────────────────────
    batch_size: int = 64
    """Number of sequences processed in parallel per step."""

    block_size: int = 256
    """Maximum context length (number of tokens the model can attend to)."""

    # ── Model architecture ────────────────────────────────────────────────
    vocab_size: int = -1
    """Size of the token vocabulary.  Set at runtime from the tokenizer."""

    n_embd: int = 384
    """Embedding dimension — size of the vector representation for each token."""

    n_head: int = 6
    """Number of parallel attention heads (must divide ``n_embd`` evenly)."""

    n_layer: int = 6
    """Number of stacked Transformer blocks."""

    dropout: float = 0.2
    """Dropout probability used throughout the model."""

    # ── Optimiser ─────────────────────────────────────────────────────────
    max_iters: int = 5000
    """Total training steps."""

    eval_interval: int = 500
    """Steps between evaluation runs."""

    eval_iters: int = 200
    """Number of batches used for each evaluation (avg over them)."""

    learning_rate: float = 3e-4
    """Peak learning rate."""

    min_lr: float = 1e-5
    """Minimum (floor) learning rate after cosine decay."""

    warmup_iters: int = 200
    """Number of linear-warmup steps."""

    weight_decay: float = 0.1
    """AdamW weight decay (applied to all 2D+ params)."""

    beta1: float = 0.9
    """Adam β₁ (exponential decay for first moment)."""

    beta2: float = 0.95
    """Adam β₂ (exponential decay for second moment)."""

    grad_clip: float = 1.0
    """Maximum global gradient norm (``0`` = no clipping)."""

    train_split: float = 0.9
    """Fraction of data used for training (remainder → validation)."""

    seed: int = 42
    """Random seed for reproducibility."""

    # ── Paths ─────────────────────────────────────────────────────────────
    data_dir: str = "datasets"
    """Where raw dataset files are stored."""

    checkpoint_dir: str = "checkpoints"
    """Where model checkpoints are saved."""

    log_dir: str = "logs"
    """Where training logs (TensorBoard etc.) are written."""

    # ── Hardware ──────────────────────────────────────────────────────────
    device: str = field(default_factory=lambda: _auto_device())
    """Computed automatically: 'cuda' if GPU available, else 'cpu'."""

    dtype: Literal["float32", "bfloat16", "float16"] = "float32"
    """Precision for training.  bfloat16/float16 enable mixed-precision."""

    compile: bool = False
    """Whether to use torch.compile for additional speed (PyTorch 2.x)."""


def _auto_device() -> str:
    """Return the best available device string."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
