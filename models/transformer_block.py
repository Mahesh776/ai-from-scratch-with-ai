"""
Transformer block — the fundamental building block of GPT.

Architecture
────────────

Each Transformer block follows a **pre-normalisation** (pre-norm) design:

    x₁ = x + MultiHeadAttention( LayerNorm(x) )     # attention sublayer
    x₂ = x₁ + FeedForward( LayerNorm(x₁) )          # FFN sublayer

Pre-norm (LayerNorm *before* each sublayer) is more stable during training
than post-norm (LayerNorm *after* each sublayer) and is the standard in
modern GPT implementations.

The residual connections (``x + sublayer(LN(x))``) allow gradients to flow
directly through the network, mitigating vanishing gradients in deep stacks.
"""

import torch
import torch.nn as nn

from .layernorm import LayerNorm
from .attention import MultiHeadAttention
from .feedforward import FeedForward


class TransformerBlock(nn.Module):
    """A single Transformer decoder block.

    Parameters
    ----------
    embed_dim : int
        Embedding dimension ``C`` (input / output size for every token).
    n_head : int
        Number of attention heads for the multi-head self-attention.
    dropout : float
        Dropout probability used throughout the block.
    """

    def __init__(
        self,
        embed_dim: int,
        n_head: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        # ── Attention sublayer ──────────────────────────────────────────
        self.ln1 = LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, n_head, dropout)

        # ── Feed-forward sublayer ───────────────────────────────────────
        self.ln2 = LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim, dropout=dropout)

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input through one Transformer block.

        Parameters
        ----------
        x : torch.Tensor
            Input, shape ``(B, T, C)``.

        Returns
        -------
        torch.Tensor — same shape as *x* ``(B, T, C)``.
        """
        # Pre-norm: normalise before attention, then add residual
        x = x + self.attn(self.ln1(x))

        # Pre-norm: normalise before FFN, then add residual
        x = x + self.ffn(self.ln2(x))

        return x

    # ── Info ─────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"TransformerBlock(embed_dim={self.ln1.normalized_shape}, "
            f"n_head={self.attn.n_head})"
        )
