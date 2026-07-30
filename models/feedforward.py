"""
Feed-forward network (position-wise MLP) used inside each Transformer block.

Mathematical formulation
────────────────────────

Each token's representation is passed independently through the same
two-layer MLP with a GELU non-linearity:

    FFN(x) = W₂ · GELU(W₁ · x + b₁) + b₂

where:
    W₁ ∈ ℝ^{4C × C},  b₁ ∈ ℝ^{4C}   (expansion layer)
    W₂ ∈ ℝ^{C × 4C},  b₂ ∈ ℝ^{C}   (projection layer)

The inner hidden dimension is 4× the embedding dimension (GPT-2 convention).
This expansion-contraction bottleneck lets the model transform each token's
representation in a high-dimensional space before projecting back.

Why GELU instead of ReLU?
    GELU (Gaussian Error Linear Unit) is a smooth approximation of ReLU:
        GELU(x) ≈ x · Φ(x)
    where Φ is the standard normal CDF.  It introduces a small non-zero
    gradient for negative inputs, which can help training stability.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    """Position-wise feed-forward network (MLP).

    Parameters
    ----------
    embed_dim : int
        The embedding dimension ``C``.
    expansion_factor : int
        Multiplier for the hidden layer size (default ``4``, as in GPT-2).
    dropout : float
        Dropout probability after the output projection (default 0.0).
    """

    def __init__(
        self,
        embed_dim: int,
        expansion_factor: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = expansion_factor * embed_dim

        # Expansion: C → 4C
        self.fc_in = nn.Linear(embed_dim, hidden_dim, bias=True)
        # Contraction: 4C → C
        self.fc_out = nn.Linear(hidden_dim, embed_dim, bias=True)

        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the FFN independently to each position.

        Parameters
        ----------
        x : torch.Tensor
            Input, shape ``(B, T, C)``.

        Returns
        -------
        torch.Tensor — same shape as *x* ``(B, T, C)``.
        """
        x = self.fc_in(x)       # (B, T, C) → (B, T, 4C)
        x = F.gelu(x)           # non-linearity
        x = self.fc_out(x)      # (B, T, 4C) → (B, T, C)
        x = self.dropout(x)
        return x

    def _init_weights(self) -> None:
        for module in (self.fc_in, self.fc_out):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def __repr__(self) -> str:
        return (
            f"FeedForward(embed_dim={self.fc_in.in_features}, "
            f"hidden={self.fc_in.out_features})"
        )
