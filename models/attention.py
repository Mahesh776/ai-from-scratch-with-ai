"""
Self-attention modules — single-head and multi-head — built from scratch.

Mathematical formulation
────────────────────────

Let X ∈ ℝ^{B×T×C} be a batch of sequences.

**Single-head attention:**

    Attention(Q, K, V) = softmax( (Q @ K^T) / √C  +  M ) @ V

where M is a causal (lower-triangular) mask.

**Multi-head attention** runs ``n_head`` independent attention functions
in parallel on ``C / n_head``-dimensional subspaces:

    head_i = Attention(X W_i^Q, X W_i^K, X W_i^V)
    MultiHead(X) = Concat(head_1, ..., head_h) W_O

This lets the model attend to different types of relationships at each
position simultaneously (e.g., syntactic, semantic, positional).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═════════════════════════════════════════════════════════════════════════
# Single-head  (from Phase 3, kept for reference)
# ═════════════════════════════════════════════════════════════════════════

class SingleHeadAttention(nn.Module):
    """Single-head causal self-attention.

    Parameters
    ----------
    embed_dim : int
        The embedding dimension ``C``.
    dropout : float
        Dropout probability applied to attention weights (default 0.0).
    bias : bool
        Whether to include a bias term in Q/K/V projections (default
        ``False`` following GPT-2's convention).
    """

    def __init__(
        self,
        embed_dim: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim

        self.query = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.key = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.value = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)

        self.register_buffer("causal_mask", torch.empty(0))
        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        Q = self.query(x)  # (B, T, C)
        K = self.key(x)    # (B, T, C)
        V = self.value(x)  # (B, T, C)

        att = Q @ K.transpose(-2, -1) * (C ** -0.5)  # (B, T, T)

        if T != self.causal_mask.shape[-1]:
            mask = torch.triu(
                torch.ones(T, T, dtype=torch.bool, device=x.device),
                diagonal=1,
            )
            self.causal_mask = mask
        att = att.masked_fill(self.causal_mask, float("-inf"))

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ V  # (B, T, C)
        return y

    def _init_weights(self) -> None:
        for module in (self.query, self.key, self.value):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def __repr__(self) -> str:
        return (
            f"SingleHeadAttention(embed_dim={self.embed_dim}, "
            f"dropout={self.attn_dropout.p})"
        )


# ═════════════════════════════════════════════════════════════════════════
# Multi-head  (Phase 4)
# ═════════════════════════════════════════════════════════════════════════

class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention.

    Splits the ``embed_dim``-dimensional space into ``n_head`` parallel
    heads, each attending over ``head_dim = embed_dim // n_head`` dimensions.
    The heads' outputs are concatenated and projected back to ``embed_dim``.

    Parameters
    ----------
    embed_dim : int
        Total embedding dimension (input / output size).
    n_head : int
        Number of parallel attention heads.  Must divide ``embed_dim``.
    dropout : float
        Dropout probability applied to attention weights (default 0.0).
    bias : bool
        Whether to use bias in Q/K/V projections (default ``False``).
    """

    def __init__(
        self,
        embed_dim: int,
        n_head: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        assert embed_dim % n_head == 0, (
            f"embed_dim ({embed_dim}) must be divisible by n_head ({n_head})"
        )

        self.embed_dim = embed_dim
        self.n_head = n_head
        self.head_dim = embed_dim // n_head

        # ── Projections ─────────────────────────────────────────────────
        # Single projections for Q, K, V that serve ALL heads.
        # Each is a linear layer of shape (embed_dim, embed_dim).
        # The outputs are split into n_head chunks of size head_dim
        # inside forward().
        self.query = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.key = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.value = nn.Linear(embed_dim, embed_dim, bias=bias)

        # Output projection — merges information across heads
        self.proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        # Regularisation
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

        # Lazy causal mask buffer
        self.register_buffer("causal_mask", torch.empty(0))

        self._init_weights()

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Multi-head causal self-attention forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input, shape ``(B, T, C)``.

        Returns
        -------
        torch.Tensor
            Contextualised output, shape ``(B, T, C)``.
        """
        B, T, C = x.shape

        # 1. Project to Q, K, V ───────────────────────────────────────────
        #   (B, T, C) @ (C, C) → (B, T, C)
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # 2. Reshape for multi-head ───────────────────────────────────────
        #   (B, T, C) → (B, T, n_head, head_dim) → (B, n_head, T, head_dim)
        #   Transpose puts the head dimension right after batch so that
        #   the matrix multiply Q @ K^T operates on (T, head_dim) per head.
        Q = Q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # 3. Scaled dot-product attention ─────────────────────────────────
        #   (B, n_head, T, head_dim) @ (B, n_head, head_dim, T)
        #   → (B, n_head, T, T)
        att = Q @ K.transpose(-2, -1) * (self.head_dim ** -0.5)

        # 4. Causal mask ──────────────────────────────────────────────────
        if T != self.causal_mask.shape[-1]:
            mask = torch.triu(
                torch.ones(T, T, dtype=torch.bool, device=x.device),
                diagonal=1,
            )
            self.causal_mask = mask
        att = att.masked_fill(self.causal_mask, float("-inf"))

        # 5. Softmax → weights ───────────────────────────────────────────
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # 6. Weighted sum of values ──────────────────────────────────────
        #   (B, n_head, T, T) @ (B, n_head, T, head_dim)
        #   → (B, n_head, T, head_dim)
        y = att @ V

        # 7. Merge heads ─────────────────────────────────────────────────
        #   (B, n_head, T, head_dim) → (B, T, n_head, head_dim)
        #   → (B, T, C)  [contiguous copy ensures the memory layout is
        #                  correct for the subsequent linear projection]
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # 8. Output projection ───────────────────────────────────────────
        y = self.proj(y)
        y = self.proj_dropout(y)

        return y

    # ── Weight initialisation ────────────────────────────────────────────

    def _init_weights(self) -> None:
        """GPT-2-style init: small normal for all linear weights."""
        for module in (self.query, self.key, self.value, self.proj):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ── Info ─────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"MultiHeadAttention(embed_dim={self.embed_dim}, "
            f"n_head={self.n_head}, head_dim={self.head_dim})"
        )
