"""
Full GPT (decoder-only transformer) language model.

Architecture
────────────

    idx (B, T)          token indices
      │
      ├── TokenEmbedding(vocab_size → n_embd)
      ├── PositionEmbedding(block_size → n_embd)
      └── + ──→ x (B, T, n_embd)
                   │
                   ├── TransformerBlock × n_layer
                   │     ├── LayerNorm → MultiHeadAttention → +
                   │     └── LayerNorm → FeedForward → +
                   │
                   ├── LayerNorm (final)
                   ├── LinearHead (n_embd → vocab_size)
                   └── logits (B, T, vocab_size)

Weight tying
────────────
The token embedding and the output projection (lm_head) share the same
weight matrix.  This is a regularisation technique from GPT-2 / Press &
Wolf (2017) that reduces parameters and empirically improves performance.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layernorm import LayerNorm
from .transformer_block import TransformerBlock


class GPT(nn.Module):
    """GPT decoder-only language model.

    Parameters
    ----------
    vocab_size : int
        Number of unique tokens in the vocabulary.
    block_size : int
        Maximum sequence length the model can attend to.
    n_embd : int
        Embedding (and hidden) dimension.
    n_head : int
        Number of parallel attention heads.
    n_layer : int
        Number of stacked Transformer blocks.
    dropout : float
        Dropout probability throughout the model.
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_embd: int,
        n_head: int,
        n_layer: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer

        # ── Token embeddings ─────────────────────────────────────────────
        self.token_embedding = nn.Embedding(vocab_size, n_embd)

        # ── Position embeddings ──────────────────────────────────────────
        self.position_embedding = nn.Embedding(block_size, n_embd)

        # ── Transformer backbone ─────────────────────────────────────────
        self.blocks = nn.ModuleList(
            [TransformerBlock(n_embd, n_head, dropout) for _ in range(n_layer)]
        )

        # ── Final head ───────────────────────────────────────────────────
        self.ln_f = LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # ── Weight tying ─────────────────────────────────────────────────
        self.token_embedding.weight = self.lm_head.weight

        # ── Initialisation ───────────────────────────────────────────────
        self.apply(self._init_weights)
        self._init_residual_proj()

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        assert T <= self.block_size, (
            f"Sequence length {T} exceeds block_size {self.block_size}"
        )

        tok_emb = self.token_embedding(idx)               # (B, T, n_embd)
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.position_embedding(pos).unsqueeze(0)  # (1, T, n_embd)
        x = tok_emb + pos_emb

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)                          # (B, T, vocab_size)

        loss = None
        if targets is not None:
            logits_flat = logits.view(B * T, self.vocab_size)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    # ── Generation ────────────────────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self.forward(idx_cond)
            logits_last = logits[:, -1, :]

            if temperature > 0.0:
                logits_last = logits_last / temperature
                probs = F.softmax(logits_last, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
            else:
                idx_next = logits_last.argmax(dim=-1, keepdim=True)

            idx = torch.cat((idx, idx_next), dim=1)

        return idx

    # ── Weight initialisation ────────────────────────────────────────────

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """GPT-2 style init for all weights."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def _init_residual_proj(self) -> None:
        """Scale the output projection weights of every sublayer.

        For deep models the residual stream can grow in magnitude; scaling
        the output projections of attention and FFN sublayers by
        ``1 / sqrt(2 * n_layer)`` keeps the variance of the residual
        stream approximately constant regardless of depth.
        """
        scale = 1.0 / math.sqrt(2.0 * self.n_layer)
        for name, param in self.named_parameters():
            # MultiHeadAttention.proj.weight  and  FeedForward.fc_out.weight
            if name.endswith(".proj.weight") or name.endswith(".fc_out.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 * scale)

    # ── Info ─────────────────────────────────────────────────────────────

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def __repr__(self) -> str:
        return (
            f"GPT(vocab_size={self.vocab_size}, n_embd={self.token_embedding.weight.shape[1]}, "
            f"n_head={self.blocks[0].attn.n_head}, n_layer={len(self.blocks)}, "
            f"params={self.num_params():,})"
        )
