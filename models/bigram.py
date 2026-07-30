"""
Bigram Language Model.

The simplest neural language model.  It predicts the next token using
*only* the identity of the current token — absolutely no context.

Mathematically, the model stores a logit matrix W of shape
``(vocab_size, vocab_size)`` where row ``i`` contains the scores for
token ``j`` being the next token given current token ``i``:

    logits[t] = W[t_i]
    P(t_{i+1} = j | t_i) = softmax_j(logits[t])

Training minimises cross-entropy between predicted and actual next tokens.
Although extremely weak (it cannot model anything beyond unigram frequencies
of pairs), it serves as a perfect minimal baseline and pedagogical starting
point before we introduce attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):
    """A bigram language model backed by a single token-embedding table."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size

        # Learnable embedding table: (vocab_size, vocab_size)
        #   Input:  token id i        → look up row i
        #   Output: logits over all vocab_size tokens for next-token prediction
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

        # Weight initialisation: small uniform helps training start stably
        self.apply(self._init_weights)

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Parameters
        ----------
        idx : torch.Tensor
            Input token indices, shape ``(B, T)``.
        targets : torch.Tensor or None
            Target token indices, shape ``(B, T)``.
            If ``None`` only logits are returned (loss = ``None``).

        Returns
        -------
        logits : torch.Tensor — shape ``(B, T, vocab_size)``
        loss : torch.Tensor or None
        """
        B, T = idx.shape

        # (B, T, vocab_size) — logit scores for every token in the sequence
        logits = self.token_embedding_table(idx)

        if targets is None:
            return logits, None

        # CrossEntropyLoss expects (N, C) and (N,) where N = B * T
        logits_flat = logits.view(B * T, self.vocab_size)
        targets_flat = targets.view(B * T)
        loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    # ── Generation ────────────────────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int
    ) -> torch.Tensor:
        """Autoregressively generate tokens one at a time.

        At each step the model looks at the **last** token in the sequence
        (since it is a bigram model) and samples the next token from the
        predicted distribution.

        Parameters
        ----------
        idx : torch.Tensor
            Context prompt, shape ``(B, T)``.
        max_new_tokens : int
            Number of tokens to generate.

        Returns
        -------
        torch.Tensor — shape ``(B, T + max_new_tokens)``
        """
        for _ in range(max_new_tokens):
            # Forward pass: logits shape (B, T, vocab_size)
            logits, _ = self.forward(idx)
            # Focus on the last time-step only (bigram: only current token matters)
            logits_last = logits[:, -1, :]  # (B, vocab_size)
            # Convert to probabilities
            probs = F.softmax(logits_last, dim=-1)  # (B, vocab_size)
            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # Append to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)

        return idx

    # ── Weight init ───────────────────────────────────────────────────────

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Apply a small uniform initialisation to linear & embedding layers."""
        if isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ── Info ──────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        n_params = sum(p.numel() for p in self.parameters())
        return (
            f"BigramLanguageModel(vocab_size={self.vocab_size}, "
            f"params={n_params:,})"
        )
