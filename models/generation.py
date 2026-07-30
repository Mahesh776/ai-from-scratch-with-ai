"""
Advanced generation utilities for autoregressive text generation.

Provides sampling functions with:
  • **Temperature** — flatten / sharpen the distribution
  • **Top-k** — keep only the ``k`` most probable tokens before sampling
  • **Top-p (nucleus)** — keep the smallest set of tokens whose
    cumulative probability exceeds ``p``
  • **Beam search** — maintain ``beam_width`` hypotheses and pick the
    best at the end.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .gpt import GPT


# ═════════════════════════════════════════════════════════════════════════
# Filtering helpers
# ═════════════════════════════════════════════════════════════════════════


def _top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Zero out all tokens except the top-*k* most probable.

    Parameters
    ----------
    logits : (B, V) tensor.
    k : int — number of tokens to keep.

    Returns
    -------
    torch.Tensor — same shape, logits for non-top-k set to ``-inf``.
    """
    if k <= 0:
        return logits
    values, _ = torch.topk(logits, min(k, logits.size(-1)))
    threshold = values[..., -1, None]  # smallest kept value per row
    return logits.masked_fill(logits < threshold, float("-inf"))


def _top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus filtering: keep the smallest set of tokens whose
    cumulative probability exceeds *p*.

    Parameters
    ----------
    logits : (B, V) tensor.
    p : float in (0, 1) — cumulative probability threshold.

    Returns
    -------
    torch.Tensor — same shape, logits outside the nucleus set to ``-inf``.
    """
    if p <= 0.0 or p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # Remove tokens with cumulative probability above the threshold.
    # We *always* keep at least one token.
    sorted_mask = cumulative_probs > p
    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()  # shift right
    sorted_mask[..., 0] = False  # always keep the first (top) token

    # Scatter the mask back to the original ordering
    indices_to_remove = sorted_mask.scatter(
        -1, sorted_indices, sorted_mask
    )
    return logits.masked_fill(indices_to_remove, float("-inf"))


# ═════════════════════════════════════════════════════════════════════════
# Single-step sampling
# ═════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def sample_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
) -> torch.Tensor:
    """Sample one token from the logit distribution with optional filtering.

    Parameters
    ----------
    logits : (B, V) tensor — raw logit scores.
    temperature : float — scaling factor (1.0 = no change).
    top_k : int — if > 0, only the top-k tokens are considered.
    top_p : float — if in (0, 1), nucleus sampling is applied.

    Returns
    -------
    torch.Tensor — (B, 1) sampled token IDs.
    """
    if temperature > 0.0:
        logits = logits / temperature

    # Apply filters (order: top-k first, then top-p)
    if top_k > 0:
        logits = _top_k_filter(logits, top_k)
    if 0.0 < top_p < 1.0:
        logits = _top_p_filter(logits, top_p)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


# ═════════════════════════════════════════════════════════════════════════
# Autoregressive generation
# ═════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def generate_text(
    model: GPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    device: str = "cpu",
) -> list[int]:
    """Generate a sequence of token IDs from a prompt.

    Parameters
    ----------
    model : GPT
        The language model.
    prompt_ids : list[int]
        Token IDs for the prompt context.
    max_new_tokens : int
        How many tokens to generate.
    temperature : float
        Sampling temperature (default 1.0).
    top_k : int
        If > 0, only sample from the ``top_k`` most probable tokens.
    top_p : float
        If in (0, 1), sample from the smallest set whose cumulative
        probability exceeds ``top_p``.
    device : str
        Device to run generation on.

    Returns
    -------
    list[int]
        Concatenated ``prompt_ids + generated_ids``.
    """
    model.eval()
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = context[:, -model.block_size :]
        logits, _ = model(idx_cond)
        logits_last = logits[:, -1, :]  # (B, V)

        idx_next = sample_logits(
            logits_last,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        context = torch.cat((context, idx_next), dim=1)

    return context[0].tolist()


# ═════════════════════════════════════════════════════════════════════════
# Beam search
# ═════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def beam_search(
    model: GPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    beam_width: int = 5,
    device: str = "cpu",
) -> list[int]:
    """Beam search: maintain multiple hypotheses and choose the best.

    Parameters
    ----------
    model : GPT
        The language model.
    prompt_ids : list[int]
        Token IDs for the prompt context.
    max_new_tokens : int
        Number of tokens to generate.
    beam_width : int
        Number of parallel hypotheses (``k`` in beam search).
    device : str

    Returns
    -------
    list[int] — the best (highest cumulative log-probability) sequence.
    """
    model.eval()
    B = beam_width

    # Initialise beams from the prompt
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    beams = prompt.expand(B, -1).contiguous()  # (B, T)
    beam_scores = torch.zeros(B, device=device)

    for step in range(max_new_tokens):
        # Forward all beams
        idx_cond = beams[:, -model.block_size :]
        logits, _ = model(idx_cond)
        logits_last = logits[:, -1, :]  # (B, V)

        # Log-probabilities of the next token
        log_probs = F.log_softmax(logits_last, dim=-1)  # (B, V)

        # Add current beam scores
        scores = beam_scores.unsqueeze(-1) + log_probs  # (B, V)

        # Flatten and find top-B candidates
        scores_flat = scores.view(-1)  # (B * V)
        top_scores, top_indices = torch.topk(scores_flat, B)

        # Decode which beam and token produced each candidate
        beam_indices = top_indices // log_probs.size(-1)  # which beam
        token_indices = top_indices % log_probs.size(-1)  # which token

        # Update beams
        new_beams = []
        for i in range(B):
            beam_idx = beam_indices[i].item()
            token_idx = token_indices[i].item()
            new_seq = torch.cat(
                [beams[beam_idx], torch.tensor([token_idx], device=device)]
            )
            new_beams.append(new_seq)

        beams = torch.stack(new_beams)
        beam_scores = top_scores
        # Prevent scores from growing unbounded — renormalise
        beam_scores = beam_scores - beam_scores[0]

    # Return the best beam (highest cumulative log-prob)
    best_idx = beam_scores.argmax().item()
    return beams[best_idx].tolist()
