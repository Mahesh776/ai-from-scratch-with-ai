"""
Byte-Pair Encoding (BPE) tokenizer — implemented from scratch.

BPE is a subword tokenisation algorithm used by GPT-2, GPT-3, etc.
It starts with a vocabulary of individual characters and iteratively
merges the most frequent adjacent pair of tokens.

Algorithm
─────────
1. Initialise vocabulary with every unique byte (0–255).
2. Count frequencies of all adjacent token pairs in the corpus.
3. Merge the most frequent pair into a new token.
4. Repeat (2–3) until the desired vocabulary size is reached.
Encoding then greedily applies the learned merges in priority order.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Optional


class BPETokenizer:
    """Byte-Pair Encoding tokeniser with encode / decode / save / load.

    Parameters
    ----------
    vocab_size : int
        Desired vocabulary size (must be ≥ 256, the byte vocabulary).
    special_tokens : list[str] or None
        Additional tokens to reserve (e.g. ``["<|endoftext|>"]``).
    """

    def __init__(
        self,
        vocab_size: int = 512,
        special_tokens: list[str] | None = None,
    ) -> None:
        assert vocab_size >= 256, "vocab_size must be at least 256 (byte vocab)"
        self.target_vocab_size = vocab_size
        self.special_tokens = special_tokens or []

        # Internal bookkeeping
        self.merges: dict[tuple[int, int], int] = {}
        """(token_a, token_b) → merged_token_id — ordered by merge priority."""

        self.vocab: dict[int, bytes] = {}
        """token_id → raw bytes representation."""

        self.stoi: dict[str, int] = {}
        """string → token_id (for decode)."""

        self.itos: dict[int, str] = {}
        """token_id → string (for decode)."""

        self.vocab_size: int = 0

    # ── Fitting (learning merges) ─────────────────────────────────────────

    def fit(self, text: str) -> None:
        """Learn BPE merges from *text*.

        The vocabulary starts with 256 byte tokens (0–255).  Special tokens
        get IDs 256, 257, … *before* any learned merges, reserving them
        permanent positions.
        """
        # Convert text to a list of token IDs (each byte → its own ID).
        data = list(text.encode("utf-8"))
        assert len(data) > 0, "Cannot fit BPE on empty text"

        # ── Initialise byte vocabulary ────────────────────────────────
        # Every byte value (0–255) gets a token.  In the rare case that
        # some bytes are never seen in the corpus we still reserve them.
        self.vocab = {i: bytes([i]) for i in range(256)}
        next_id = 256

        # Reserve space for special tokens
        for token_str in self.special_tokens:
            self.vocab[next_id] = token_str.encode("utf-8")
            next_id += 1

        # ── BPE merge loop ─────────────────────────────────────────────
        while next_id < self.target_vocab_size:
            # Count adjacent pairs
            pair_counts: dict[tuple[int, int], int] = {}
            for i in range(len(data) - 1):
                pair = (data[i], data[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

            if not pair_counts:
                break  # no more pairs to merge

            # Find the most frequent pair
            best_pair = max(pair_counts, key=pair_counts.get)

            # Record the merge
            self.merges[best_pair] = next_id
            self.vocab[next_id] = (
                self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            )

            # Apply the merge to the data
            merged: list[int] = []
            i = 0
            while i < len(data):
                if (
                    i < len(data) - 1
                    and (data[i], data[i + 1]) == best_pair
                ):
                    merged.append(next_id)
                    i += 2
                else:
                    merged.append(data[i])
                    i += 1
            data = merged
            next_id += 1

        self.vocab_size = len(self.vocab)
        self._build_lookups()

    def _build_lookups(self) -> None:
        """Build the string ↔ id lookup tables from the vocab."""
        self.stoi = {}
        self.itos = {}
        for tid, raw_bytes in self.vocab.items():
            s = raw_bytes.decode("utf-8", errors="replace")
            self.stoi[s] = tid
            self.itos[tid] = s

    # ── Encoding / Decoding ──────────────────────────────────────────────

    def encode(self, text: str) -> List[int]:
        """Tokenise *text* by greedily applying learned BPE merges.

        The algorithm starts with a byte-level tokenisation and repeatedly
        merges the *earliest possible* pair, using the merge priority
        order learned during ``fit()``.
        """
        data = list(text.encode("utf-8"))

        # Greedily apply merges in the order they were learned.
        # The `merges` dict is iterated in insertion order (Python 3.7+),
        # which corresponds to merge priority — earlier merges are applied
        # first when the opportunity arises.
        while True:
            # Find the *first* position where a known merge can be applied
            best_pos = -1
            best_pair = None
            for i in range(len(data) - 1):
                pair = (data[i], data[i + 1])
                if pair in self.merges:
                    best_pos = i
                    best_pair = pair
                    break

            if best_pair is None:
                break  # no more merges can be applied

            # Apply the merge at best_pos
            new_id = self.merges[best_pair]
            data = (
                data[:best_pos]
                + [new_id]
                + data[best_pos + 2 :]
            )

        return data

    def decode(self, ids: List[int]) -> str:
        """Convert a list of token IDs back into a string."""
        chunks = bytearray()
        for tid in ids:
            chunks.extend(self.vocab.get(tid, b"\xef\xbf\xbd"))
        return chunks.decode("utf-8", errors="replace")

    # ── Serialisation ─────────────────────────────────────────────────────

    def save(self, path: Path | str) -> None:
        """Persist the tokeniser state to a pickle file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "merges": self.merges,
                    "vocab": self.vocab,
                    "stoi": self.stoi,
                    "itos": self.itos,
                    "vocab_size": self.vocab_size,
                    "target_vocab_size": self.target_vocab_size,
                    "special_tokens": self.special_tokens,
                },
                f,
            )

    def load(self, path: Path | str) -> None:
        """Restore the tokeniser from a pickle file."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.merges = data["merges"]
        self.vocab = data["vocab"]
        self.stoi = data["stoi"]
        self.itos = data["itos"]
        self.vocab_size = data["vocab_size"]
        self.target_vocab_size = data["target_vocab_size"]
        self.special_tokens = data["special_tokens"]

    def __repr__(self) -> str:
        return (
            f"BPETokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self.merges)}, "
            f"special={self.special_tokens})"
        )
