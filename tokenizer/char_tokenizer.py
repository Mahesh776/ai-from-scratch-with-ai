"""
Character-level tokenizer.

Maps every unique character in a corpus ↔ integer index.
This is the simplest form of tokenization — no subword
splitting, no special tokens.  It serves as a perfect
pedagogical starting point before we graduate to BPE.
"""

import pickle
from pathlib import Path
from typing import List, Optional


class CharTokenizer:
    """A character-level tokeniser with encode / decode / save / load."""

    def __init__(self) -> None:
        self.stoi: dict[str, int] = {}
        """Character → integer lookup table."""

        self.itos: dict[int, str] = {}
        """Integer → character lookup table (inverse of stoi)."""

        self.vocab_size: int = 0
        """Number of unique characters in the vocabulary."""

    # ── Vocabulary construction ───────────────────────────────────────────

    def fit(self, text: str) -> None:
        """Build the character vocabulary from *text*.

        Every unique character in *text* is assigned a unique integer index.
        Sorting guarantees deterministic ordering across runs.
        """
        chars: list[str] = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    # ── Encoding / Decoding ───────────────────────────────────────────────

    def encode(self, text: str) -> List[int]:
        """Convert a string into a list of integer token ids.

        Example:
            >>> tokenizer.encode("hello")
            [10, 12, 15, 15, 18]   # (indicative values)
        """
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: List[int]) -> str:
        """Convert a list of integer token ids back into a string.

        Example:
            >>> tokenizer.decode([10, 12, 15, 15, 18])
            "hello"
        """
        return "".join(self.itos[i] for i in ids)

    # ── Serialisation ─────────────────────────────────────────────────────

    def save(self, path: Path | str) -> None:
        """Persist the vocabulary to disk via pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"stoi": self.stoi, "itos": self.itos}, f)

    def load(self, path: Path | str) -> None:
        """Restore the vocabulary from a pickle file."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.stoi = data["stoi"]
        self.itos = data["itos"]
        self.vocab_size = len(self.stoi)

    # ── Representation ─────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"CharTokenizer(vocab_size={self.vocab_size}, "
            f"chars={list(self.stoi.keys())})"
        )
