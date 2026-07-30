"""
Data-loading utilities for language modelling.

Produces random batches of *input* / *target* pairs from the
encoded corpus, where the target at position ``t`` is the token
at position ``t+1`` in the original sequence (next-token prediction).
"""

from typing import List, Tuple

import torch


def encode_text(text: str, stoi: dict[str, int]) -> List[int]:
    """Convert raw text to a flat list of token ids using *stoi*."""
    return [stoi[ch] for ch in text]


def train_val_split(
    data: List[int], train_frac: float = 0.9
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split the encoded data into training and validation tensors.

    Parameters
    ----------
    data : List[int]
        Flat list of encoded token ids.
    train_frac : float
        Fraction of data to use for training (default 0.9).

    Returns
    -------
    train_data : torch.Tensor — shape ``(train_len,)``
    val_data   : torch.Tensor — shape ``(val_len,)``
    """
    n = len(data)
    split_idx = int(n * train_frac)
    train_data = torch.tensor(data[:split_idx], dtype=torch.long)
    val_data = torch.tensor(data[split_idx:], dtype=torch.long)
    return train_data, val_data


def get_batch(
    split: str,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (inputs, targets) for next-token prediction.

    Parameters
    ----------
    split : ``"train"`` or ``"val"``
    train_data, val_data : torch.Tensor
        The encoded corpus tensors.
    batch_size : int
        Number of sequences in the batch.
    block_size : int
        Length of each sequence (context window).
    device : str
        Target device for the returned tensors.

    Returns
    -------
    x : torch.Tensor — shape ``(batch_size, block_size)``
        Input token ids (dtype=torch.long).
    y : torch.Tensor — shape ``(batch_size, block_size)``
        Target token ids — ``y[b, t] = x[b, t+1]``.
    """
    data = train_data if split == "train" else val_data
    n = len(data)

    # Choose `batch_size` random starting positions in the data tensor
    # such that there are at least `block_size + 1` tokens remaining.
    ix = torch.randint(low=0, high=n - block_size, size=(batch_size,))

    # Build input and target sequences
    #   x: tokens at positions [i : i+block_size]
    #   y: tokens at positions [i+1 : i+block_size+1]
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])

    x, y = x.to(device), y.to(device)
    return x, y
