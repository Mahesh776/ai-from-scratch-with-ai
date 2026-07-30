#!/usr/bin/env python3
"""
Full-scale training script.

Balanced config (~60 min on CPU) that produces coherent English.
"""

import time
from pathlib import Path

import torch

from configs.config import GPTConfig
from tokenizer.char_tokenizer import CharTokenizer
from datasets.shakespeare import download_tiny_shakespeare
from training.dataset import encode_text, train_val_split
from training.trainer import train
from models.gpt import GPT


def main() -> None:
    cfg = GPTConfig(
        # ── Balanced architecture (~2.5M params) ────────────────────────
        n_embd=192,
        n_head=6,
        n_layer=4,
        dropout=0.2,
        block_size=128,       # smaller context = 2x faster
        batch_size=32,        # smaller batch = 2x faster
        max_iters=5000,
        eval_interval=500,
        eval_iters=50,        # fewer eval batches = faster evals
        learning_rate=3e-4,
        warmup_iters=200,
        min_lr=1e-5,
        grad_clip=1.0,
        weight_decay=0.1,
    )
    torch.manual_seed(cfg.seed)
    print(f"[main] Device: {cfg.device}")
    print(f"[main] Config: n_embd={cfg.n_embd}, n_layer={cfg.n_layer}, "
          f"n_head={cfg.n_head}, block_size={cfg.block_size}")

    # ── Dataset ──────────────────────────────────────────────────────────
    t0 = time.time()
    data_path: Path = download_tiny_shakespeare(cfg.data_dir)
    raw_text: str = data_path.read_text(encoding="utf-8")
    print(f"[main] Dataset: {len(raw_text):,} chars")

    # ── Tokenizer ────────────────────────────────────────────────────────
    tokenizer = CharTokenizer()
    tokenizer.fit(raw_text)
    print(f"[main] {tokenizer}")

    # ── Encode & split ───────────────────────────────────────────────────
    encoded = encode_text(raw_text, tokenizer.stoi)
    train_data, val_data = train_val_split(encoded, cfg.train_split)
    print(f"[main] Train: {train_data.shape[0]:,}  |  Val: {val_data.shape[0]:,} tokens")

    # ── Build model ──────────────────────────────────────────────────────
    cfg.vocab_size = tokenizer.vocab_size
    model = GPT(
        vocab_size=cfg.vocab_size,
        block_size=cfg.block_size,
        n_embd=cfg.n_embd,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        dropout=cfg.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[main] {model}  —  {n_params:,} params\n")

    # ── Train ────────────────────────────────────────────────────────────
    model = train(
        model, train_data, val_data, cfg,
        tokenizer_state={"stoi": tokenizer.stoi, "itos": tokenizer.itos},
    )

    elapsed = time.time() - t0
    print(f"[main] Total training time: {elapsed/60:.1f} minutes")

    # ── Generate samples ─────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  GENERATED TEXT")
    print(f"{'=' * 60}")

    model.eval()
    prompts = [
        ("Unconditional", "\n"),
        ("Romeo and Juliet", "O Romeo, Romeo! "),
        ("Hamlet", "To be, or not to be"),
        ("Julius Caesar", "Friends, Romans, countrymen, "),
    ]
    for label, prompt in prompts:
        prompt_ids = tokenizer.encode(prompt)
        context = torch.tensor([prompt_ids], dtype=torch.long, device=cfg.device)

        for temp_label, temp in [("t=0.7", 0.7), ("t=0.9", 0.9)]:
            torch.manual_seed(42)
            generated = model.generate(context, 400, temperature=temp)
            text = tokenizer.decode(generated[0].tolist())
            # Only show the generated part (after prompt)
            continuation = text[len(prompt):]

            print(f"\n--- {label} ({temp_label}) ---")
            print(continuation[:300])
            print("─" * 50)

    print(f"\nDone.  Best checkpoint: {cfg.checkpoint_dir}/gpt_best.pt")


if __name__ == "__main__":
    main()
