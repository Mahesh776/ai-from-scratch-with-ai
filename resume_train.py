#!/usr/bin/env python3
"""
Resume training from the best checkpoint and train further.
"""

from pathlib import Path

import torch

from configs.config import GPTConfig
from tokenizer.char_tokenizer import CharTokenizer
from datasets.shakespeare import download_tiny_shakespeare
from training.dataset import encode_text, train_val_split
from training.trainer import train, load_checkpoint
from models.gpt import GPT


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Load checkpoint for config ───────────────────────────────────────
    ckpt_path = Path("checkpoints/gpt_best.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    old_cfg = ckpt["config"]

    # ── New config — continue training ──────────────────────────────────
    cfg = GPTConfig(
        n_embd=old_cfg.n_embd,
        n_head=old_cfg.n_head,
        n_layer=old_cfg.n_layer,
        dropout=old_cfg.dropout,
        block_size=old_cfg.block_size,
        batch_size=old_cfg.batch_size,
        max_iters=old_cfg.max_iters + 5000,  # train 5000 more steps
        eval_interval=500,
        eval_iters=50,
        learning_rate=2e-4,   # slightly lower for continued training
        warmup_iters=100,
        min_lr=1e-6,
        grad_clip=1.0,
        weight_decay=0.1,
        seed=42,
    )
    torch.manual_seed(cfg.seed)
    print(f"[main] Device: {device}")

    # ── Dataset ──────────────────────────────────────────────────────────
    data_path: Path = download_tiny_shakespeare(cfg.data_dir)
    raw_text: str = data_path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer()
    tokenizer.fit(raw_text)
    encoded = encode_text(raw_text, tokenizer.stoi)
    train_data, val_data = train_val_split(encoded, cfg.train_split)
    print(f"[main] Train: {train_data.shape[0]:,}  |  Val: {val_data.shape[0]:,} tokens")

    # ── Rebuild model ────────────────────────────────────────────────────
    cfg.vocab_size = tokenizer.vocab_size
    model = GPT(
        vocab_size=cfg.vocab_size,
        block_size=cfg.block_size,
        n_embd=cfg.n_embd,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        dropout=cfg.dropout,
    )
    # Load weights
    state_dict = {
        k: v for k, v in ckpt["model_state_dict"].items()
        if "causal_mask" not in k
    }
    model.load_state_dict(state_dict, strict=False)
    print(f"[main] Loaded checkpoint from step {ckpt.get('step', '?')}")
    print(f"[main] {model}  —  {sum(p.numel() for p in model.parameters()):,} params\n")

    # ── Resume training ──────────────────────────────────────────────────
    model = train(
        model, train_data, val_data, cfg,
        tokenizer_state={"stoi": tokenizer.stoi, "itos": tokenizer.itos},
        resume_path=ckpt_path,
    )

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
        context = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generated = model.generate(context, 500, temperature=0.7)
        text = tokenizer.decode(generated[0].tolist())

        continuation = text[len(prompt):]
        print(f"\n--- {label} ---")
        print(continuation[:400])
        print("─" * 50)

    print(f"\nDone.  Checkpoint: {cfg.checkpoint_dir}/gpt_best.pt")


if __name__ == "__main__":
    main()
