#!/usr/bin/env python3
"""
Load the best checkpoint and generate coherent English text.
"""

from pathlib import Path

import torch

from models.gpt import GPT
from tokenizer.char_tokenizer import CharTokenizer
from training.trainer import load_checkpoint


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Load checkpoint ──────────────────────────────────────────────────
    ckpt_path = Path("checkpoints/gpt_best.pt")
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    # ── Rebuild model ────────────────────────────────────────────────────
    model = GPT(
        vocab_size=cfg.vocab_size,
        block_size=cfg.block_size,
        n_embd=cfg.n_embd,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        dropout=0.0,
    )
    state_dict = {
        k: v for k, v in ckpt["model_state_dict"].items()
        if "causal_mask" not in k
    }
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    step = ckpt.get("step", "?")
    val_loss = ckpt.get("loss", "?")
    print(f"Loaded {model}  —  step={step}, val_loss={val_loss}")

    # ── Rebuild tokenizer ────────────────────────────────────────────────
    tok_data = ckpt["tokenizer"]
    tokenizer = CharTokenizer()
    tokenizer.stoi = tok_data["stoi"]
    tokenizer.itos = {int(k): v for k, v in tok_data["itos"].items()}
    tokenizer.vocab_size = len(tokenizer.stoi)

    # ── Generate ─────────────────────────────────────────────────────────
    prompts = [
        ("Unconditional", "\n"),
        ("Romeo and Juliet", "O Romeo, Romeo! "),
        ("Hamlet soliloquy", "To be, or not to be"),
        ("Julius Caesar", "Friends, Romans, countrymen, "),
        ("The Tempest", "Our revels now are ended "),
        ("King Lear", "Lear: "),
    ]

    for temperature in [0.6, 0.8, 1.0]:
        print(f"\n{'=' * 60}")
        print(f"  TEMPERATURE = {temperature}")
        print(f"{'=' * 60}")

        for label, prompt in prompts:
            torch.manual_seed(42)
            prompt_ids = tokenizer.encode(prompt)
            context = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            generated = model.generate(context, 600, temperature=temperature)
            text = tokenizer.decode(generated[0].tolist())

            # Remove prompt for display
            continuation = text[len(prompt):]

            print(f"\n--- {label} (t={temperature}) ---")
            print(continuation[:400])
            print("─" * 50)

    print("\nDone.")


if __name__ == "__main__":
    main()
