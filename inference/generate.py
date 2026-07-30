#!/usr/bin/env python3
"""
Standalone inference script.

Usage
-----
    python inference/generate.py --checkpoint checkpoints/gpt_best.pt \\
        --prompt "To be, or not to be" --max_new_tokens 200 \\
        --temperature 0.8 --top_k 40 --top_p 0.9
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Add parent dir to path so we can import project modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.gpt import GPT
from tokenizer.char_tokenizer import CharTokenizer
from tokenizer.bpe_tokenizer import BPETokenizer
from training.trainer import load_checkpoint
from models.generation import generate_text, beam_search


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate text from a trained GPT model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to a .pt checkpoint file.",
    )
    parser.add_argument(
        "--prompt", type=str, default="\n",
        help="Text prompt to condition generation on.",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=200,
        help="Number of tokens to generate.",
    )
    parser.add_argument(
        "--temperature", type=float, default=1.0,
        help="Sampling temperature (>0).  0 = greedy argmax.",
    )
    parser.add_argument(
        "--top_k", type=int, default=0,
        help="Top-k filtering (0 = disabled).",
    )
    parser.add_argument(
        "--top_p", type=float, default=0.0,
        help="Top-p (nucleus) filtering (0 = disabled).",
    )
    parser.add_argument(
        "--beam_width", type=int, default=0,
        help="Beam-search width (0 = use sampling instead).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()

    # ── Device ──────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.seed is not None:
        torch.manual_seed(args.seed)

    # ── Load checkpoint ─────────────────────────────────────────────────
    print(f"[infer] Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Recover configuration
    cfg = ckpt["config"]
    # If the config was saved as a dataclass, it should have all fields.
    # We need vocab_size, block_size, n_embd, n_head, n_layer, dropout.

    # ── Build model ─────────────────────────────────────────────────────
    model = GPT(
        vocab_size=cfg.vocab_size,
        block_size=cfg.block_size,
        n_embd=cfg.n_embd,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        dropout=0.0,  # no dropout during inference
    )
    # Filter out causal_mask buffers — they are computed dynamically
    # and their shape depends on the training block_size.
    state_dict = {
        k: v for k, v in ckpt["model_state_dict"].items()
        if "causal_mask" not in k
    }
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    print(f"[infer] Loaded {model}")

    # ── Build tokenizer ─────────────────────────────────────────────────
    tokenizer_state = ckpt.get("tokenizer", None)
    if tokenizer_state is not None:
        if "stoi" in tokenizer_state and "itos" in tokenizer_state:
            tokenizer = CharTokenizer()
            tokenizer.stoi = tokenizer_state["stoi"]
            tokenizer.itos = {
                int(k): v for k, v in tokenizer_state["itos"].items()
            }
            tokenizer.vocab_size = len(tokenizer.stoi)
        else:
            tokenizer = BPETokenizer()
            tokenizer.load(Path("checkpoints/tokenizer.bpe"))
    else:
        # Fallback: rebuild char tokenizer from scratch
        print("[infer] No tokenizer in checkpoint — fitting from dataset.")
        from datasets.shakespeare import download_tiny_shakespeare

        data_path = download_tiny_shakespeare(cfg.data_dir)
        raw_text = data_path.read_text(encoding="utf-8")
        tokenizer = CharTokenizer()
        tokenizer.fit(raw_text)

    # ── Encode prompt ───────────────────────────────────────────────────
    prompt_ids = tokenizer.encode(args.prompt)
    print(f"[infer] Prompt: {args.prompt!r}")
    print(f"[infer] Prompt tokens ({len(prompt_ids)}): {prompt_ids}")

    # ── Generate ────────────────────────────────────────────────────────
    if args.beam_width > 1:
        print(f"[infer] Beam search (width={args.beam_width})")
        output_ids = beam_search(
            model, prompt_ids,
            max_new_tokens=args.max_new_tokens,
            beam_width=args.beam_width,
            device=device,
        )
    else:
        print(f"[infer] Sampling (temp={args.temperature}, "
              f"top_k={args.top_k}, top_p={args.top_p})")
        output_ids = generate_text(
            model, prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            device=device,
        )

    # ── Decode & print ─────────────────────────────────────────────────
    output_text = tokenizer.decode(output_ids)
    print("\n" + "=" * 60)
    print("GENERATED TEXT")
    print("=" * 60)
    print(output_text)
    print("=" * 60)


if __name__ == "__main__":
    main()
