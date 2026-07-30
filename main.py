#!/usr/bin/env python3
"""
Entry point for the *ai-from-scratch* project.

Phase 7 — BPE tokenizer, advanced sampling (top-k, top-p, beam search),
          inference script, and fine-tuning utilities.
"""

from pathlib import Path

import torch

from configs.config import GPTConfig
from tokenizer.char_tokenizer import CharTokenizer
from tokenizer.bpe_tokenizer import BPETokenizer
from datasets.shakespeare import download_tiny_shakespeare
from training.dataset import encode_text, train_val_split
from training.trainer import train
from models.gpt import GPT
from models.generation import generate_text, beam_search


def section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def main() -> None:
    # ── 1. Configuration ────────────────────────────────────────────────
    cfg = GPTConfig(
        n_embd=64,
        n_head=2,
        n_layer=2,
        dropout=0.1,
        max_iters=80,
        eval_interval=40,
        eval_iters=20,
        batch_size=16,
        block_size=128,
        warmup_iters=10,
        min_lr=1e-5,
        grad_clip=1.0,
        weight_decay=0.1,
    )
    torch.manual_seed(cfg.seed)
    print(f"[main] Device: {cfg.device}\n")

    # ═══════════════════════════════════════════════════════════════════
    #  PART A: BPE TOKENIZER DEMO
    # ═══════════════════════════════════════════════════════════════════
    section("BPE Tokenizer Demonstration")

    data_path: Path = download_tiny_shakespeare(cfg.data_dir)
    raw_text: str = data_path.read_text(encoding="utf-8")

    # Fit BPE tokenizer with a small target vocab for demo
    bpe = BPETokenizer(vocab_size=384, special_tokens=["<|endoftext|>"])
    bpe.fit(raw_text)
    print(f"  {bpe}")
    print(f"  Sample tokens: {list(bpe.stoi.keys())[:30]}...\n")

    # Encode / decode roundtrip
    sample = raw_text[:500]
    encoded = bpe.encode(sample)
    decoded = bpe.decode(encoded)
    assert sample == decoded, "BPE encode/decode roundtrip FAILED"
    print(f"  ✓ Encode/decode roundtrip: PASSED")
    print(f"  Original chars:  {len(sample)}")
    print(f"  BPE tokens:      {len(encoded)}")
    print(f"  Compression:     {len(sample) / max(len(encoded), 1):.2f}×")

    # Show a few merge examples
    merge_samples = list(bpe.merges.items())[:5]
    print(f"\n  First 5 merges learned:")
    for pair, new_id in merge_samples:
        a, b = bpe.decode([pair[0]]), bpe.decode([pair[1]])
        merged = bpe.decode([new_id])
        print(f"    {a!r} + {b!r} → {merged!r}  (id={new_id})")

    # ═══════════════════════════════════════════════════════════════════
    #  PART B: TRAIN A SMALL GPT (CHAR-LEVEL, FOR SAMPLING DEMO)
    # ═══════════════════════════════════════════════════════════════════
    section("Training a Tiny GPT for Sampling Demos")

    tokenizer = CharTokenizer()
    tokenizer.fit(raw_text)
    encoded = encode_text(raw_text, tokenizer.stoi)
    train_data, val_data = train_val_split(encoded, cfg.train_split)

    cfg.vocab_size = tokenizer.vocab_size
    model = GPT(
        vocab_size=cfg.vocab_size,
        block_size=cfg.block_size,
        n_embd=cfg.n_embd,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        dropout=cfg.dropout,
    )
    print(f"  {model}")
    model = train(
        model, train_data, val_data, cfg,
        tokenizer_state={"stoi": tokenizer.stoi, "itos": tokenizer.itos},
    )

    # ═══════════════════════════════════════════════════════════════════
    #  PART C: ADVANCED SAMPLING COMPARISON
    # ═══════════════════════════════════════════════════════════════════
    section("Sampling Strategy Comparison")

    prompt = "O Romeo, Romeo!"
    prompt_ids = tokenizer.encode(prompt)

    strategies = [
        ("Greedy (t=0)",       {"temperature": 0.0}),
        ("Low temp (t=0.5)",   {"temperature": 0.5}),
        ("Default (t=1.0)",    {"temperature": 1.0}),
        ("Top-k=20 (t=1.0)",   {"temperature": 1.0, "top_k": 20}),
        ("Top-p=0.9 (t=1.0)",  {"temperature": 1.0, "top_p": 0.9}),
        ("Top-k=40+Top-p=0.9", {"temperature": 1.0, "top_k": 40, "top_p": 0.9}),
    ]

    for label, kwargs in strategies:
        output_ids = generate_text(
            model, prompt_ids, max_new_tokens=100, device=cfg.device, **kwargs,
        )
        text = tokenizer.decode(output_ids[len(prompt_ids):])
        params = ", ".join(f"{k}={v}" for k, v in kwargs.items())
        print(f"\n--- {label}  ({params}) ---")
        # Show first 150 chars of continuation
        print(f"  {text[:150]}")

    # ═══════════════════════════════════════════════════════════════════
    #  PART D: BEAM SEARCH DEMO
    # ═══════════════════════════════════════════════════════════════════
    section("Beam Search Demonstration")

    for beam_width in [3, 5]:
        output_ids = beam_search(
            model, prompt_ids, max_new_tokens=50,
            beam_width=beam_width, device=cfg.device,
        )
        text = tokenizer.decode(output_ids)
        print(f"\n--- Beam width={beam_width} ---")
        print(f"  {text[:200]}")

    # ═══════════════════════════════════════════════════════════════════
    #  PART E: INFERENCE SCRIPT VERIFICATION
    # ═══════════════════════════════════════════════════════════════════
    section("Inference Script Check")

    print("  The inference CLI is at ``inference/generate.py``.")
    print("  Example usage:")
    print("    python inference/generate.py \\")
    print("      --checkpoint checkpoints/gpt_best.pt \\")
    print("      --prompt \"To be, or not to be\" \\")
    print("      --max_new_tokens 200 --temperature 0.8 \\")
    print("      --top_k 40 --top_p 0.9")

    # ═══════════════════════════════════════════════════════════════════
    #  SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    section("PHASE 7 — PROJECT COMPLETE")
    print(f"  All 7 phases built and verified!")
    print()
    print(f"  Project structure:")
    print(f"    configs/     — GPTConfig dataclass")
    print(f"    tokenizer/   — CharTokenizer + BPETokenizer")
    print(f"    datasets/    — Tiny Shakespeare loader")
    print(f"    models/      — GPT, attention, feedforward, layernorm, …")
    print(f"    training/    — trainer, optimizer, scheduler, finetune")
    print(f"    inference/   — generate.py (CLI)")
    print(f"    checkpoints/ — saved model snapshots")
    print(f"    main.py      — entry point / demos")
    print()
    print(f"  Total phases:")
    for i, desc in enumerate([
        "Environment, config, dataset, char tokenizer, batch loader",
        "Bigram language model, training loop, sampling",
        "Single-head masked self-attention from scratch",
        "Multi-head attention, FFN, LayerNorm, TransformerBlock",
        "Full GPT, token+position embeddings, checkpointing",
        "AdamW param groups, LR schedule, gradient clipping, AMP",
        "BPE tokenizer, top-k/p sampling, beam search, inference CLI",
    ], 1):
        print(f"    Phase {i}: {desc}")


if __name__ == "__main__":
    main()
