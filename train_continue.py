#!/usr/bin/env python3
"""
Continue training with optimized settings for faster CPU progress.
"""

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from configs.config import GPTConfig
from tokenizer.char_tokenizer import CharTokenizer
from datasets.shakespeare import download_tiny_shakespeare
from training.dataset import encode_text, train_val_split, get_batch
from training.optimizer import configure_optimizers
from training.scheduler import get_lr
from training.trainer import save_checkpoint
from models.gpt import GPT


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, eval_iters=20):
    out = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split, train_data, val_data,
                               cfg.batch_size, cfg.block_size, cfg.device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = float(losses.mean().item())
    model.train()
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Load previous checkpoint ─────────────────────────────────────────
    ckpt_path = Path("checkpoints/gpt_best.pt")
    old_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    old_cfg = old_ckpt["config"]

    # ── Config ───────────────────────────────────────────────────────────
    TOTAL_STEPS = 10000   # target
    cfg = GPTConfig(
        n_embd=old_cfg.n_embd,
        n_head=old_cfg.n_head,
        n_layer=old_cfg.n_layer,
        dropout=old_cfg.dropout,
        block_size=old_cfg.block_size,
        batch_size=32,
        max_iters=TOTAL_STEPS,
        eval_interval=500,
        eval_iters=20,          # faster evals
        learning_rate=2e-4,
        warmup_iters=0,         # no warmup for continued training
        min_lr=5e-6,
        grad_clip=1.0,
        weight_decay=0.1,
        seed=42,
    )
    torch.manual_seed(cfg.seed)

    # ── Data ─────────────────────────────────────────────────────────────
    data_path = download_tiny_shakespeare(cfg.data_dir)
    raw_text = data_path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer()
    tokenizer.fit(raw_text)
    encoded = encode_text(raw_text, tokenizer.stoi)
    train_data, val_data = train_val_split(encoded, cfg.train_split)

    # ── Model ────────────────────────────────────────────────────────────
    cfg.vocab_size = tokenizer.vocab_size
    model = GPT(vocab_size=cfg.vocab_size, block_size=cfg.block_size,
                n_embd=cfg.n_embd, n_head=cfg.n_head,
                n_layer=cfg.n_layer, dropout=cfg.dropout)
    state_dict = {k: v for k, v in old_ckpt["model_state_dict"].items()
                  if "causal_mask" not in k}
    model.load_state_dict(state_dict, strict=False)
    model.to(device)

    # ── Optimizer ────────────────────────────────────────────────────────
    optimizer = configure_optimizers(model, weight_decay=cfg.weight_decay,
                                     learning_rate=cfg.learning_rate,
                                     betas=(cfg.beta1, cfg.beta2),
                                     device_type=device)

    start_step = old_ckpt.get("step", 0) + 1
    best_val_loss = old_ckpt.get("loss", float("inf"))
    tokens_per_step = cfg.batch_size * cfg.block_size

    print(f"[train] Resuming from step {start_step}, best val loss: {best_val_loss:.4f}")
    print(f"[train] {'step':<7} {'lr':<10} {'train loss':<11} {'val loss':<11} "
          f"{'val ppl':<8} {'tok/s':<9}")
    print(f"[train] {'─' * 58}")

    t_start = time.time()
    for step in range(start_step, cfg.max_iters):
        t0 = time.time()

        # LR schedule
        lr = get_lr(step, cfg.max_iters, cfg.warmup_iters,
                    cfg.learning_rate, cfg.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Training step
        xb, yb = get_batch("train", train_data, val_data,
                           cfg.batch_size, cfg.block_size, cfg.device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        loss.backward()
        if cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        dt = time.time() - t0

        # Eval
        if step % cfg.eval_interval == 0 or step == cfg.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, cfg,
                                   eval_iters=cfg.eval_iters)
            val_ppl = 2.0 ** losses["val"]
            elapsed = time.time() - t_start

            print(f"[train] {step:<7} {lr:<10.2e} {losses['train']:<11.4f} "
                  f"{losses['val']:<11.4f} {val_ppl:<8.2f} "
                  f"{tokens_per_step/max(dt,1e-6):<9.0f}  "
                  f"[{elapsed/60:.1f} min]")

            # Save if improved
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(model, optimizer, cfg, step, losses["val"],
                                tokenizer_state={"stoi": tokenizer.stoi,
                                                  "itos": tokenizer.itos},
                                filename="gpt_best.pt")

    elapsed = time.time() - t_start
    print(f"\n[train] Training complete.  Total: {elapsed/60:.1f} min")
    print(f"[train] Best val loss: {best_val_loss:.4f}")

    # ── Generate ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  GENERATED TEXT")
    print(f"{'=' * 60}")
    model.eval()
    for prompt in ["\n", "O Romeo, Romeo! ", "To be, or not to be"]:
        prompt_ids = tokenizer.encode(prompt)
        ctx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        gen = model.generate(ctx, 400, temperature=0.7)
        text = tokenizer.decode(gen[0].tolist())
        print(f"\n--- {prompt[:20]!r} ---")
        print(text[len(prompt):300+len(prompt)] if prompt else text[:300])
        print("─" * 50)

    print("\nDone.")


if __name__ == "__main__":
    main()
