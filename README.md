# AI from Scratch

A from-scratch implementation of a GPT (decoder-only transformer) language model in PyTorch — no third-party model libraries, no black boxes.

## Features

- **GPT architecture** — token embeddings, positional encodings, multi-head masked self-attention, feedforward networks, LayerNorm, residual connections
- **BPE tokenizer** — byte-pair encoding built from scratch (no HuggingFace `tokenizers`)
- **Character tokenizer** — simple character-level alternative
- **Advanced sampling** — temperature scaling, top-k filtering, top-p (nucleus) sampling, beam search
- **Full training pipeline** — AdamW with decoupled weight decay, cosine LR schedule with linear warmup, gradient clipping, mixed-precision (AMP) training
- **Checkpointing** — save/load with optimizer state, resume training
- **Fine-tuning utilities** — adapter for continued training on custom data
- **Inference CLI** — generate text from a trained checkpoint

## Project Structure

```
configs/        — GPTConfig dataclass (all hyperparameters)
tokenizer/      — CharTokenizer + BPETokenizer
datasets/       — Tiny Shakespeare loader
models/         — GPT, attention, feedforward, layernorm, transformer block
training/       — trainer, optimizer, scheduler, finetune utilities
inference/      — generate.py CLI
checkpoints/    — saved model snapshots
main.py         — entry point / demos
generate_demo.py— load checkpoint and generate samples
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- NumPy
- tqdm

## Quick Start

Train a small GPT on Tiny Shakespeare:

```bash
python main.py
```

Generate text from a trained checkpoint:

```bash
python inference/generate.py \
  --checkpoint checkpoints/gpt_best.pt \
  --prompt "To be, or not to be" \
  --max_new_tokens 200 \
  --temperature 0.8 \
  --top_k 40 \
  --top_p 0.9
```

Load a checkpoint and generate demo samples:

```bash
python generate_demo.py
```

## Configuration

All hyperparameters are in `configs/config.py` — model size, training schedule, optimizer settings, paths, and hardware config.

## Training

```bash
# Train from scratch
python main.py

# Resume from checkpoint
python train_continue.py

# Full training with custom config
python train_full.py
```

## License

MIT
