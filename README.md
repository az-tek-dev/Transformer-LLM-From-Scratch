# Transformer LLM from Scratch

A decoder-only Transformer language model written in Rust, covering the full path from raw text to generated tokens:

- **Tokenisation** — character vocabulary or byte-pair encoding (BPE)
- **Attention** — multi-head causal self-attention
- **Training** — reverse-mode autodiff, Adam, gradient clipping, checkpoints
- **Inference** — temperature and top-k sampling

For technical support, questions, or collaboration opportunities, feel free to contact me at [gmail: k0913613@gmail.com, telegram: https://t.me/az_tekDev].

## Requirements

- Rust 1.70 or newer (`rustc` / `cargo` already on your PATH)

This repository does not vendor a toolchain and does not fetch crates.

## Project layout

```
.
├── Cargo.toml
├── README.md
├── data/
│   └── corpus.txt          # tiny public-domain-style training text
└── src/
    ├── tensor.rs           # dense f32 tensors and math kernels
    ├── autograd.rs         # tape-based reverse-mode autodiff
    ├── tokenizer.rs        # character and BPE tokenizers
    ├── attention.rs        # multi-head causal self-attention
    ├── model.rs            # GPT-style decoder stack
    ├── train.rs            # training loop
    ├── infer.rs            # autoregressive generation
    ├── checkpoint.rs       # binary save / load
    └── main.rs             # CLI
```

## Architecture

The model is a pre-norm decoder Transformer:

1. Token embedding plus learned positional embedding
2. `n_layers` blocks of:
   - LayerNorm
   - Multi-head causal self-attention with residual connection
   - LayerNorm
   - Feed-forward network (`Linear → GELU → Linear`) with residual connection
3. Final LayerNorm
4. Language-model head with weights tied to the token embedding table

Default tiny configuration, meant for CPU experiments:

| Hyperparameter | Default |
| --- | --- |
| `d_model` | 64 |
| `n_heads` | 4 |
| `n_layers` | 2 |
| `d_ff` | 256 |
| `seq_len` | 32 |
| batch size | 8 |

## Build

```bash
cargo build --release
```

## Tokenize

```bash
cargo run -- tokenize --text "The river moved slowly"
cargo run -- tokenize --tokenizer bpe --vocab-size 128 --text "The river moved slowly"
```

## Train

```bash
cargo run --release -- train --data data/corpus.txt --out checkpoints/model.ckpt --epochs 30
```

Useful flags:

```text
--tokenizer char|bpe
--vocab-size 256
--batch-size 8
--seq-len 32
--lr 0.0003
--d-model 64
--n-heads 4
--n-layers 2
--d-ff 256
--seed 42
```

Training writes a binary checkpoint that stores the model config, tokenizer, and weights.

## Generate

```bash
cargo run --release -- generate --ckpt checkpoints/model.ckpt --prompt "The river" --max-tokens 80 --temperature 0.9 --top-k 20
```

## Inspect a checkpoint

```bash
cargo run -- info --ckpt checkpoints/model.ckpt
```

## Tests

```bash
cargo test
```

Covered checks include tensor kernels, tokenizer round-trips, and a tiny forward/backward pass that must produce a finite loss and non-zero gradients.

## What is implemented from scratch

| Piece | Location |
| --- | --- |
| PRNG and sampling | `src/rng.rs`, `src/infer.rs` |
| Tensor storage, matmul, softmax, GELU, LayerNorm | `src/tensor.rs` |
| Autodiff tape | `src/autograd.rs` |
| Character tokenizer and BPE | `src/tokenizer.rs` |
| Scaled dot-product causal attention | `src/attention.rs` |
| Transformer blocks and tied LM head | `src/model.rs` |
| Adam optimizer | `src/optim.rs` |
| Cross-entropy training | `src/train.rs` |

## Notes

- This is an educational CPU implementation. The kernels are readable rather than heavily optimized.
- The included corpus is intentionally small so a first training run finishes quickly.
- Loss should fall on `data/corpus.txt`; generated text will stay close to that corpus because the model is tiny.
- Increase `--d-model`, `--n-layers`, and corpus size when you want a stronger model.

## Contact Information

- Gmail: k0913613@gmail.com
- Telegram: https://t.me/az_tekDev
