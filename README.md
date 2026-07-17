# mingpt — A From-Scratch Transformer (NumPy Only)

A GPT-style decoder-only Transformer where **every component is
implemented in raw NumPy** — multi-head causal self-attention, LayerNorm,
GELU, embeddings, backprop, and Adam — with no PyTorch/JAX/TensorFlow.
Fourth project in a from-scratch series (after CNN diffusion and DCGAN
projects), moving into NLP: this is the architecture behind every modern
LLM, built and validated at a scale that trains in minutes on CPU.

## Results

```
step     0/1500  train_loss=3.9390 (ppl=51.37)  val_loss=3.5526 (ppl=34.90)
step   500/1500  train_loss=0.4316 (ppl=1.54)   val_loss=0.4406 (ppl=1.55)
step  1500/1500  train_loss=0.2634 (ppl=1.30)   val_loss=0.2748 (ppl=1.32)
```

![loss curve](examples/run/loss_curve.png)

Train/val loss track closely throughout — no overfitting gap, despite the
model easily having enough capacity to memorize this small a corpus.

**Generated text** (prompted with `"the cat"`, temperature 0.8):
> the cat greeted the ball. the robot loved an old book so quietly that the
> wizard greeted her best friend. the wizard ignored the tiny house. my
> friend greeted a golden key. the cat watched an old book...

The model learned correct spelling, spacing, punctuation, and the corpus's
subject-verb-object grammar entirely from character-level next-token
prediction — no tokenizer vocabulary, no rules, no pretrained anything.

## Why a synthetic corpus

Training data here is generated offline by a template grammar
(`src/mingpt/data.py:generate_corpus`) rather than downloaded or
reproduced from a copyrighted source — this keeps the project fully
self-contained/reproducible and sidesteps any question of training on text
that isn't freely reusable. It also has a practical benefit: the corpus's
grammar is known exactly, so "did the model actually learn the structure"
is directly checkable by reading the generated output, rather than needing
a held-out benchmark.

## The hard part: attention, validated three ways

Softmax's backward pass is a full Jacobian (not elementwise, unlike ReLU/
GELU/Sigmoid), and causal masking, multi-head splitting, and the
three-way gradient merge back into the input (since `x` feeds Q, K, AND V)
are exactly where an off-by-one or transposed axis hides. This is checked
three separate ways, not just one:

1. **Gradient check** (`tests/test_attention.py`) — every projection's
   weights and the input gradient, against finite differences.
2. **Causality check** — not a gradient check at all: literally modifies
   the *last* token in an input sequence and asserts every *earlier*
   position's output is bit-for-bit unchanged. A subtly wrong mask could
   still produce internally-consistent gradients for whatever (wrong)
   forward pass it defines; this test catches that class of bug directly
   by checking the actual behavioral property the mask exists to
   guarantee.
3. **Full-model gradient check** (`tests/test_transformer.py`) — the fully
   assembled multi-layer Transformer, catching residual-connection and
   composition bugs that per-layer checks can't see (a residual's gradient
   must be *summed* from both the skip path and the transformed path — an
   easy thing to get wrong even when every layer inside is correct).

## Architecture

```
tokens (batch, seq_len)
  --> TokenEmbedding + PositionEmbedding
  --> [ x = x + Attention(LayerNorm(x))
        x = x + FFN(LayerNorm(x))        ]  x num_layers   (pre-norm, GPT-2 style)
  --> LayerNorm
  --> output projection --> vocab logits

Attention: multi-head causal self-attention
  Q,K,V = Dense(x) each, split into num_heads
  scores = Q @ K^T / sqrt(d_head) + causal_mask   (upper triangle = -inf)
  attn = softmax(scores)
  out = concat_heads(attn @ V) @ W_o

FFN: Dense(d_model -> d_ff) -> GELU -> Dense(d_ff -> d_model)
```

Default config: `d_model=64, num_heads=4, num_layers=3, d_ff=256,
max_seq_len=64` — small enough to train in a few minutes on CPU while
still being a real, multi-layer, multi-head Transformer, not a toy
single-head stand-in.

## Engineering practices (consistent with the rest of this project series)

- **Config-driven runs**, **checkpointing with full Adam state persisted
  from day one** (a real bug in an earlier project in this series — losing
  optimizer momentum on resume — is why this project saves it correctly
  from the start, verified by a resume-equivalence test rather than
  assumed), **structured logging**, and a **CLI** (`mingpt train / generate
  / plot`) installable via `pyproject.toml`.
- **17 tests**: gradient checks (every layer, attention specifically, the
  full assembled block, and the full multi-layer model), a causality
  correctness test, loss sanity checks against hand-computable values,
  and full pipeline integration tests including checkpoint round-trip and
  resume-equivalence.
- **CI** (`.github/workflows/tests.yml`) across Python 3.10-3.12.

## Usage

```bash
pip install -e ".[dev]"
pytest tests/ -v                      # or: python tests/run_all.py

mingpt train --config configs/default.yaml
mingpt train --config configs/default.yaml --resume runs/default/latest.npz --epochs 3000

mingpt generate --checkpoint runs/default/latest.npz --prompt "the wizard" \
    --max-new-tokens 300 --temperature 0.8

mingpt plot --checkpoint runs/default/latest.npz --output loss_curve.png
```

Lower `--temperature` (e.g. 0.3) for more deterministic, repetitive output
that leans hard on the most common patterns; higher (e.g. 1.0+) for more
varied but less grammatical output — both are worth trying to get a feel
for what temperature actually controls.

## Project structure

```
mingpt-from-scratch/
├── pyproject.toml
├── configs/default.yaml
├── src/mingpt/
│   ├── layers.py          # Dense, LayerNorm, GELU, Embedding, Adam
│   ├── attention.py         # multi-head causal self-attention + causal_mask + softmax
│   ├── transformer.py         # TransformerBlock (pre-norm residual) + full MiniGPT
│   ├── losses.py                # combined softmax + cross-entropy, perplexity
│   ├── data.py                    # synthetic corpus generator + char tokenizer + batching
│   ├── config.py                    # YAML-backed dataclass config
│   ├── training.py                    # train loop, checkpointing (full Adam state), logging
│   ├── generate.py                      # autoregressive sampling (temperature, top-k)
│   ├── plotting.py                        # loss curve plotting
│   └── cli.py                               # train/generate/plot subcommands
├── tests/
│   ├── test_layers.py           # Dense, LayerNorm (+ "actually normalizes" check), GELU, Embedding
│   ├── test_attention.py          # gradient checks + causality correctness test
│   ├── test_transformer.py          # full block + full multi-layer model gradient checks
│   ├── test_losses.py                 # CE gradient check + hand-computable sanity checks
│   ├── test_integration.py              # full pipeline + resume-equivalence + generation sanity
│   └── run_all.py                         # zero-dependency test runner
├── .github/workflows/tests.yml
└── examples/                                # this README's generated outputs
```

## Known limitations

- **Character-level, not subword/BPE tokenization** — real LLMs use
  subword tokenizers (BPE, SentencePiece); character-level is simpler to
  implement correctly from scratch and is standard for small
  from-scratch/educational Transformers, but wouldn't scale efficiently to
  a large vocabulary or long documents.
- **No weight tying** between the token embedding and output projection
  (a common real-world parameter-saving trick) — kept separate here to
  reduce implementation risk; a natural extension.
- **Small corpus, small model, CPU-only** — same constraint as the rest of
  this series, for the same reason (pure NumPy, no GPU). The architecture
  itself doesn't have a ceiling baked in; scaling it up is a matter of
  more compute, not different code.

## License

MIT
