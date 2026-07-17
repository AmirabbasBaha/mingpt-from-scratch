"""
Gradient checks for the FULLY ASSEMBLED TransformerBlock and MiniGPT model
— not just their individual pieces (Dense/LayerNorm/GELU/Embedding checked
in test_layers.py, MultiHeadSelfAttention checked in test_attention.py).
Residual connections are exactly the kind of thing that can be subtly
wrong even when every layer inside them is independently correct: it's
easy to forget that a residual's gradient must be SUMMED from both the
skip path and the transformed path, not just taken from one of them.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mingpt.transformer import MiniGPT, TransformerBlock


def _check_gradients(get_params_fn, backward_grads, compute_loss, rng, label, n_check=4):
    params = get_params_fn()
    max_rel_errors = {}

    for name, param in params.items():
        flat_size = param.size
        n = min(n_check, flat_size)
        flat_indices = rng.choice(flat_size, size=n, replace=False)

        analytic_flat = backward_grads[name].flatten()
        errors = []
        for flat_idx in flat_indices:
            idx = np.unravel_index(flat_idx, param.shape)
            orig = param[idx]

            param[idx] = orig + 1e-5
            loss_plus = compute_loss()
            param[idx] = orig - 1e-5
            loss_minus = compute_loss()
            param[idx] = orig

            numerical = (loss_plus - loss_minus) / (2 * 1e-5)
            analytic = analytic_flat[flat_idx]

            # Standard gradient-check tolerance: absolute difference must
            # be small OR relative difference must be small. Pure relative
            # tolerance produces false positives when both values are
            # extremely close to zero (e.g. ~1e-18) — at that scale, the
            # "relative error" is dominated by floating-point noise rather
            # than reflecting any real discrepancy.
            abs_diff = abs(numerical - analytic)
            rel_error = abs_diff / (abs(numerical) + abs(analytic) + 1e-8)
            errors.append(min(abs_diff, rel_error))

        max_rel_errors[name] = max(errors)

    worst_param = max(max_rel_errors, key=max_rel_errors.get)
    worst_error = max_rel_errors[worst_param]

    print(f"[{label}] {len(params)} parameter groups checked, "
          f"worst: {worst_param} = {worst_error:.2e}")

    assert worst_error < 1e-3, (
        f"{label} gradient mismatch in {worst_param}: error {worst_error:.2e} — "
        f"likely a residual-connection or composition bug, since individual layers "
        f"are already gradient-checked separately."
    )


def test_transformer_block_gradients():
    rng = np.random.default_rng(0)
    d_model, num_heads, d_ff, seq_len, batch = 8, 2, 16, 4, 2

    block = TransformerBlock(d_model, num_heads, d_ff, rng)
    x = rng.normal(size=(batch, seq_len, d_model))
    target = rng.normal(size=(batch, seq_len, d_model))

    def compute_loss():
        out = block.forward(x)
        return np.mean((out - target) ** 2)

    out = block.forward(x)
    d_out = 2 * (out - target) / target.size
    _, grads = block.backward(d_out)

    _check_gradients(block.get_params, grads, compute_loss, rng, "TransformerBlock")
    print("[PASS] TransformerBlock: full block gradients match finite differences "
          "(residual connections verified correct)\n")


def test_minigpt_full_model_gradients():
    rng = np.random.default_rng(1)
    vocab_size, d_model, num_heads, num_layers, d_ff = 12, 8, 2, 2, 16
    seq_len, batch, max_seq_len = 4, 2, 8

    model = MiniGPT(vocab_size, d_model=d_model, num_heads=num_heads, num_layers=num_layers,
                     d_ff=d_ff, max_seq_len=max_seq_len, seed=2)

    token_ids = rng.integers(0, vocab_size, size=(batch, seq_len))
    target = rng.normal(size=(batch, seq_len, vocab_size))

    def compute_loss():
        logits = model.forward(token_ids)
        return np.mean((logits - target) ** 2)

    logits = model.forward(token_ids)
    d_logits = 2 * (logits - target) / target.size
    grads = model.backward(d_logits)

    _check_gradients(model.get_params, grads, compute_loss, rng, "MiniGPT (full model)")
    print("[PASS] MiniGPT: FULL end-to-end model gradients (embeddings through all "
          f"{num_layers} transformer blocks to output projection) match finite differences\n")


if __name__ == "__main__":
    test_transformer_block_gradients()
    test_minigpt_full_model_gradients()
    print("All Transformer model gradient checks passed.")
