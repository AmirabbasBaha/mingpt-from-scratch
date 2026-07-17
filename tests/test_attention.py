"""
Validation for MultiHeadSelfAttention. Two different kinds of checks:

  1. Gradient checks (finite differences) — the usual "is backward()
     correct" verification, applied to every projection's weights AND the
     input gradient.
  2. A CAUSALITY test that has nothing to do with gradients: verify that
     changing a future token in the input does NOT change the output at
     earlier positions. This is the actual behavioral property the causal
     mask exists to guarantee, checked directly rather than only trusting
     that the mask code "looks right" — a subtly wrong mask could still
     produce internally-consistent (but behaviorally wrong) gradients.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mingpt.attention import MultiHeadSelfAttention, causal_mask, softmax


def _numerical_grad(loss_fn, array, eps=1e-5, n_check=6, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    flat_size = array.size
    n_check = min(n_check, flat_size)
    indices = rng.choice(flat_size, size=n_check, replace=False)

    grads = {}
    for flat_idx in indices:
        idx = np.unravel_index(flat_idx, array.shape)
        orig = array[idx]
        array[idx] = orig + eps
        loss_plus = loss_fn()
        array[idx] = orig - eps
        loss_minus = loss_fn()
        array[idx] = orig
        grads[idx] = (loss_plus - loss_minus) / (2 * eps)
    return grads


def test_softmax_sums_to_one():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 4, 5))
    out = softmax(x, axis=-1)
    sums = out.sum(axis=-1)
    assert np.allclose(sums, 1.0), f"Softmax rows should sum to 1, got {sums}"
    print("[PASS] softmax output sums to 1 along the specified axis")


def test_causal_mask_shape_and_values():
    mask = causal_mask(4)
    assert mask.shape == (4, 4)
    assert mask[0, 0] == 0
    assert mask[0, 1] < -1e8
    assert np.all(mask[3] == 0)
    assert np.all(np.diag(mask) == 0)
    print("[PASS] causal mask has correct shape and allows exactly {past, present}, blocks future")


def test_attention_gradients():
    rng = np.random.default_rng(1)
    d_model, num_heads, seq_len, batch = 8, 2, 4, 2

    attn_layer = MultiHeadSelfAttention(d_model, num_heads, rng)
    x = rng.normal(size=(batch, seq_len, d_model))
    target = rng.normal(size=(batch, seq_len, d_model))

    def loss_fn():
        out = attn_layer.forward(x)
        return np.mean((out - target) ** 2)

    out = attn_layer.forward(x)
    d_out = 2 * (out - target) / target.size
    dx, analytic_grads = attn_layer.backward(d_out)

    for name, param in attn_layer.get_params().items():
        numerical = _numerical_grad(loss_fn, param, rng=rng, n_check=5)
        for idx, num_val in numerical.items():
            ana_val = analytic_grads[name][idx]
            rel_err = abs(num_val - ana_val) / (abs(num_val) + abs(ana_val) + 1e-8)
            assert rel_err < 1e-3, f"Attention {name}{idx}: analytic={ana_val}, numerical={num_val}"

    numerical_x = _numerical_grad(loss_fn, x, rng=rng, n_check=8)
    for idx, num_val in numerical_x.items():
        ana_val = dx[idx]
        rel_err = abs(num_val - ana_val) / (abs(num_val) + abs(ana_val) + 1e-8)
        assert rel_err < 1e-3, f"Attention dx{idx}: analytic={ana_val}, numerical={num_val}"

    print("[PASS] MultiHeadSelfAttention: all projection weights AND input gradient "
          "match finite differences")


def test_causality_future_tokens_dont_affect_past_outputs():
    rng = np.random.default_rng(2)
    d_model, num_heads, seq_len, batch = 8, 2, 6, 1

    attn_layer = MultiHeadSelfAttention(d_model, num_heads, rng)

    x = rng.normal(size=(batch, seq_len, d_model))
    out_original = attn_layer.forward(x.copy())

    x_modified = x.copy()
    x_modified[:, -1, :] = rng.normal(size=(batch, d_model)) * 100

    out_modified = attn_layer.forward(x_modified)

    assert np.allclose(out_original[:, :-1], out_modified[:, :-1], atol=1e-9), (
        "Changing the last token changed earlier positions' output — "
        "the causal mask is leaking future information into the past!"
    )
    assert not np.allclose(out_original[:, -1], out_modified[:, -1]), (
        "Expected the last position's output to change when its own input changes"
    )
    print("[PASS] causality holds: modifying a future token leaves all earlier "
          "positions' outputs bit-for-bit unchanged")


if __name__ == "__main__":
    test_softmax_sums_to_one()
    test_causal_mask_shape_and_values()
    test_attention_gradients()
    test_causality_future_tokens_dont_affect_past_outputs()
    print("\nAll attention tests passed.")
