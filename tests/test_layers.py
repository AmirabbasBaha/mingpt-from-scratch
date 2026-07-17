"""
Finite-difference gradient checks for every layer in layers.py.
LayerNorm's backward pass in particular is a classic source of subtle
bugs (it's a function of the mean AND variance, both of which depend on
every element of the input) — checked carefully here before anything is
built on top of it.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mingpt.layers import Dense, Embedding, GELU, LayerNorm


def _numerical_grad(loss_fn, array, eps=1e-5, n_check=8, rng=None):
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


def _assert_matches(analytic, numerical, label):
    for idx, num_val in numerical.items():
        ana_val = analytic[idx]
        rel_err = abs(num_val - ana_val) / (abs(num_val) + abs(ana_val) + 1e-8)
        assert rel_err < 1e-3, f"{label}{idx}: analytic={ana_val}, numerical={num_val}"


def test_dense_gradients_3d_input():
    rng = np.random.default_rng(1)
    layer = Dense(6, 4, rng)
    x = rng.normal(size=(2, 5, 6))
    target = rng.normal(size=(2, 5, 4))

    def loss_fn():
        out = layer.forward(x)
        return np.mean((out - target) ** 2)

    out = layer.forward(x)
    d_out = 2 * (out - target) / target.size
    dx, analytic = layer.backward(d_out)

    for name, param in layer.params().items():
        numerical = _numerical_grad(loss_fn, param, rng=rng)
        _assert_matches(analytic[name], numerical, f"Dense.{name}")

    numerical_x = _numerical_grad(loss_fn, x, rng=rng)
    _assert_matches(dx, numerical_x, "Dense dx")
    print("[PASS] Dense gradients (3D input) match finite differences")


def test_layernorm_gradients():
    rng = np.random.default_rng(2)
    dim = 8
    layer = LayerNorm(dim)
    x = rng.normal(size=(2, 5, dim)) * 3 + 1
    target = rng.normal(size=(2, 5, dim))

    def loss_fn():
        out = layer.forward(x)
        return np.mean((out - target) ** 2)

    out = layer.forward(x)
    d_out = 2 * (out - target) / target.size
    dx, analytic = layer.backward(d_out)

    for name, param in layer.params().items():
        numerical = _numerical_grad(loss_fn, param, rng=rng)
        _assert_matches(analytic[name], numerical, f"LayerNorm.{name}")

    numerical_x = _numerical_grad(loss_fn, x, rng=rng, n_check=10)
    _assert_matches(dx, numerical_x, "LayerNorm dx")
    print("[PASS] LayerNorm gradients (params AND input) match finite differences")


def test_layernorm_actually_normalizes():
    rng = np.random.default_rng(3)
    layer = LayerNorm(dim=16)
    x = rng.normal(loc=5.0, scale=10.0, size=(3, 4, 16))
    out = layer.forward(x)

    out_mean = out.mean(axis=-1)
    out_var = out.var(axis=-1)
    assert np.allclose(out_mean, 0, atol=1e-6), f"Expected ~0 mean, got {out_mean}"
    assert np.allclose(out_var, 1, atol=1e-3), f"Expected ~unit variance, got {out_var}"
    print("[PASS] LayerNorm actually normalizes to zero mean / unit variance per token")


def test_gelu_gradients():
    rng = np.random.default_rng(4)
    layer = GELU()
    x = rng.normal(size=(3, 5))
    target = rng.normal(size=(3, 5))

    def loss_fn():
        out = layer.forward(x)
        return np.mean((out - target) ** 2)

    out = layer.forward(x)
    d_out = 2 * (out - target) / target.size
    dx = layer.backward(d_out)

    numerical = _numerical_grad(loss_fn, x, rng=rng)
    _assert_matches(dx, numerical, "GELU dx")
    print("[PASS] GELU gradient matches finite differences")


def test_embedding_gradient_and_accumulation():
    rng = np.random.default_rng(5)
    vocab_size, dim = 10, 4
    layer = Embedding(vocab_size, dim, rng)

    indices = np.array([[3, 1, 3, 2]])
    target = rng.normal(size=(1, 4, dim))

    def loss_fn():
        out = layer.forward(indices)
        return np.mean((out - target) ** 2)

    out = layer.forward(indices)
    d_out = 2 * (out - target) / target.size
    analytic = layer.backward(d_out)

    numerical = _numerical_grad(loss_fn, layer.weight, rng=rng, n_check=20)
    _assert_matches(analytic["weight"], numerical, "Embedding.weight")

    expected_row3_grad = d_out[0, 0] + d_out[0, 2]
    assert np.allclose(analytic["weight"][3], expected_row3_grad), (
        "Embedding gradient for a repeated index should accumulate across "
        "all its occurrences, not just reflect the last one"
    )
    print("[PASS] Embedding gradient matches finite differences AND correctly "
          "accumulates for repeated indices")


if __name__ == "__main__":
    test_dense_gradients_3d_input()
    test_layernorm_gradients()
    test_layernorm_actually_normalizes()
    test_gelu_gradients()
    test_embedding_gradient_and_accumulation()
    print("\nAll layer gradient checks passed.")
