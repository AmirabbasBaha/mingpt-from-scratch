"""
Neural network building blocks, hand-derived forward/backward, no
autograd. Dense and Adam follow the same pattern used in the earlier
from-scratch diffusion/GAN projects in this series. LayerNorm, GELU, and
Embedding are new here — needed specifically for a Transformer.

Every layer's gradient correctness is verified in tests/test_layers.py.
"""

import numpy as np


def he_init(shape, fan_in, rng):
    std = np.sqrt(2.0 / fan_in)
    return rng.normal(0, std, size=shape)


def xavier_init(shape, fan_in, fan_out, rng):
    std = np.sqrt(2.0 / (fan_in + fan_out))
    return rng.normal(0, std, size=shape)


class Dense:
    """y = x @ W + b, for (..., in_dim) input (works on any leading batch
    shape, not just (batch, in_dim) — needed since Transformer activations
    are (batch, seq, dim))."""

    def __init__(self, in_dim, out_dim, rng, init="xavier"):
        if init == "xavier":
            self.W = xavier_init((in_dim, out_dim), in_dim, out_dim, rng)
        else:
            self.W = he_init((in_dim, out_dim), in_dim, rng)
        self.b = np.zeros(out_dim)
        self._x = None

    def forward(self, x):
        self._x = x
        return x @ self.W + self.b

    def backward(self, d_out):
        x_flat = self._x.reshape(-1, self._x.shape[-1])
        d_out_flat = d_out.reshape(-1, d_out.shape[-1])

        dW = x_flat.T @ d_out_flat
        db = d_out_flat.sum(axis=0)
        dx = d_out @ self.W.T
        return dx, {"W": dW, "b": db}

    def params(self):
        return {"W": self.W, "b": self.b}

    def set_params(self, params):
        self.W = params["W"]
        self.b = params["b"]


class LayerNorm:
    """
    Layer normalization over the last axis: normalizes each token's
    d_model-dim vector to zero mean/unit variance, then applies a learned
    per-feature scale (gamma) and shift (beta).

        mu = mean(x, axis=-1)
        var = var(x, axis=-1)
        x_hat = (x - mu) / sqrt(var + eps)
        out = gamma * x_hat + beta

    This is THE normalization used throughout Transformers (as opposed to
    BatchNorm, which normalizes across the batch dimension instead — not
    suitable here since sequence length/batch composition varies and
    LayerNorm's per-token independence is exactly what a Transformer wants).
    """

    def __init__(self, dim, eps=1e-5):
        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)
        self.eps = eps
        self._cache = None

    def forward(self, x):
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        std_inv = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - mu) * std_inv

        out = self.gamma * x_hat + self.beta
        self._cache = (x_hat, std_inv)
        return out

    def backward(self, d_out):
        x_hat, std_inv = self._cache
        d = x_hat.shape[-1]

        d_gamma = np.sum(d_out * x_hat, axis=tuple(range(d_out.ndim - 1)))
        d_beta = np.sum(d_out, axis=tuple(range(d_out.ndim - 1)))

        d_x_hat = d_out * self.gamma

        d_x = std_inv / d * (
            d * d_x_hat
            - np.sum(d_x_hat, axis=-1, keepdims=True)
            - x_hat * np.sum(d_x_hat * x_hat, axis=-1, keepdims=True)
        )

        return d_x, {"gamma": d_gamma, "beta": d_beta}

    def params(self):
        return {"gamma": self.gamma, "beta": self.beta}

    def set_params(self, params):
        self.gamma = params["gamma"]
        self.beta = params["beta"]


class GELU:
    """
    Gaussian Error Linear Unit, tanh approximation (same one GPT-2 uses):

        GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

    Used in the feed-forward blocks instead of ReLU — standard Transformer
    choice, smoother than ReLU (no hard zero cutoff).
    """

    _C = np.sqrt(2.0 / np.pi)

    def __init__(self):
        self._cache = None

    def forward(self, x):
        inner = self._C * (x + 0.044715 * x ** 3)
        tanh_inner = np.tanh(inner)
        out = 0.5 * x * (1.0 + tanh_inner)
        self._cache = (x, tanh_inner)
        return out

    def backward(self, d_out):
        x, tanh_inner = self._cache
        sech2 = 1.0 - tanh_inner ** 2
        d_inner_dx = self._C * (1.0 + 3 * 0.044715 * x ** 2)

        d_gelu_dx = 0.5 * (1.0 + tanh_inner) + 0.5 * x * sech2 * d_inner_dx
        return d_out * d_gelu_dx


class Embedding:
    """
    A lookup table: given integer indices, returns the corresponding rows
    of a learned (vocab_size, dim) weight matrix. Backward scatter-adds
    gradients back into the rows that were looked up (accumulating when
    the same index appears more than once — the correct gradient for a
    value read multiple times).
    """

    def __init__(self, vocab_size, dim, rng):
        self.weight = rng.normal(0, 0.02, size=(vocab_size, dim))
        self._indices = None
        self._vocab_size = vocab_size

    def forward(self, indices):
        self._indices = indices
        return self.weight[indices]

    def backward(self, d_out):
        dW = np.zeros_like(self.weight)
        np.add.at(dW, self._indices, d_out)
        return {"weight": dW}

    def params(self):
        return {"weight": self.weight}

    def set_params(self, params):
        self.weight = params["weight"]


class Adam:
    """Adam optimizer over a flat dict of {name: array} parameters."""

    def __init__(self, param_shapes: dict, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in param_shapes.items()}
        self.v = {k: np.zeros_like(v) for k, v in param_shapes.items()}

    def step(self, params: dict, grads: dict):
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (g ** 2)
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
