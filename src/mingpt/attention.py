"""
Multi-head causal self-attention, implemented and backpropagated by hand.
This is the single most error-prone piece of a from-scratch Transformer —
softmax's backward pass is a full Jacobian (not elementwise, unlike ReLU/
GELU/Sigmoid), and the causal mask, head-splitting, and three-way gradient
merge at the input all add extra places to get an index or an axis wrong.
Every intermediate gradient (Q, K, V, the attention weights themselves, and
the final input gradient) is checked separately in tests/test_attention.py.

Forward pass, for a single head (all heads computed in parallel via a
leading heads axis, using einsum):

    Q = X @ Wq,  K = X @ Wk,  V = X @ Wv        (batch, seq, d_head) per head
    scores = Q @ K^T / sqrt(d_head)             (batch, seq, seq)
    scores = scores + causal_mask               (upper triangle set to -inf:
                                                  position i cannot attend to
                                                  position j > i)
    attn = softmax(scores, axis=-1)
    head_out = attn @ V                         (batch, seq, d_head)

    out = concat(head_out for all heads) @ Wo + bo
"""

import numpy as np

from .layers import Dense


def causal_mask(seq_len: int) -> np.ndarray:
    """
    (seq_len, seq_len) additive mask: 0 where position i may attend to
    position j (j <= i), -inf where it may not (j > i, i.e. the future).
    Added to raw attention scores before softmax — softmax(-inf) = 0,
    so future positions get exactly zero attention weight.
    """
    mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9
    return mask


def softmax(x: np.ndarray, axis=-1) -> np.ndarray:
    """Numerically stable softmax (subtract max before exponentiating)."""
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class MultiHeadSelfAttention:
    def __init__(self, d_model: int, num_heads: int, rng):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q_proj = Dense(d_model, d_model, rng)
        self.k_proj = Dense(d_model, d_model, rng)
        self.v_proj = Dense(d_model, d_model, rng)
        self.out_proj = Dense(d_model, d_model, rng)

        self._named_layers = {
            "q_proj": self.q_proj, "k_proj": self.k_proj,
            "v_proj": self.v_proj, "out_proj": self.out_proj,
        }
        self._cache = None

    def get_params(self):
        params = {}
        for name, layer in self._named_layers.items():
            for pname, val in layer.params().items():
                params[f"{name}.{pname}"] = val
        return params

    def set_params(self, params):
        for name, layer in self._named_layers.items():
            layer.set_params({p: params[f"{name}.{p}"] for p in layer.params()})

    def _split_heads(self, x, batch, seq_len):
        return x.reshape(batch, seq_len, self.num_heads, self.d_head).transpose(0, 2, 1, 3)

    def _merge_heads(self, x, batch, seq_len):
        return x.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.d_model)

    def forward(self, x):
        batch, seq_len, _ = x.shape

        Q = self._split_heads(self.q_proj.forward(x), batch, seq_len)
        K = self._split_heads(self.k_proj.forward(x), batch, seq_len)
        V = self._split_heads(self.v_proj.forward(x), batch, seq_len)

        scale = 1.0 / np.sqrt(self.d_head)
        scores = np.einsum("bhid,bhjd->bhij", Q, K) * scale
        mask = causal_mask(seq_len)
        scores = scores + mask[None, None, :, :]

        attn = softmax(scores, axis=-1)
        head_out = np.einsum("bhij,bhjd->bhid", attn, V)

        merged = self._merge_heads(head_out, batch, seq_len)
        out = self.out_proj.forward(merged)

        self._cache = (x, Q, K, V, attn, batch, seq_len, scale)
        return out

    def backward(self, d_out):
        x, Q, K, V, attn, batch, seq_len, scale = self._cache
        grads = {}

        d_merged, g = self.out_proj.backward(d_out)
        grads["out_proj.W"], grads["out_proj.b"] = g["W"], g["b"]

        d_head_out = self._split_heads(d_merged, batch, seq_len)

        d_attn = np.einsum("bhid,bhjd->bhij", d_head_out, V)
        dV = np.einsum("bhij,bhid->bhjd", attn, d_head_out)

        sum_term = np.sum(d_attn * attn, axis=-1, keepdims=True)
        d_scores = attn * (d_attn - sum_term)
        d_scores = d_scores * scale

        dQ = np.einsum("bhij,bhjd->bhid", d_scores, K)
        dK = np.einsum("bhij,bhid->bhjd", d_scores, Q)

        dQ_merged = self._merge_heads(dQ, batch, seq_len)
        dK_merged = self._merge_heads(dK, batch, seq_len)
        dV_merged = self._merge_heads(dV, batch, seq_len)

        dx_q, g = self.q_proj.backward(dQ_merged)
        grads["q_proj.W"], grads["q_proj.b"] = g["W"], g["b"]
        dx_k, g = self.k_proj.backward(dK_merged)
        grads["k_proj.W"], grads["k_proj.b"] = g["W"], g["b"]
        dx_v, g = self.v_proj.backward(dV_merged)
        grads["v_proj.W"], grads["v_proj.b"] = g["W"], g["b"]

        dx = dx_q + dx_k + dx_v

        return dx, grads
