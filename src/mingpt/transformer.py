"""
Assembles the validated layers (Dense, LayerNorm, GELU, Embedding,
MultiHeadSelfAttention) into a GPT-style decoder-only Transformer.

Each block uses pre-norm residual connections (the GPT-2 convention,
generally trains more stably than the original Transformer paper's
post-norm):

    x = x + Attention(LayerNorm(x))
    x = x + FFN(LayerNorm(x))

Full model:

    tokens -> TokenEmbedding + PositionEmbedding
           -> [TransformerBlock] x num_layers
           -> LayerNorm
           -> output projection -> vocab logits
"""

import numpy as np

from .attention import MultiHeadSelfAttention
from .layers import Dense, Embedding, GELU, LayerNorm


class TransformerBlock:
    def __init__(self, d_model, num_heads, d_ff, rng):
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rng)

        self.ln2 = LayerNorm(d_model)
        self.ff1 = Dense(d_model, d_ff, rng)
        self.gelu = GELU()
        self.ff2 = Dense(d_ff, d_model, rng)

    def get_params(self):
        params = {}
        for pname, val in self.ln1.params().items():
            params[f"ln1.{pname}"] = val
        for pname, val in self.attn.get_params().items():
            params[f"attn.{pname}"] = val
        for pname, val in self.ln2.params().items():
            params[f"ln2.{pname}"] = val
        for pname, val in self.ff1.params().items():
            params[f"ff1.{pname}"] = val
        for pname, val in self.ff2.params().items():
            params[f"ff2.{pname}"] = val
        return params

    def set_params(self, params):
        self.ln1.set_params({p: params[f"ln1.{p}"] for p in self.ln1.params()})
        self.attn.set_params({p[len("attn."):]: v for p, v in params.items() if p.startswith("attn.")})
        self.ln2.set_params({p: params[f"ln2.{p}"] for p in self.ln2.params()})
        self.ff1.set_params({p: params[f"ff1.{p}"] for p in self.ff1.params()})
        self.ff2.set_params({p: params[f"ff2.{p}"] for p in self.ff2.params()})

    def forward(self, x):
        attn_in = self.ln1.forward(x)
        attn_out = self.attn.forward(attn_in)
        x = x + attn_out  # residual 1

        ff_in = self.ln2.forward(x)
        h = self.ff1.forward(ff_in)
        h = self.gelu.forward(h)
        ff_out = self.ff2.forward(h)
        x = x + ff_out  # residual 2

        return x

    def backward(self, d_out):
        grads = {}

        # Residual 2: gradient splits equally into the FFN branch and the
        # skip connection (addition rule).
        d_ff_out = d_out
        d_skip2 = d_out

        d_h, g = self.ff2.backward(d_ff_out)
        grads["ff2.W"], grads["ff2.b"] = g["W"], g["b"]
        d_h = self.gelu.backward(d_h)
        d_ff_in, g = self.ff1.backward(d_h)
        grads["ff1.W"], grads["ff1.b"] = g["W"], g["b"]
        d_x_from_ff, g = self.ln2.backward(d_ff_in)
        grads["ln2.gamma"], grads["ln2.beta"] = g["gamma"], g["beta"]

        d_x_after_attn = d_x_from_ff + d_skip2

        # Residual 1: same rule.
        d_attn_out = d_x_after_attn
        d_skip1 = d_x_after_attn

        d_attn_in, attn_grads = self.attn.backward(d_attn_out)
        for k, v in attn_grads.items():
            grads[f"attn.{k}"] = v
        d_x_from_attn, g = self.ln1.backward(d_attn_in)
        grads["ln1.gamma"], grads["ln1.beta"] = g["gamma"], g["beta"]

        dx = d_x_from_attn + d_skip1

        return dx, grads


class MiniGPT:
    def __init__(self, vocab_size, d_model=64, num_heads=4, num_layers=3,
                 d_ff=256, max_seq_len=64, seed=0):
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.token_emb = Embedding(vocab_size, d_model, rng)
        self.pos_emb = Embedding(max_seq_len, d_model, rng)

        self.blocks = [TransformerBlock(d_model, num_heads, d_ff, rng) for _ in range(num_layers)]

        self.ln_final = LayerNorm(d_model)
        self.output_proj = Dense(d_model, vocab_size, rng)

        self._cache = None

    def get_params(self):
        params = {}
        params["token_emb.weight"] = self.token_emb.weight
        params["pos_emb.weight"] = self.pos_emb.weight
        for i, block in enumerate(self.blocks):
            for pname, val in block.get_params().items():
                params[f"block{i}.{pname}"] = val
        for pname, val in self.ln_final.params().items():
            params[f"ln_final.{pname}"] = val
        for pname, val in self.output_proj.params().items():
            params[f"output_proj.{pname}"] = val
        return params

    def set_params(self, params):
        self.token_emb.set_params({"weight": params["token_emb.weight"]})
        self.pos_emb.set_params({"weight": params["pos_emb.weight"]})
        for i, block in enumerate(self.blocks):
            prefix = f"block{i}."
            block_params = {k[len(prefix):]: v for k, v in params.items() if k.startswith(prefix)}
            block.set_params(block_params)
        self.ln_final.set_params({p: params[f"ln_final.{p}"] for p in self.ln_final.params()})
        self.output_proj.set_params({p: params[f"output_proj.{p}"] for p in self.output_proj.params()})

    def forward(self, token_ids):
        """
        Args:
            token_ids: (batch, seq_len) integer array.

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        batch, seq_len = token_ids.shape
        assert seq_len <= self.max_seq_len, (
            f"sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}"
        )

        tok_emb = self.token_emb.forward(token_ids)
        positions = np.arange(seq_len)[None, :].repeat(batch, axis=0)
        pos_emb = self.pos_emb.forward(positions)

        x = tok_emb + pos_emb

        for block in self.blocks:
            x = block.forward(x)

        x = self.ln_final.forward(x)
        logits = self.output_proj.forward(x)

        self._cache = (batch, seq_len)
        return logits

    def backward(self, d_logits):
        grads = {}
        batch, seq_len = self._cache

        d_x, g = self.output_proj.backward(d_logits)
        grads["output_proj.W"], grads["output_proj.b"] = g["W"], g["b"]

        d_x, g = self.ln_final.backward(d_x)
        grads["ln_final.gamma"], grads["ln_final.beta"] = g["gamma"], g["beta"]

        for i in reversed(range(len(self.blocks))):
            d_x, block_grads = self.blocks[i].backward(d_x)
            for k, v in block_grads.items():
                grads[f"block{i}.{k}"] = v

        # d_x splits (unchanged) into both the token and positional
        # embedding paths, since x = tok_emb + pos_emb (addition rule).
        tok_grads = self.token_emb.backward(d_x)
        grads["token_emb.weight"] = tok_grads["weight"]
        pos_grads = self.pos_emb.backward(d_x)
        grads["pos_emb.weight"] = pos_grads["weight"]

        return grads
