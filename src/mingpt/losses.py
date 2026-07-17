"""
Softmax cross-entropy loss for next-token prediction, combined into one
function (as is standard practice) because the combined gradient
simplifies beautifully to (softmax(logits) - one_hot(target)) — computing
softmax and cross-entropy separately and backpropagating through each in
turn would be equivalent but numerically worse and more code.
"""

import numpy as np


def softmax_cross_entropy(logits: np.ndarray, targets: np.ndarray):
    """
    Args:
        logits: (batch, seq_len, vocab_size) raw scores.
        targets: (batch, seq_len) integer token ids (the correct next
            token at each position).

    Returns:
        (loss, d_logits) — d_logits is dL/d(logits), ready to backprop
        directly into the model.
    """
    batch, seq_len, vocab_size = logits.shape

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - log_sum_exp

    batch_idx = np.arange(batch)[:, None]
    seq_idx = np.arange(seq_len)[None, :]
    target_log_probs = log_probs[batch_idx, seq_idx, targets]

    loss = -np.mean(target_log_probs)

    probs = np.exp(log_probs)
    d_logits = probs.copy()
    d_logits[batch_idx, seq_idx, targets] -= 1.0
    d_logits /= (batch * seq_len)

    return float(loss), d_logits


def perplexity(loss: float) -> float:
    """Perplexity = exp(cross-entropy loss) — the standard language-model
    metric; lower is better, 1.0 is a perfect model, vocab_size is what a
    uniform-random model would score."""
    return float(np.exp(loss))
