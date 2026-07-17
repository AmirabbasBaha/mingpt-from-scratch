import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mingpt.losses import perplexity, softmax_cross_entropy


def test_cross_entropy_gradient():
    rng = np.random.default_rng(0)
    batch, seq_len, vocab_size = 2, 3, 6
    logits = rng.normal(size=(batch, seq_len, vocab_size))
    targets = rng.integers(0, vocab_size, size=(batch, seq_len))

    def loss_fn():
        loss, _ = softmax_cross_entropy(logits, targets)
        return loss

    _, d_logits = softmax_cross_entropy(logits, targets)

    n_check = 10
    flat_size = logits.size
    indices = rng.choice(flat_size, size=n_check, replace=False)
    for flat_idx in indices:
        idx = np.unravel_index(flat_idx, logits.shape)
        orig = logits[idx]

        logits[idx] = orig + 1e-5
        loss_plus = loss_fn()
        logits[idx] = orig - 1e-5
        loss_minus = loss_fn()
        logits[idx] = orig

        numerical = (loss_plus - loss_minus) / (2e-5)
        analytic = d_logits[idx]
        rel_err = abs(numerical - analytic) / (abs(numerical) + abs(analytic) + 1e-8)
        assert rel_err < 1e-3, f"CE grad {idx}: analytic={analytic}, numerical={numerical}"

    print("[PASS] softmax_cross_entropy gradient matches finite differences")


def test_uniform_logits_give_log_vocab_size_loss():
    vocab_size = 10
    logits = np.zeros((1, 1, vocab_size))
    targets = np.array([[3]])

    loss, _ = softmax_cross_entropy(logits, targets)
    expected = np.log(vocab_size)
    assert np.isclose(loss, expected, atol=1e-6), f"Expected {expected}, got {loss}"
    print(f"[PASS] uniform logits give loss = log(vocab_size) = {expected:.4f}")


def test_confident_correct_prediction_gives_near_zero_loss():
    vocab_size = 5
    logits = np.full((1, 1, vocab_size), -100.0)
    logits[0, 0, 2] = 100.0
    targets = np.array([[2]])

    loss, _ = softmax_cross_entropy(logits, targets)
    assert loss < 1e-6, f"Expected near-zero loss, got {loss}"
    print(f"[PASS] confident correct prediction gives near-zero loss ({loss:.2e})")


def test_perplexity_matches_known_values():
    assert np.isclose(perplexity(0.0), 1.0)
    assert np.isclose(perplexity(np.log(10)), 10.0)
    print("[PASS] perplexity() matches hand-computed values")


if __name__ == "__main__":
    test_cross_entropy_gradient()
    test_uniform_logits_give_log_vocab_size_loss()
    test_confident_correct_prediction_gives_near_zero_loss()
    test_perplexity_matches_known_values()
    print("\nAll loss tests passed.")
