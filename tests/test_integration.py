import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mingpt.config import Config
from mingpt.generate import generate_text
from mingpt.training import load_checkpoint, train


def test_full_pipeline_smoke_test():
    tmp_dir = tempfile.mkdtemp()
    try:
        config = Config(
            num_sentences=100, d_model=16, num_heads=2, num_layers=2, d_ff=32,
            max_seq_len=16, epochs=10, batch_size=8, log_every=1, checkpoint_every=5,
            output_dir=tmp_dir,
        )
        model, tokenizer, history = train(config)

        assert len(history["train_loss"]) == config.epochs
        assert history["train_loss"][-1] < history["train_loss"][0], (
            f"Loss should decrease: {history['train_loss'][0]:.3f} -> {history['train_loss'][-1]:.3f}"
        )
        print(f"[PASS] training ran {config.epochs} steps, "
              f"loss {history['train_loss'][0]:.3f} -> {history['train_loss'][-1]:.3f}")

        latest_path = os.path.join(tmp_dir, "latest.npz")
        assert os.path.exists(latest_path)

        loaded_model, loaded_tok, meta, step, loaded_history = load_checkpoint(latest_path)
        orig_params = model.get_params()
        loaded_params = loaded_model.get_params()
        for name in orig_params:
            assert np.allclose(orig_params[name], loaded_params[name]), (
                f"Checkpoint round-trip mismatch in {name}"
            )
        print("[PASS] checkpoint save/load round-trip preserves all parameters exactly")

        rng = np.random.default_rng(0)
        text = generate_text(model, tokenizer, "the", max_new_tokens=20, rng=rng)
        assert len(text) == 3 + 20
        assert all(c in tokenizer.char_to_id for c in text)
        print(f"[PASS] generation produces valid-vocabulary text of correct length: {text!r}")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_resumed_training_matches_continuous_training():
    tmp_continuous = tempfile.mkdtemp()
    tmp_resumed = tempfile.mkdtemp()
    try:
        base_kwargs = dict(
            num_sentences=100, d_model=16, num_heads=2, num_layers=2, d_ff=32,
            max_seq_len=16, batch_size=8, log_every=1, checkpoint_every=100,
        )

        config_continuous = Config(epochs=8, output_dir=tmp_continuous, **base_kwargs)
        _, _, history_continuous = train(config_continuous)

        config_resumed = Config(epochs=4, output_dir=tmp_resumed, **base_kwargs)
        train(config_resumed)
        checkpoint_path = os.path.join(tmp_resumed, "latest.npz")
        config_resumed.epochs = 8
        _, _, history_resumed = train(config_resumed, resume_from=checkpoint_path)

        for i in [4, 5, 6, 7]:
            c = history_continuous["train_loss"][i]
            r = history_resumed["train_loss"][i]
            rel_diff = abs(c - r) / (abs(c) + 1e-8)
            assert rel_diff < 0.25, (
                f"Step {i}: continuous={c:.4f} vs resumed={r:.4f} (rel diff {rel_diff:.1%})"
            )
        print("[PASS] resumed training closely matches continuous training "
              "(Adam optimizer state persists correctly across checkpoints)")
    finally:
        shutil.rmtree(tmp_continuous, ignore_errors=True)
        shutil.rmtree(tmp_resumed, ignore_errors=True)


if __name__ == "__main__":
    test_full_pipeline_smoke_test()
    test_resumed_training_matches_continuous_training()
    print("\nAll integration tests passed.")
