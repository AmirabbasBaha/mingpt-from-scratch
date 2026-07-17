"""
Character-level tokenizer + a synthetic text corpus, generated entirely
offline via a template grammar (no internet, no copyrighted text). Keeps
this project fully self-contained and reproducible.
"""

import numpy as np


def generate_corpus(seed: int = 0, num_sentences: int = 3000) -> str:
    """Procedurally generates a corpus of simple grammatical sentences —
    enough repeated structure for a tiny character-level model to learn
    real patterns (spelling, spacing, sentence structure) from scratch."""
    rng = np.random.default_rng(seed)

    subjects = ["the cat", "a dog", "the wizard", "my friend", "the robot",
                "a small bird", "the old king", "her sister", "the brave knight"]
    verbs = ["chased", "found", "watched", "loved", "ignored", "carried",
             "questioned", "followed", "greeted"]
    objects = ["the ball", "a strange light", "the tiny house", "an old book",
               "the quiet forest", "her best friend", "a golden key", "the river"]
    connectors = ["and then", "but soon", "while nearby", "so quietly that",
                  "until finally", "and"]

    sentences = []
    for _ in range(num_sentences):
        s = f"{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)}"
        if rng.random() > 0.5:
            s += f" {rng.choice(connectors)} {rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)}"
        sentences.append(s + ".")

    return " ".join(sentences)


class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(set(text))
        self.char_to_id = {c: i for i, c in enumerate(chars)}
        self.id_to_char = {i: c for i, c in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.char_to_id[c] for c in text], dtype=np.int64)

    def decode(self, ids) -> str:
        return "".join(self.id_to_char[int(i)] for i in ids)


def make_batches(token_ids: np.ndarray, seq_len: int, batch_size: int, rng: np.random.Generator):
    """Samples random contiguous windows from the token stream. Each
    window of length seq_len+1 gives an (input, target) pair via an
    offset-by-one split (standard next-token-prediction setup)."""
    max_start = len(token_ids) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)

    inputs = np.stack([token_ids[s:s + seq_len] for s in starts])
    targets = np.stack([token_ids[s + 1:s + seq_len + 1] for s in starts])
    return inputs, targets
