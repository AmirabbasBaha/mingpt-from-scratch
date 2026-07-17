import numpy as np

from .attention import softmax


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 200,
                   temperature: float = 0.8, top_k: int = None, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)

    ids = tokenizer.encode(prompt).tolist()

    for _ in range(max_new_tokens):
        context = np.array([ids[-model.max_seq_len:]])
        logits = model.forward(context)
        next_logits = logits[0, -1] / max(temperature, 1e-8)

        if top_k is not None:
            top_k_idx = np.argpartition(next_logits, -top_k)[-top_k:]
            mask = np.full_like(next_logits, -np.inf)
            mask[top_k_idx] = next_logits[top_k_idx]
            next_logits = mask

        probs = softmax(next_logits[None, :], axis=-1)[0]
        next_id = rng.choice(len(probs), p=probs)
        ids.append(int(next_id))

    return tokenizer.decode(ids)
