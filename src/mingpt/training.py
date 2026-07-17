import logging
import os

import numpy as np

from .config import Config
from .data import CharTokenizer, generate_corpus, make_batches
from .layers import Adam
from .losses import perplexity, softmax_cross_entropy
from .transformer import MiniGPT

logger = logging.getLogger("mingpt")


def _setup_logging(output_dir: str):
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    os.makedirs(output_dir, exist_ok=True)
    fh = logging.FileHandler(os.path.join(output_dir, "train.log"))
    fh.setFormatter(formatter)
    logger.addHandler(fh)


def _eval_loss(model, val_ids, seq_len, batch_size, rng):
    x, y = make_batches(val_ids, seq_len, min(batch_size, len(val_ids) - seq_len - 1), rng)
    logits = model.forward(x)
    loss, _ = softmax_cross_entropy(logits, y)
    return loss


def save_checkpoint(path, model, optimizer, tokenizer, config: Config, step: int, history: dict):
    params = {f"model.{k}": v for k, v in model.get_params().items()}
    opt_m = {f"opt_m.{k}": v for k, v in optimizer.m.items()}
    opt_v = {f"opt_v.{k}": v for k, v in optimizer.v.items()}

    np.savez(
        path, **params, **opt_m, **opt_v,
        step=step, opt_t=optimizer.t,
        vocab_size=tokenizer.vocab_size,
        chars=np.array(list(tokenizer.char_to_id.keys())),
        d_model=config.d_model, num_heads=config.num_heads, num_layers=config.num_layers,
        d_ff=config.d_ff, max_seq_len=config.max_seq_len,
        train_loss_history=np.array(history["train_loss"]),
        val_loss_history=np.array(history["val_loss"]),
        val_loss_steps=np.array(history["val_loss_steps"]),
    )


def load_checkpoint(path):
    npz = np.load(path, allow_pickle=False)
    meta_keys = {"step", "opt_t", "vocab_size", "chars", "d_model", "num_heads", "num_layers",
                 "d_ff", "max_seq_len", "train_loss_history", "val_loss_history", "val_loss_steps"}

    chars = npz["chars"].tolist()
    tokenizer = CharTokenizer.__new__(CharTokenizer)
    tokenizer.char_to_id = {c: i for i, c in enumerate(chars)}
    tokenizer.id_to_char = {i: c for i, c in enumerate(chars)}
    tokenizer.vocab_size = int(npz["vocab_size"])

    model = MiniGPT(vocab_size=tokenizer.vocab_size, d_model=int(npz["d_model"]),
                     num_heads=int(npz["num_heads"]), num_layers=int(npz["num_layers"]),
                     d_ff=int(npz["d_ff"]), max_seq_len=int(npz["max_seq_len"]))
    params = {k[len("model."):]: npz[k] for k in npz.files if k.startswith("model.")}
    model.set_params(params)

    opt_m = {k[len("opt_m."):]: npz[k] for k in npz.files if k.startswith("opt_m.")}
    opt_v = {k[len("opt_v."):]: npz[k] for k in npz.files if k.startswith("opt_v.")}

    meta = {"opt_t": int(npz["opt_t"]), "opt_m": opt_m, "opt_v": opt_v}
    step = int(npz["step"])
    history = {
        "train_loss": npz["train_loss_history"].tolist(),
        "val_loss": npz["val_loss_history"].tolist(),
        "val_loss_steps": npz["val_loss_steps"].tolist(),
    }
    return model, tokenizer, meta, step, history


def train(config: Config, resume_from: str = None):
    _setup_logging(config.output_dir)
    logger.info(f"Starting training: steps={config.epochs}, output_dir={config.output_dir}")

    rng = np.random.default_rng(config.seed)

    corpus = generate_corpus(seed=config.corpus_seed, num_sentences=config.num_sentences)
    tokenizer = CharTokenizer(corpus)
    all_ids = tokenizer.encode(corpus)

    split = int(len(all_ids) * (1 - config.val_fraction))
    train_ids, val_ids = all_ids[:split], all_ids[split:]
    logger.info(f"Corpus: {len(corpus)} chars, vocab_size={tokenizer.vocab_size}, "
                f"{len(train_ids)} train / {len(val_ids)} val tokens")

    start_step = 0
    history = {"train_loss": [], "val_loss": [], "val_loss_steps": []}

    if resume_from:
        logger.info(f"Resuming from {resume_from}")
        model, tokenizer, meta, start_step, history = load_checkpoint(resume_from)
        optimizer = Adam(model.get_params(), lr=config.learning_rate)
        optimizer.t = meta["opt_t"]
        if meta["opt_m"]:
            optimizer.m, optimizer.v = meta["opt_m"], meta["opt_v"]
            logger.info("Restored Adam optimizer state exactly")
    else:
        model = MiniGPT(vocab_size=tokenizer.vocab_size, d_model=config.d_model,
                         num_heads=config.num_heads, num_layers=config.num_layers,
                         d_ff=config.d_ff, max_seq_len=config.max_seq_len, seed=config.seed)
        optimizer = Adam(model.get_params(), lr=config.learning_rate)

    for step in range(start_step, config.epochs):
        x, y = make_batches(train_ids, config.max_seq_len, config.batch_size, rng)

        logits = model.forward(x)
        loss, d_logits = softmax_cross_entropy(logits, y)
        grads = model.backward(d_logits)

        params = model.get_params()
        optimizer.step(params, grads)
        model.set_params(params)

        history["train_loss"].append(loss)

        if step % config.log_every == 0 or step == config.epochs - 1:
            val_loss = _eval_loss(model, val_ids, config.max_seq_len, config.batch_size, rng)
            history["val_loss"].append(val_loss)
            history["val_loss_steps"].append(step)
            logger.info(f"step {step:5d}/{config.epochs}  train_loss={loss:.4f} "
                        f"(ppl={perplexity(loss):.2f})  val_loss={val_loss:.4f} "
                        f"(ppl={perplexity(val_loss):.2f})")

        if (step + 1) % config.checkpoint_every == 0 or step == config.epochs - 1:
            ckpt_path = os.path.join(config.output_dir, f"checkpoint_step{step+1}.npz")
            save_checkpoint(ckpt_path, model, optimizer, tokenizer, config, step + 1, history)
            logger.info(f"Saved checkpoint: {ckpt_path}")

    latest_path = os.path.join(config.output_dir, "latest.npz")
    save_checkpoint(latest_path, model, optimizer, tokenizer, config, config.epochs, history)
    logger.info(f"Training complete. Final checkpoint: {latest_path}")

    return model, tokenizer, history
