import argparse
import sys

import numpy as np

from .config import Config
from .generate import generate_text
from .plotting import plot_loss_curve
from .training import load_checkpoint, train as run_training


def cmd_train(args):
    config = Config.load(args.config) if args.config else Config()
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    run_training(config, resume_from=args.resume)


def cmd_generate(args):
    model, tokenizer, meta, step, history = load_checkpoint(args.checkpoint)
    rng = np.random.default_rng(args.seed)
    text = generate_text(model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens,
                          temperature=args.temperature, top_k=args.top_k, rng=rng)
    print(text)


def cmd_plot(args):
    path = plot_loss_curve(args.checkpoint, args.output)
    print(f"Saved loss curve to {path}")


def main():
    parser = argparse.ArgumentParser(prog="mingpt", description="From-scratch NumPy Transformer.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p = subparsers.add_parser("train")
    p.add_argument("--config", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=cmd_train)

    p = subparsers.add_parser("generate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", default="the cat")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_generate)

    p = subparsers.add_parser("plot")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", default="loss_curve.png")
    p.set_defaults(func=cmd_plot)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
