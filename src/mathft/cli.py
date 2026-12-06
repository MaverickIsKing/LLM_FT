"""Command-line entry points for preparing data, training, inference, and scoring."""

import argparse
import math

from . import BASE


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def number(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return value


def parser():
    root = argparse.ArgumentParser(prog="mathft", description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="download and split the Hugging Face math datasets")
    prepare.add_argument("--out", default="data/math")
    prepare.add_argument("--seed", type=int, default=42)

    training = sub.add_parser("train", help="fine-tune a model and write a reloadable checkpoint")
    training.add_argument("method", choices=["sft", "dpo", "ppo", "grpo"])
    training.add_argument("--model", help="base model or checkpoint (required for alignment)")
    training.add_argument("--tuning", choices=["full", "lora"], default="lora")
    training.add_argument("--rank", type=positive, default=16, help="rank when creating a new adapter")
    training.add_argument("--steps", type=positive, help="outer steps (default one data pass, or 100 RL batches)")
    training.add_argument("--batch-size", type=positive, default=4, help="questions per update, accumulated serially")
    training.add_argument("--max-length", type=positive, default=1024, help="combined prompt and response budget")
    training.add_argument("--lr", type=number, help="override the method's learning rate")
    training.add_argument("--beta", type=number, default=0.1, help="DPO inverse temperature")
    training.add_argument("--kl", type=number, default=0.04, help="reference KL coefficient for PPO or GRPO")
    training.add_argument("--clip", type=number, default=0.2, help="PPO/GRPO ratio clipping radius")
    training.add_argument("--group-size", type=positive, default=4, help="GRPO completions per question")
    training.add_argument("--update-epochs", type=positive, default=2, help="updates on each PPO/GRPO rollout batch")
    training.add_argument("--save-every", type=positive, help="also save policy checkpoints every N outer steps")
    training.add_argument("--out", required=True)

    inference = sub.add_parser("infer", help="generate a worked solution")
    inference.add_argument("--question", required=True)
    evaluation = sub.add_parser("evaluate", help="score held-out math answers and save each prediction")
    evaluation.add_argument("--split", choices=["validation", "test"], default="validation")
    evaluation.add_argument("--limit", type=positive, help="use a reproducible subset")
    evaluation.add_argument("--out", required=True)
    for command in (inference, evaluation):
        command.add_argument("--model", default=BASE, help="base model or saved checkpoint")
    for command in (training, evaluation):
        command.add_argument("--data", default="data/math", help="directory produced by prepare")
        command.add_argument("--seed", type=int, default=42)
    for command in (training, inference, evaluation):
        command.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
        command.add_argument("--max-new-tokens", type=positive, default=256)
    return root


def main(argv=None):
    root = parser()
    args = root.parse_args(argv)
    if args.command == "prepare":
        from .data import prepare
        prepare(args.out, args.seed)
    elif args.command == "train":
        if args.model is None:
            if args.method != "sft":
                root.error("alignment needs --model pointing to the starting SFT checkpoint")
            args.model = BASE
        if args.lr == 0 or args.beta == 0 or not 0 < args.clip < 1:
            root.error("lr and beta must be positive and clip must be between zero and one")
        from .training import train
        train(args)
    else:
        from .evaluation import evaluate, infer
        (evaluate if args.command == "evaluate" else infer)(args)


if __name__ == "__main__":
    main()
