"""Run a common SFT warm start, three alignment branches, and a validation comparison."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from mathft import BASE
from mathft.cli import positive


def run(*args):
    # Separate processes release the previous stage's device memory before loading the next.
    subprocess.run([sys.executable, "-m", "mathft.cli", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/math"))
    parser.add_argument("--model", default=BASE)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--steps", type=positive, help="override outer steps for every stage")
    parser.add_argument("--limit", type=positive, default=64, help="shared validation subset size")
    parser.add_argument("--max-length", type=positive, default=1024)
    parser.add_argument("--max-new-tokens", type=positive, default=256)
    args = parser.parse_args()

    if not args.data.exists():
        run("prepare", "--out", args.data)
    args.out.mkdir(parents=True, exist_ok=False)
    common = ["--device", args.device, "--max-new-tokens", args.max_new_tokens]
    training = ["--data", args.data, "--max-length", args.max_length, *common]
    if args.steps:
        training.extend(["--steps", args.steps])
    models = {"base": args.model}
    for method in ("sft", "dpo", "ppo", "grpo"):
        start = models["base"] if method == "sft" else models["sft"]
        out = args.out / method
        run("train", method, "--model", start, "--out", out, *training)
        models[method] = out / "final"

    run("infer", "--model", models["sft"], "--question",
        "A box holds 6 pencils. How many pencils are in 7 boxes?", *common)
    reports = []
    for method, model in models.items():
        out = args.out / "validation" / method
        run("evaluate", "--model", model, "--data", args.data, "--out", out, "--limit", args.limit, *common)
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        reports.append((method, metrics))
    print(f"{'checkpoint':<12} {'correct/total':>14} {'exact match':>13} {'format rate':>13}")
    for method, m in reports:
        count = f"{m['correct']}/{m['total']}"
        print(f"{method:<12} {count:>14} {m['exact_match']:>13.1%} {m['format_rate']:>13.1%}")


if __name__ == "__main__":
    main()
