"""Use identical prompts and greedy decoding for each checkpoint comparison."""

import json
import random
from pathlib import Path

from .data import correct, final_answer, new_directory, read_rows, write_json
from .model import generate, load, prompt_ids, resolve_device


def solve(policy, tok, question, budget):
    prompt = prompt_ids(tok, question)
    response, = generate(policy, tok, prompt, budget)
    return tok.decode(response, skip_special_tokens=True)


def infer(args):
    policy, tok = load(args.model, resolve_device(args.device))
    print(solve(policy, tok, args.question, args.max_new_tokens))


def evaluate(args):
    rows = read_rows(args.data, args.split)
    if args.limit is not None:
        rows = random.Random(args.seed).sample(rows, min(args.limit, len(rows)))
    with new_directory(args.out) as out:
        policy, tok = load(args.model, resolve_device(args.device))
        n_correct = n_parsed = 0
        with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                text = solve(policy, tok, row["question"], args.max_new_tokens)
                parsed = final_answer(text)
                hit = correct(text, row["gold"])
                n_parsed += parsed is not None
                n_correct += hit
                record = {"question": row["question"], "completion": text, "parsed": parsed,
                          "gold": row["gold"], "correct": hit}
                print(json.dumps(record, ensure_ascii=False), file=stream)
        metrics = {"model": args.model, "split": args.split, "seed": args.seed,
                   "max_new_tokens": args.max_new_tokens, "decoding": "greedy",
                   "total": len(rows), "correct": n_correct, "parsed": n_parsed,
                   "exact_match": n_correct / len(rows), "format_rate": n_parsed / len(rows)}
        manifest = Path(args.data) / "manifest.json"
        if manifest.is_file():
            metrics["dataset"] = json.loads(manifest.read_text(encoding="utf-8"))
        write_json(out / "metrics.json", metrics)
    print(json.dumps(metrics))
