"""Prepare local, inspectable JSONL splits and grade GSM8K's final answer."""

import json
import random
import re
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

GSM = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866")
PREFERENCES = ("argilla/distilabel-math-preference-dpo", "440a59870da94a4c252c8f0031e7412cd1dfe3f2")
NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
FINAL_LINE = re.compile(rf"####[ \t]+({NUMBER})")


def final_answer(text):
    """Read only the final nonblank line. Intermediate arithmetic earns no credit."""
    lines = text.strip().splitlines()
    match = FINAL_LINE.fullmatch(lines[-1].strip()) if lines else None
    if match:
        return match[1].replace(",", "")
    return None


def correct(prediction, gold):
    number = final_answer(prediction)
    return number is not None and Decimal(number) == Decimal(gold)


def prompt_text(question, numeric=True):
    instruction = "Show your work."
    if numeric:
        instruction += " End with a separate line containing #### followed by the final number."
    return f"{instruction}\n\nQuestion: {question.strip()}\n\nSolution:\n"


@contextmanager
def new_directory(destination):
    """Publish a complete artifact in one rename, preserving earlier experiments."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as tmp:
        staging = Path(tmp) / "artifact"
        staging.mkdir()
        yield staging
        staging.rename(destination)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_rows(directory, split):
    with (Path(directory) / f"{split}.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"Empty split: {split}")
    return rows


def math_row(row):
    gold = final_answer(row["answer"])
    if gold is None:
        raise ValueError(f"Unparseable GSM8K label: {row['answer']!r}")
    solution = re.sub(r"<<[^>]*>>", "", row["answer"]).strip()
    return {"question": row["question"].strip(), "solution": solution, "gold": gold}


def question_key(question):
    return " ".join(question.casefold().split())


def make_splits(train, test, preferences, seed):
    # Keep official test rows intact, even if the upstream corpus contains duplicates.
    test_rows = [math_row(row) for row in test]
    seen = {question_key(row["question"]) for row in test_rows}
    train_rows = []
    for row in train:
        key = question_key(row["question"])
        if key not in seen:
            train_rows.append(math_row(row))
            seen.add(key)
    rng = random.Random(seed)
    rng.shuffle(train_rows)
    n_validation = max(1, len(train_rows) // 20)
    n_rl = max(1, 3 * len(train_rows) // 20)
    validation = train_rows[:n_validation]
    protected = {question_key(r["question"]) for r in validation + test_rows}
    pairs = []
    for row in preferences:
        question = row["instruction"].strip()
        chosen, rejected = row["chosen_response"].strip(), row["rejected_response"].strip()
        if (row["chosen_rating"] > row["rejected_rating"] and chosen and rejected
                and chosen != rejected and question and question_key(question) not in protected):
            pairs.append({"question": question, "chosen": chosen, "rejected": rejected})
    return {
        "sft": train_rows[n_validation + n_rl:],
        "rl": [{"question": r["question"], "gold": r["gold"]} for r in train_rows[n_validation:n_validation + n_rl]],
        "validation": validation,
        "test": test_rows,
        "dpo": pairs,
    }


def save_splits(directory, splits, metadata):
    with new_directory(directory) as out:
        for split, rows in splits.items():
            if not rows:
                raise ValueError(f"Empty prepared split: {split}")
            with (out / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts = {name: len(rows) for name, rows in splits.items()}
        write_json(out / "manifest.json", {**metadata, "counts": counts})
    print(json.dumps(counts))


def prepare(directory, seed):
    from datasets import load_dataset

    gsm = load_dataset(GSM[0], "main", revision=GSM[1])
    pairs = load_dataset(PREFERENCES[0], revision=PREFERENCES[1], split="train")
    splits = make_splits(gsm["train"], gsm["test"], pairs, seed)
    save_splits(directory, splits, {"gsm8k": GSM, "preferences": PREFERENCES, "seed": seed})
