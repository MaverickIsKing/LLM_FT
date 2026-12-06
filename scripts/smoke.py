"""Run the public CLI paths on a local random Mistral in a temporary directory."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

# Set before importing the Hub so this check also catches accidental network dependencies.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import MistralConfig, MistralForCausalLM, PreTrainedTokenizerFast

from mathft.cli import main
from mathft.data import make_splits, save_splits


def tiny_base(path):
    words = ["<unk>", "<s>", "</s>", "####", "Show", "your", "work", ".", "End", "with",
             "a", "separate", "line", "containing", "followed", "by", "the", "final", "number",
             "Question", ":", "Solution", "What", "is", "plus", "?", "Add", "one", "Two"]
    words += [str(i) for i in range(32)]
    vocab = {w: i for i, w in enumerate(words)}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    tok.save_pretrained(path)
    config = MistralConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                           max_position_embeddings=128, sliding_window=None,
                           bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    MistralForCausalLM(config).save_pretrained(path)


def smoke(tmp):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    tiny_base(tmp / "base")

    def example(i):
        return {"question": f"What is {i} plus one?", "answer": f"Add one.\n#### {i+1}"}

    pairs = [{"instruction": "What is 1 plus one?", "chosen_response": "Two.",
              "rejected_response": "1", "chosen_rating": 9, "rejected_rating": 2}]
    splits = make_splits([example(i) for i in range(20)], [example(22)], pairs, seed=42)
    save_splits(tmp / "data", splits, {"source": "synthetic smoke fixtures"})
    common = ["--steps", "1", "--batch-size", "1", "--max-length", "96", "--max-new-tokens", "5",
              "--group-size", "2", "--data", str(tmp / "data"), "--device", "cpu"]
    for mode in ("full", "lora"):
        main(["train", "sft", "--tuning", mode, "--model", str(tmp / "base"),
              "--out", str(tmp / mode), *common])
    for method in ("dpo", "ppo", "grpo"):
        main(["train", method, "--model", str(tmp / "lora/final"), "--out", str(tmp / method), *common])
    # Exercise the other reference path: a full-SFT backbone with a fresh LoRA policy.
    main(["train", "dpo", "--model", str(tmp / "full/final"), "--out", str(tmp / "full-dpo"), *common])
    for name in ("base", "full", "lora", "dpo", "ppo", "grpo", "full-dpo"):
        model = tmp / name if name == "base" else tmp / name / "final"
        main(["evaluate", "--model", str(model), "--data", str(tmp / "data"), "--split", "test",
              "--out", str(tmp / f"eval-{name}"), "--max-new-tokens", "5", "--device", "cpu"])
        report = json.loads((tmp / f"eval-{name}/metrics.json").read_text())
        assert report["total"] == 1 and 0 <= report["exact_match"] <= 1
    main(["infer", "--model", str(tmp / "ppo/final"), "--question", "What is 2 plus one?",
          "--max-new-tokens", "5", "--device", "cpu"])
    print("Passed training, checkpoint reload, inference, and evaluation on CPU.")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        smoke(Path(directory))
