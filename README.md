# MathFT

A single-device PyTorch project for fine-tuning **Mistral-7B-v0.3** on math reasoning. Train a supervised model with all weights or with LoRA, then use the same supervised checkpoint as the starting point for three independent experiments. DPO learns from rated answer pairs. PPO and GRPO sample new answers and score them against a known numeric result.

## Start on a laptop

From the project root, sync the locked Python environment and run the offline smoke test. The project uses Python 3.12 by default. The smoke test creates a tiny random Mistral, runs both SFT modes and all three alignment methods, reloads each policy, generates an answer, and scores a held-out fixture. It runs on CPU and discards the temporary weights. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv sync --locked
uv run --locked python scripts/smoke.py
uv run --locked python -m unittest discover -s tests -v
```

## Run the 7B experiment

On a machine with sufficient accelerator memory, run the following from the project root. The script prepares the Hugging Face datasets on first use, trains a LoRA SFT model, branches into DPO, PPO, and GRPO, generates a sample solution, and prints a five-way comparison including the untouched base. Each checkpoint sees the same 64 validation questions with greedy decoding. Use a new output directory for each experiment.

```sh
uv run --locked python scripts/experiment.py --out runs/comparison
```

For a wiring check with real weights, add `--steps 1 --limit 2 --max-new-tokens 32`. For a learning run, the defaults cover roughly one complete shuffled pass each for SFT and DPO, followed by 100 rollout batches per online method. A batch contains four questions. GRPO samples four responses per question. `--steps` counts rollout batches for PPO and GRPO, each with two optimization epochs by default. Equal outer-step counts represent different amounts of computation.

**Hardware.** The 7B backbone alone occupies about 14.5 GB at two bytes per parameter. Allow additional memory for activations, generation caches, adapters, and optimizer state. The LoRA paths share the backbone with the frozen reference. CUDA uses bfloat16 where supported, otherwise float16. MPS uses float16 and CPU uses float32 for the backbone. Full SFT uses float32 weights and AdamW, roughly 116 GB for weights, gradients, and optimizer moments alone. Full SFT is intended for a large-memory device. Shorter sequences reduce activation and cache memory. A smaller GRPO group reduces the batched generation cache. The smoke test is the practical CPU exercise. [Mistral weight files](https://huggingface.co/mistralai/Mistral-7B-v0.3/tree/main)

## Run a stage independently

The examples use the default data directory, `data/math`. Run `prepare` once on a fresh checkout. An existing `data/math/manifest.json` identifies prepared data and its source revisions.

```sh
uv run mathft prepare

# Default SFT updates LoRA parameters. Full SFT is a separate comparison.
uv run mathft train sft --out runs/sft
uv run mathft train sft --tuning full --out runs/full-sft

# Each branch starts from exactly the same SFT checkpoint.
uv run mathft train dpo  --model runs/sft/final --out runs/dpo
uv run mathft train ppo  --model runs/sft/final --out runs/ppo
uv run mathft train grpo --model runs/sft/final --out runs/grpo

uv run mathft infer --model runs/grpo/final \
  --question "Four boxes each contain 12 pencils. Seven pencils break. How many are usable?"

uv run mathft evaluate --model runs/grpo/final --split validation --limit 100 \
  --out runs/validation-grpo
```

Choose the checkpoint on validation, then evaluate it on the full official test split. For example, if PPO wins on validation, use the first command below. The second measures the base on the same test set.

```sh
uv run mathft evaluate --model runs/ppo/final --split test --out runs/test-ppo
uv run mathft evaluate --split test --out runs/test-base
```

Use `uv run mathft train --help` for the learning rate, token limits, LoRA rank, rollout group size, clipping, KL coefficient, and save interval. The default LoRA learning rates are 2e-4 for SFT and 5e-6 for alignment. Rank applies when creating an adapter. Starting from an existing adapter preserves its rank. Short runs can use `--steps` to cap the number of updates.

## Model and data choices

Mistral-7B-v0.3 is a base language model with an Apache-2.0 license and public Transformers weights. Its size and license make it a convenient starting point for a personal project. The project pins the model and both datasets to Hub commits. Since the base has no instruction template, all stages use the same plain question-and-solution layout. Numeric tasks add an instruction for the final-answer line. [Mistral model card](https://huggingface.co/mistralai/Mistral-7B-v0.3)

| Prepared split | Rows at seed 42 | Use |
| --- | ---: | --- |
| `sft` | 5,980 | Worked GSM8K solutions with inline calculator annotations removed |
| `rl` | 1,120 | Separate GSM8K training prompts and numeric labels for online rewards |
| `validation` | 373 | Held-out GSM8K training questions for checkpoint selection |
| `test` | 1,319 | The complete official GSM8K main test split |
| `dpo` | 2,384 | Argilla math prompts with distinct chosen/rejected responses and strictly different ratings |

GSM8K provides multi-step arithmetic explanations and machine-checkable final answers. Preparation shuffles the official training questions with a fixed seed and assigns disjoint subsets to SFT, online RL, and validation. The grader reads a numeric `####` line at the end of the completion, including signed decimals and correctly grouped thousands. Decimal equality gives exact credit. Missing or malformed lines score zero. This metric measures final-answer correctness and format adherence. Inspect the saved solutions to assess reasoning quality. [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k)

Argilla supplies 2,418 synthetic math preference pairs covering topics including algebra and explanations. The DPO loader keeps explicitly higher-rated answers and uses the source response text. Many questions are open-ended, so their prompts omit the numeric formatting instruction. Preparation excludes exact normalized validation and test questions from the preference data. [Argilla dataset card](https://huggingface.co/datasets/argilla/distilabel-math-preference-dpo)

## Read the implementation

Start with `train_step` in [training.py](src/mathft/training.py) to follow one batch. SFT and DPO take one optimizer step on saved examples. PPO and GRPO call `collect` once. With the default `--update-epochs 2`, they then call `update` twice on those same responses.

| Topic | What to look for | Source |
| --- | --- | --- |
| SFT | Teacher forcing on solution tokens and EOS. The last prompt token predicts the first response token. Prompt tokens contribute no loss. | [Completion scoring](src/mathft/model.py), [training loop](src/mathft/training.py) |
| LoRA | PEFT freezes each original projection and learns a low-rank update `(alpha/r) B A` for attention Q, K, V, and O. The default rank is 16 and alpha is 32. | [Model and adapter loading](src/mathft/model.py) |
| DPO | Compare the chosen and rejected answers under both the frozen reference and the live policy. Train on the difference between their preference margins. | [`dpo_pair_loss`](src/mathft/training.py) → [`dpo_loss`](src/mathft/objectives.py) |
| PPO | Sample one answer per question. Apply the KL cost at every token and add correctness at the last token. GAE produces token advantages for the actor and return targets for the critic. | [`ppo_rollout`](src/mathft/training.py) → [`gae` and `ppo_loss`](src/mathft/objectives.py) |
| GRPO | Standardize rewards among answers to the same question. Use each answer’s advantage for all its tokens and add a reference KL penalty to the actor loss. | [`grpo_rollouts`](src/mathft/training.py) → [`group_advantages` and `grpo_loss`](src/mathft/objectives.py) |
| Inference and evaluation | Decode only generated tokens, score each final answer, and retain each prediction for inspection. | [Evaluation](src/mathft/evaluation.py), [grading](src/mathft/data.py) |

The sampler uses unfiltered multinomial draws at temperature 1 for online training. Each sampled response ends at its first EOS or the token budget. During collection, the actor supplies `old_logps` and the frozen SFT model supplies `ref_logps` for those same tokens. Before every optimizer step, `online_loss` recomputes `new_logps` with the current actor. The next batch starts with fresh samples and fresh `old_logps`.

A LoRA SFT warm start uses a second, frozen copy of its adapter on the shared backbone. A full SFT warm start uses the frozen full checkpoint as the reference and trains a fresh adapter.

A correct online answer earns 1 and every other answer earns 0. Watch `reward` alongside `format_rate`. For GRPO, `mixed_group_fraction` counts the fraction of prompts whose completions received different rewards. When it is zero, those groups supply zero reward advantage. Inspect SFT validation outputs and completion lengths if training repeatedly sees this condition.

## Artifacts and reproducibility

- `data/math/` contains the normalized JSONL splits and a manifest with revisions, seed, and counts. Only preparation needs to fetch datasets.
- Each training run writes `run.json` with its settings and usable row count, `metrics.jsonl` with step metrics, and a `final/` checkpoint. Examples exceeding the token budget are dropped whole to preserve their final answers.
- LoRA checkpoints store adapter weights, base-model identity, and the tokenizer. A full SFT checkpoint stores the full model. When an adapter references a local full checkpoint, keep that directory available. PPO also saves the fitted value head. Inference needs only the policy.
- `--save-every N` writes intermediate policy checkpoints that can be evaluated or used as warm starts. A new training command initializes a new optimizer. PPO also initializes a new critic for a new training run.
- Each evaluation writes `metrics.json` with exact match, format rate, and counts, plus `predictions.jsonl` with the question, raw completion, extracted number, gold number, and correctness. Use the same split, seed, sample limit, and generation budget across checkpoints.
- After weights and dependencies are cached, local runs can use `HF_HUB_OFFLINE=1`. A fresh 7B run requires the public weights or a local Transformers-format copy. CPU smoke-test results validate the pipeline mechanics. A 7B benchmark score requires a trained checkpoint and a separate evaluation run.

## Open-source references

MiniMind's per-stage training scripts informed the organization of the learning path and the GRPO treatment of groups and response tokens. The project uses Hugging Face's Mistral implementation and its own commented PyTorch update loops. [MiniMind](https://github.com/jingyaogong/minimind) · [MiniMind GRPO implementation](https://github.com/jingyaogong/minimind/blob/master/trainer/train_grpo.py)

Hugging Face TRL provides reference implementations for preference margins, PPO actor/critic updates, and group-relative rewards. Its trainer documentation is a useful companion when tracing the corresponding functions here. [TRL](https://github.com/huggingface/trl) · [DPO](https://huggingface.co/docs/trl/dpo_trainer) · [PPO](https://huggingface.co/docs/trl/v0.24.0/ppo_trainer) · [GRPO](https://huggingface.co/docs/trl/grpo_trainer)
