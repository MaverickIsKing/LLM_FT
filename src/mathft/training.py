"""Train on fixed examples (SFT/DPO) or collect a fresh rollout batch (PPO/GRPO)."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import save_file

from .data import correct, final_answer, new_directory, read_rows, write_json
from .model import (
    generate, load, prompt_ids, reference, resolve_device, response_ids, save_policy, score,
)
from .objectives import dpo_loss, gae, group_advantages, grpo_loss, ppo_loss


def batches(rows, size, seed):
    """Cycle through independently shuffled passes with a fixed prompt batch size."""
    rng = random.Random(seed)
    batch = []
    while True:
        rng.shuffle(rows)
        for row in rows:
            batch.append(row)
            if len(batch) == size:
                yield batch
                batch = []


def encode_rows(rows, tok, args):
    encoded = []
    for row in rows:
        prompt = prompt_ids(tok, row["question"], numeric=args.method != "dpo")
        if args.method in ("ppo", "grpo"):
            # Online training needs room to sample a whole response.
            if len(prompt) + args.max_new_tokens <= args.max_length:
                encoded.append((prompt, row["gold"]))
            continue
        texts = [row["solution"]] if args.method == "sft" else [row["chosen"], row["rejected"]]
        answers = [response_ids(tok, text) for text in texts]
        # Dropping overlong rows preserves both the scored final answer and EOS.
        if len(prompt) + max(map(len, answers)) <= args.max_length:
            encoded.append((prompt, *answers))
    if not encoded:
        raise ValueError("No complete examples fit. Increase --max-length or reduce --max-new-tokens.")
    return encoded


def preference_margin(policy, prompt, chosen, rejected):
    """DPO compares the two complete answers, including their EOS tokens."""
    chosen_logps, _ = score(policy, prompt, chosen)
    rejected_logps, _ = score(policy, prompt, rejected)
    return chosen_logps.sum() - rejected_logps.sum()


def dpo_pair_loss(policy, pair, beta):
    # Score the same preference pair twice. Only the live margin carries gradients.
    with reference(policy):
        ref_margin = preference_margin(policy, *pair)
    policy_margin = preference_margin(policy, *pair)
    return dpo_loss(policy_margin, ref_margin, beta)


def offline_loss(policy, row, args):
    if args.method == "dpo":
        return dpo_pair_loss(policy, row, args.beta)
    logps, _ = score(policy, *row)
    return -logps.mean()


@dataclass(frozen=True)
class Rollout:
    """One sampled answer and its fixed training targets for all update epochs."""

    prompt: list[int]
    response: list[int]
    old_logps: torch.Tensor
    ref_logps: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor | None = None  # Only PPO trains a value head.


@torch.no_grad()
def ppo_rollout(policy, critic, prompt, response, reward, kl):
    """Give each sampled token a reward, then estimate its advantage and return."""
    old_logps, old_values = score(policy, prompt, response, critic)
    with reference(policy):
        ref_logps, _ = score(policy, prompt, response)

    # The KL cost applies to every token. Correctness arrives once, at EOS
    # or the length limit. GAE carries that signal back to earlier tokens.
    token_rewards = -kl * (old_logps - ref_logps)
    token_rewards[-1] += reward
    advantages, returns = gae(token_rewards, old_values)
    return Rollout(prompt, response, old_logps, ref_logps, advantages, returns)


@torch.no_grad()
def grpo_rollouts(policy, prompt, responses, rewards):
    """Compare answers to this prompt only. Each answer gets one scalar advantage."""
    advantages = group_advantages(torch.tensor(rewards, device=policy.device))
    rollouts = []
    for response, advantage in zip(responses, advantages, strict=True):
        old_logps, _ = score(policy, prompt, response)
        with reference(policy):
            ref_logps, _ = score(policy, prompt, response)
        rollouts.append(Rollout(prompt, response, old_logps, ref_logps, advantage))
    return rollouts


def collect(policy, tok, critic, batch, args):
    """Sample and grade once per prompt, before making any optimizer updates."""
    if args.method == "ppo" and critic is None:
        raise ValueError("PPO requires a critic to estimate per-token values.")
    if args.method == "grpo" and critic is not None:
        raise ValueError("GRPO uses group rewards and expects no critic.")

    count = 1 if args.method == "ppo" else args.group_size
    rollouts = []
    correct_count = formatted = mixed = 0
    for prompt, gold in batch:
        responses = generate(policy, tok, prompt, args.max_new_tokens, count=count, sample=True)
        texts = tok.batch_decode(responses, skip_special_tokens=True)
        rewards = [float(correct(text, gold)) for text in texts]
        correct_count += sum(rewards)
        formatted += sum(final_answer(text) is not None for text in texts)

        if args.method == "ppo":
            rollouts.append(ppo_rollout(policy, critic, prompt, responses[0], rewards[0], args.kl))
        else:
            rollouts.extend(grpo_rollouts(policy, prompt, responses, rewards))
            mixed += min(rewards) != max(rewards)

    stats = {"reward": correct_count / len(rollouts), "format_rate": formatted / len(rollouts)}
    if args.method == "grpo":
        stats["mixed_group_fraction"] = mixed / len(batch)
    return rollouts, stats


def online_loss(policy, critic, rollout, args):
    """Re-score the saved tokens with the current weights before each update."""
    new_logps, new_values = score(policy, rollout.prompt, rollout.response, critic)
    if args.method == "ppo":
        return ppo_loss(new_logps, new_values, rollout, args.clip)
    return grpo_loss(new_logps, rollout, args.clip, args.kl)


def update(items, loss_fn, optimizer, parameters):
    """Accumulate one example at a time to keep peak activation memory low."""
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for item in items:
        loss = loss_fn(item) / len(items)
        loss.backward()
        total += loss.detach().item()
    torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
    optimizer.step()
    return total


def train_step(policy, tok, critic, batch, args, optimizer, parameters):
    """One outer step uses one fixed batch, even when it takes multiple updates."""
    if args.method in ("sft", "dpo"):
        loss = update(batch, lambda row: offline_loss(policy, row, args), optimizer, parameters)
        return {"loss": loss}

    rollouts, stats = collect(policy, tok, critic, batch, args)

    def loss_fn(rollout):
        return online_loss(policy, critic, rollout, args)

    total_loss = 0.0
    for _ in range(args.update_epochs):
        total_loss += update(rollouts, loss_fn, optimizer, parameters)
    stats["loss"] = total_loss / args.update_epochs
    return stats


def checkpoint(path, policy, tok, critic):
    with new_directory(path) as out:
        save_policy(policy, tok, out)
        if critic is not None:
            save_file({k: v.detach().cpu() for k, v in critic.state_dict().items()}, out / "critic.safetensors")


def train(args):
    aligned = args.method != "sft"
    online = args.method in ("ppo", "grpo")
    if aligned and args.tuning != "lora":
        raise ValueError("Alignment uses LoRA. Use --tuning full with SFT.")
    if args.method == "grpo" and args.group_size < 2:
        raise ValueError("GRPO needs at least two completions per prompt.")
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Choose a new run directory: {out}")
    rows = read_rows(args.data, "rl" if online else args.method)
    policy, tok = load(args.model, device, args.tuning, alignment=aligned, rank=args.rank)
    if args.max_length > policy.config.max_position_embeddings:
        raise ValueError("--max-length exceeds the model context.")
    samples = encode_rows(rows, tok, args)

    # Mistral and these adapters use zero dropout. Checkpointing is active for
    # gradient-bearing forwards, and generation switches to evaluation mode.
    policy.train()
    parameters = [p for p in policy.parameters() if p.requires_grad]
    trainable_policy = sum(p.numel() for p in parameters)
    critic = None
    if args.method == "ppo":
        critic = torch.nn.Linear(policy.config.hidden_size, 1).to(device)
        torch.nn.init.zeros_(critic.weight)
        torch.nn.init.zeros_(critic.bias)
        parameters.extend(critic.parameters())

    default_lr = 5e-6
    if args.method == "sft":
        default_lr = 1e-5 if args.tuning == "full" else 2e-4
    lr = args.lr or default_lr
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0)
    steps = args.steps or (100 if online else math.ceil(len(samples) / args.batch_size))
    batch_iter = batches(samples, args.batch_size, args.seed)

    out.mkdir(parents=True)
    info = {**vars(args), "device": device, "steps": steps, "lr": lr,
            "usable_rows": len(samples), "dropped_over_length": len(rows) - len(samples),
            "trainable_policy_parameters": trainable_policy}
    manifest = Path(args.data) / "manifest.json"
    if manifest.is_file():
        info["dataset"] = json.loads(manifest.read_text(encoding="utf-8"))
    write_json(out / "run.json", info)
    print(json.dumps(info), flush=True)
    with (out / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            batch = next(batch_iter)
            metrics = train_step(policy, tok, critic, batch, args, optimizer, parameters)
            stats = {"step": step, **metrics}
            print(json.dumps(stats), file=log, flush=True)
            print(json.dumps(stats), flush=True)
            if args.save_every and step % args.save_every == 0 and step < steps:
                checkpoint(out / f"step-{step}", policy, tok, critic)
    checkpoint(out / "final", policy, tok, critic)
