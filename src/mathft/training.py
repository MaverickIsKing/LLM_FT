"""Explicit PyTorch update loops. One sequence per forward keeps peak memory low."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from .data import correct, final_answer, new_directory, read_rows, write_json
from .model import generate, load, prompt_ids, reference, resolve_device, response_ids, save_policy, score
from .objectives import clipped_loss, dpo_loss, gae, group_advantages, reference_kl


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
        p = prompt_ids(tok, row["question"], numeric=args.method != "dpo")
        if args.method in ("ppo", "grpo"):
            if len(p) + args.max_new_tokens <= args.max_length:
                encoded.append((p, row["gold"]))
            continue
        texts = [row["solution"]] if args.method == "sft" else [row["chosen"], row["rejected"]]
        answers = [response_ids(tok, text) for text in texts]
        # Dropping overlong rows preserves both the scored final answer and EOS.
        if len(p) + max(map(len, answers)) <= args.max_length:
            encoded.append((p, *answers))
    if not encoded:
        raise ValueError("No complete examples fit. Increase --max-length or reduce --max-new-tokens.")
    return encoded


def offline_loss(policy, row, args):
    if args.method == "sft":
        logps, _ = score(policy, *row)
        return -logps.mean()
    prompt, chosen, rejected = row

    def margin():
        positive, _ = score(policy, prompt, chosen)
        negative, _ = score(policy, prompt, rejected)
        return positive.sum() - negative.sum()

    with reference(policy):
        ref_margin = margin()
    return dpo_loss(margin(), ref_margin, args.beta)


@dataclass
class Rollout:
    prompt: list[int]
    response: list[int]
    old_logps: torch.Tensor
    ref_logps: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor | None


@torch.no_grad()
def collect(policy, tok, critic, batch, args):
    rollouts, rewards, formatted, mixed = [], [], 0, 0
    group = args.group_size if args.method == "grpo" else 1
    for prompt, gold in batch:
        responses = generate(policy, tok, prompt, args.max_new_tokens, count=group, sample=True)
        texts = tok.batch_decode(responses, skip_special_tokens=True)
        scores = torch.tensor([float(correct(t, gold)) for t in texts], device=policy.device)
        rewards.extend(scores.tolist())
        formatted += sum(final_answer(t) is not None for t in texts)
        mixed += int(scores.min() != scores.max())
        relative = group_advantages(scores) if critic is None else None

        for i, response in enumerate(responses):
            old, values = score(policy, prompt, response, critic)
            with reference(policy):
                ref, _ = score(policy, prompt, response)
            if critic is None:
                advantages, returns = relative[i], None
            else:
                # KL shapes each token reward. Correctness arrives once, at EOS
                # or the generation horizon. GAE propagates it to earlier actions.
                shaped = -args.kl * (old - ref)
                shaped[-1] += scores[i]
                advantages, returns = gae(shaped, values)
            rollouts.append(Rollout(prompt, response, old, ref, advantages, returns))
    stats = {"reward": sum(rewards) / len(rewards), "format_rate": formatted / len(rewards)}
    if critic is None:
        stats["mixed_group_fraction"] = mixed / len(batch)
    return rollouts, stats


def online_loss(policy, critic, rollout, args):
    logps, values = score(policy, rollout.prompt, rollout.response, critic)
    actor = clipped_loss(logps, rollout.old_logps, rollout.advantages, args.clip)
    if critic is None:
        return actor + args.kl * reference_kl(logps, rollout.ref_logps)
    return actor + 0.5 * F.mse_loss(values, rollout.returns)


def update(items, loss_fn, optimizer, parameters):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for item in items:
        loss = loss_fn(item) / len(items)
        loss.backward()
        total += loss.detach().item()
    torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
    optimizer.step()
    return total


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
            stats = {"step": step}
            if online:
                rollouts, metrics = collect(policy, tok, critic, batch, args)
                stats.update(metrics)
                # Reuse the same behavior-policy snapshot for several clipped updates.
                losses = [update(rollouts, lambda r: online_loss(policy, critic, r, args),
                                 optimizer, parameters) for _ in range(args.update_epochs)]
                stats["loss"] = sum(losses) / len(losses)
            else:
                stats["loss"] = update(batch, lambda r: offline_loss(policy, r, args), optimizer, parameters)
            print(json.dumps(stats), file=log, flush=True)
            print(json.dumps(stats), flush=True)
            if args.save_every and step % args.save_every == 0 and step < steps:
                checkpoint(out / f"step-{step}", policy, tok, critic)
    checkpoint(out / "final", policy, tok, critic)
