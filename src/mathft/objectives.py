"""The parts of each objective that do not depend on the model or tokenizer."""

import torch
import torch.nn.functional as F


def dpo_loss(policy_margin, reference_margin, beta):
    # Each margin is log p(chosen|x) - log p(rejected|x), summed over the
    # respective completion. The frozen margin anchors the update to SFT.
    return -F.logsigmoid(beta * (policy_margin - reference_margin))


def group_advantages(rewards):
    # Compare completions for the SAME question. Equal rewards give zero signal.
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)


def gae(rewards, values, lam=0.95):
    """Finite-horizon token GAE with gamma=1 and terminal bootstrap value zero."""
    next_values = F.pad(values[1:], (0, 1))
    deltas = rewards + next_values - values
    advantages = torch.empty_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        carry = deltas[t] + lam * carry
        advantages[t] = carry
    return advantages, advantages + values


def clipped_loss(logps, old_logps, advantages, clip):
    # Old log-probabilities stay fixed across update epochs on each rollout.
    ratio = (logps - old_logps).exp()
    bounded = ratio.clamp(1 - clip, 1 + clip)
    return -torch.minimum(ratio * advantages, bounded * advantages).mean()


def reference_kl(logps, ref_logps):
    delta = ref_logps - logps
    return (torch.expm1(delta) - delta).mean()
