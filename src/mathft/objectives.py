"""The parts of each objective that do not depend on the model or tokenizer."""

import torch
import torch.nn.functional as F


def dpo_loss(policy_margin, reference_margin, beta):
    # Each margin is log p(chosen|x) - log p(rejected|x), summed over the
    # respective completion. The frozen margin anchors the update to SFT.
    return -F.logsigmoid(beta * (policy_margin - reference_margin))


def clipped_loss(logps, old_logps, advantages, clip):
    """PPO and GRPO compare the live actor to the actor that sampled these tokens."""
    ratio = (logps - old_logps).exp()
    bounded = ratio.clamp(1 - clip, 1 + clip)
    return -torch.minimum(ratio * advantages, bounded * advantages).mean()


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


def ppo_loss(new_logps, new_values, rollout, clip):
    """The actor and critic share LoRA weights. The critic also trains its value head."""
    actor_loss = clipped_loss(new_logps, rollout.old_logps, rollout.advantages, clip)
    critic_loss = F.mse_loss(new_values, rollout.returns)
    return actor_loss + 0.5 * critic_loss


def group_advantages(rewards):
    # Compare completions for the SAME question. Equal rewards give zero signal.
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)


def reference_kl(logps, ref_logps):
    delta = ref_logps - logps
    return (torch.expm1(delta) - delta).mean()


def grpo_loss(new_logps, rollout, clip, kl):
    """Broadcast the answer's advantage over its tokens and penalize live policy drift."""
    actor_loss = clipped_loss(new_logps, rollout.old_logps, rollout.advantages, clip)
    kl_loss = reference_kl(new_logps, rollout.ref_logps)
    return actor_loss + kl * kl_loss
