import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mathft.data import correct, final_answer
from mathft.model import load, prompt_ids, reference, response_ids, save_policy, score
from mathft.objectives import clipped_loss, dpo_loss, gae, group_advantages
from mathft.training import collect, ppo_rollout, preference_margin, train_step
from scripts.smoke import tiny_base


class AnswerTests(unittest.TestCase):
    def test_only_a_complete_final_line_counts(self):
        self.assertTrue(correct("Work: 44.\n#### -1,234.50\n", "-1234.5"))
        for text in ("", "work = 4", "#### 4\nInstead 5", "#### 4 or 5", "#### 1,23"):
            self.assertIsNone(final_answer(text))


class ObjectiveTests(unittest.TestCase):
    def test_dpo_start_and_preference_gradient(self):
        margin = torch.tensor(2.0, requires_grad=True)
        loss = dpo_loss(margin, margin.detach(), 0.1)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        self.assertLess(margin.grad.item(), 0)

    def test_groups_and_clipping(self):
        torch.testing.assert_close(group_advantages(torch.ones(2)), torch.zeros(2))
        torch.testing.assert_close(group_advantages(torch.tensor([1., 0.])), torch.tensor([1., -1.]))
        for ratio, advantage, expected in [(2., 1., -1.2), (0.5, -1., 0.8)]:
            loss = clipped_loss(torch.tensor([math.log(ratio)]), torch.zeros(1), torch.tensor(advantage), 0.2)
            self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_gae_returns_with_terminal_reward(self):
        values = torch.tensor([0.2, 0.5, 0.1])
        advantages, returns = gae(torch.tensor([0., 0., 1.]), values, lam=1.0)
        torch.testing.assert_close(returns, torch.ones(3))
        torch.testing.assert_close(advantages, returns - values)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name) / "base"
        tiny_base(base)
        sft, tok = load(str(base), "cpu", "lora")
        # A nonzero SFT adapter makes accidental fallback to the raw base observable.
        with torch.no_grad():
            for name, param in sft.named_parameters():
                if "lora_B" in name:
                    param.normal_(std=0.1)
        start = Path(tmp.name) / "sft"
        save_policy(sft, tok, start)
        self.policy, self.tok = load(str(start), "cpu", "lora", alignment=True)
        self.prompt = prompt_ids(tok, "What is 3 plus one?")
        self.good, self.bad = [response_ids(tok, f"#### {n}") for n in (4, 5)]

    def test_scores_match_shifted_language_model(self):
        with torch.no_grad():
            model = self.policy
            tokens = torch.tensor([self.prompt + self.good])
            logits = model(tokens, use_cache=False).logits[0, len(self.prompt)-1:-1]
            expected = logits.log_softmax(-1).gather(1, torch.tensor(self.good)[:, None]).flatten()
            actual, _ = score(model, self.prompt, self.good)
            torch.testing.assert_close(actual, expected)

    def test_dpo_updates_the_preference_margin_once(self):
        args = SimpleNamespace(method="dpo", beta=0.1)
        model = self.policy
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=1e-3)
        pair = (self.prompt, self.good, self.bad)
        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            stats = train_step(model, self.tok, None, [pair], args, optimizer, params)
        step.assert_called_once()
        self.assertAlmostEqual(stats["loss"], math.log(2), places=6)

        with reference(model):
            frozen = preference_margin(model, *pair)
        self.assertGreater(preference_margin(model, *pair).item(), frozen.item())

    def test_ppo_requires_a_critic(self):
        args = SimpleNamespace(method="ppo", max_new_tokens=8)
        with self.assertRaisesRegex(ValueError, "critic"):
            collect(self.policy, self.tok, None, [(self.prompt, "4")], args)

    def test_ppo_propagates_one_terminal_reward(self):
        critic = torch.nn.Linear(self.policy.config.hidden_size, 1)
        torch.nn.init.zeros_(critic.weight)
        torch.nn.init.zeros_(critic.bias)
        rollout = ppo_rollout(self.policy, critic, self.prompt, self.good, reward=1.0, kl=0.04)
        torch.testing.assert_close(rollout.old_logps, rollout.ref_logps)
        # With zero KL and zero initial values, only the last token earns 1.
        # GAE discounts it once per earlier token in ["####", "4", "</s>"].
        expected = torch.tensor([0.95**2, 0.95, 1.0])
        torch.testing.assert_close(rollout.advantages, expected)
        torch.testing.assert_close(rollout.returns, expected)
        self.assertFalse(rollout.returns.requires_grad)

    def test_grpo_normalizes_each_question_separately(self):
        args = SimpleNamespace(method="grpo", group_size=2, max_new_tokens=8)
        other_prompt = prompt_ids(self.tok, "What is 5 plus one?")
        batch = [(self.prompt, "4"), (other_prompt, "6")]
        # The same answers earn [1, 0] on the first question and [0, 0] on the second.
        with patch("mathft.training.generate", return_value=[self.good, self.bad]):
            rollouts, stats = collect(self.policy, self.tok, None, batch, args)
        self.assertEqual(stats, {"reward": 0.25, "format_rate": 1.0, "mixed_group_fraction": 0.5})
        advantages = torch.stack([r.advantages for r in rollouts])
        torch.testing.assert_close(advantages, torch.tensor([1., -1., 0., 0.]))
        self.assertTrue(all(r.returns is None for r in rollouts))

    def check_rewarded_update(self, method):
        model = self.policy
        args = SimpleNamespace(method=method, group_size=2, max_new_tokens=8, kl=0.04,
                               clip=0.2, update_epochs=2)
        critic = torch.nn.Linear(model.config.hidden_size, 1) if method == "ppo" else None
        completions = [self.good] if critic is not None else [self.good, self.bad]
        params = [p for p in model.parameters() if p.requires_grad]
        if critic is not None:
            params.extend(critic.parameters())
        optimizer = torch.optim.Adam(params, lr=1e-3)

        # Control the sampled answers, then observe the actual loss inputs across epochs.
        with (
            patch("mathft.training.generate", return_value=completions) as sample,
            patch("mathft.objectives.clipped_loss", wraps=clipped_loss) as loss,
        ):
            stats = train_step(model, self.tok, critic, [(self.prompt, "4")], args, optimizer, params)
        sample.assert_called_once_with(model, self.tok, self.prompt, 8, count=len(completions), sample=True)
        self.assertEqual(stats["reward"], 1 if critic is not None else 0.5)
        count = len(completions)
        self.assertEqual(loss.call_count, 2 * count)
        first_epoch = loss.call_args_list[:count]
        second_epoch = loss.call_args_list[count:]
        for first, second in zip(first_epoch, second_epoch, strict=True):
            first_logps, old_logps, advantage, _ = first.args
            second_logps, second_old, second_advantage, _ = second.args
            torch.testing.assert_close(first_logps, old_logps)
            self.assertFalse(old_logps.requires_grad or advantage.requires_grad)
            torch.testing.assert_close(second_old, old_logps)
            torch.testing.assert_close(second_advantage, advantage)
            self.assertFalse(torch.allclose(second_logps, old_logps))
        with reference(model):
            frozen, _ = score(model, self.prompt, self.good)
        torch.testing.assert_close(frozen, first_epoch[0].args[1])

    def test_ppo_moves_policy_and_preserves_reference(self):
        self.check_rewarded_update("ppo")

    def test_grpo_moves_policy_and_preserves_reference(self):
        self.check_rewarded_update("grpo")
