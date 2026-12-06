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
from mathft.training import collect, online_loss, update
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

    def check_rewarded_update(self, method):
        model = self.policy
        args = SimpleNamespace(method=method, group_size=2, max_new_tokens=8, kl=0.04, clip=0.2)
        critic = torch.nn.Linear(model.config.hidden_size, 1) if method == "ppo" else None
        completions = [self.good] if critic is not None else [self.good, self.bad]
        # Controlled completions guarantee that the verifier supplies a live gradient.
        # scripts/smoke.py independently exercises the actual sampler.
        with patch("mathft.training.generate", return_value=completions):
            batch, stats = collect(model, self.tok, critic, [(self.prompt, "4")], args)
        self.assertEqual(stats["reward"], 1 if critic is not None else 0.5)
        for row in batch:
            torch.testing.assert_close(row.old_logps, row.ref_logps)
        params = [p for p in model.parameters() if p.requires_grad]
        if critic is not None:
            params.extend(critic.parameters())
        update(batch, lambda r: online_loss(model, critic, r, args), torch.optim.Adam(params, lr=1e-3), params)
        current, _ = score(model, self.prompt, self.good)
        self.assertFalse(torch.allclose(current, batch[0].old_logps))
        with reference(model):
            frozen, _ = score(model, self.prompt, self.good)
        torch.testing.assert_close(frozen, batch[0].ref_logps)

    def test_ppo_moves_policy_and_preserves_reference(self):
        self.check_rewarded_update("ppo")

    def test_grpo_moves_policy_and_preserves_reference(self):
        self.check_rewarded_update("grpo")
