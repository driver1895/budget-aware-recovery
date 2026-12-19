"""Regression checks for matched update semantics and the archived probe gate."""

from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import torch

from gpu_training.inputs import answer, prompt, token_ids
from gpu_training.policy import Policy, adapter_params, base_files, build_model
from gpu_training.smoke import synthetic_inputs
from gpu_training.training import batch_step, policy_gradient, probe_gate


class ScalarPolicy:
    def __init__(self):
        self.model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.model.weight.fill_(1)
        self.cache = {}

    def replay(self, turn):
        return self.model.weight.squeeze() * turn["factor"], 0.0, 0.0

    def supervised_loss(self, row):
        return self.model.weight.square().sum()


def episode(slot, reward, factor):
    return dict(slot=slot, world=slot, fid=f"demo-{slot}", r=reward,
                turns=[dict(outside=False, factor=factor, tokens=[factor])])


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_ambiguous_base_checkpoint_is_rejected(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch)
            (path / "config.json").write_text("{}", encoding="utf-8")
            (path / "model.safetensors").touch()
            self.assertEqual(set(base_files(path)), {"config.json", "model.safetensors"})
            (path / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Both single-file and sharded"):
                base_files(path)

    def test_two_sample_gradient_normalizes_by_starts(self):
        policy = ScalarPolicy()
        cases = [episode(0, 1, 4), episode(0, -1, 1), episode(1, 0, 4), episode(1, 0, 2)]
        gradient, log = policy_gradient(policy, list(policy.model.parameters()), cases)
        # Only the first start contributes: -(1 - (-1)) * (4 - 1) / (2 * 2).
        self.assertEqual(float(gradient[0].item()), -1.5)
        self.assertEqual(log["active"], 1)
        self.assertEqual(log["back_tokens"], 2)
        self.assertIsNone(policy.model.weight.grad)

    def test_tied_rewards_check_replay_without_backpropagation(self):
        policy = ScalarPolicy()
        gradient, log = policy_gradient(
            policy, list(policy.model.parameters()), [episode(0, -1, 4), episode(0, -1, 1)],
        )
        self.assertEqual(float(gradient[0].item()), 0.0)
        self.assertEqual((log["tokens"], log["back_tokens"]), (2, 0))

    def test_mismatched_worlds_stop_the_batch(self):
        policy = ScalarPolicy()
        second = dict(episode(0, 0, 1), world=2)
        with self.assertRaisesRegex(ValueError, "same start and sampled world"):
            policy_gradient(policy, list(policy.model.parameters()), [episode(0, 1, 4), second])

    def test_only_r_applies_the_reward_gradient(self):
        def rollout(policy, row, split, batch, slot, replicate):
            return episode(slot, 1, 4) if replicate == 0 else episode(slot, -1, 1)

        with TemporaryDirectory() as scratch, patch("gpu_training.training.rollout", rollout), \
                patch("gpu_training.training.adapter_digest", return_value="fixture"):
            logs, weights = {}, {}
            for arm in ("S", "R"):
                policy = ScalarPolicy()
                params = list(policy.model.parameters())
                optimizer = torch.optim.SGD(params, lr=0.1)
                output = Path(scratch) / arm
                output.mkdir()
                logs[arm] = batch_step(policy, params, optimizer, {"i": {}},
                                       {"roots": ["i"], "anchors": ["i"]}, "train", 0, arm, output)
                weights[arm] = float(policy.model.weight.detach().item())
        self.assertEqual(logs["S"]["trace"], logs["R"]["trace"])
        self.assertEqual(logs["S"]["anchor"], logs["R"]["anchor"])
        self.assertLess(weights["S"], 1.0)
        self.assertGreater(weights["R"], 1.0)

    def test_probe_gate_requires_separate_winning_families_and_signal(self):
        logs = [dict(active=1, wins=[str(k % 2)], quit_wins=0, pg_norm=0.1) for k in range(8)]
        self.assertTrue(probe_gate(logs)["passed"])
        self.assertFalse(probe_gate(logs[:-1])["passed"])
        self.assertFalse(probe_gate([dict(log, wins=["same"]) for log in logs])["passed"])
        self.assertFalse(probe_gate([dict(log, pg_norm=0.0) for log in logs])["passed"])
        self.assertFalse(probe_gate([dict(log, quit_wins=1) for log in logs])["passed"])

    def test_checkpointed_qwen_gradient_matches_direct_prefix_loss(self):
        data, tokenizer = synthetic_inputs()
        model = build_model(None, None, tokenizer, torch.device("cpu"))
        policy = Policy(model, tokenizer, time.monotonic() + 30)
        params = adapter_params(model)
        head = token_ids(tokenizer, prompt(data["inputs"]["L"]["x"]))
        actions = ("unresolved", "confirm")
        turns = []
        for action in actions:
            tokens = token_ids(tokenizer, answer(action).rstrip("\n"))
            ref = [float(policy.token_log_prob(head + tokens[:i], token).detach())
                   for i, token in enumerate(tokens)]
            turns.append(dict(tokens=tokens, head=head, logp=ref, outside=False))
        # A legal unresolved report scores zero. An unsupported initial confirmation scores minus one.
        cases = [dict(episode(0, reward, 0), turns=[turn]) for reward, turn in zip((0, -1), turns)]
        gradient, log = policy_gradient(policy, params, cases)
        self.assertGreater(log["pg_norm"], 0)
        sums = [torch.stack([policy.token_log_prob(head + turn["tokens"][:i], token)
                            for i, token in enumerate(turn["tokens"])]).sum() for turn in turns]
        (-0.5 * (sums[0] - sums[1])).backward()
        for replayed, param in zip(gradient, params):
            torch.testing.assert_close(replayed, param.grad, atol=1e-7, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
