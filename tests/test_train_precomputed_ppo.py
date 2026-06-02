import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.train_precomputed_ppo import (
    build_advantages,
    compute_ppo_loss,
    filter_training_rows,
    load_training_rows,
    normalize_advantages,
)


class TrainPrecomputedPpoTest(unittest.TestCase):
    def test_load_training_rows_reads_jsonl_and_limit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "rows.jsonl"
            rows = [
                {"prompt": [], "response": "q1", "reward_score": 1},
                {"prompt": [], "response": "q2", "reward_score": 0},
            ]
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

            loaded = load_training_rows(path, limit=1)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["response"], "q1")

    def test_load_training_rows_can_shuffle_before_limit_with_fixed_seed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "rows.jsonl"
            rows = [
                {"prompt": [], "response": f"q{i}", "reward_score": i}
                for i in range(10)
            ]
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

            first = load_training_rows(path, limit=4, shuffle_seed=20260528)
            second = load_training_rows(path, limit=4, shuffle_seed=20260528)
            unshuffled = load_training_rows(path, limit=4)

        self.assertEqual([row["response"] for row in first], [row["response"] for row in second])
        self.assertEqual(len(first), 4)
        self.assertNotEqual([row["response"] for row in first], [row["response"] for row in unshuffled])
        self.assertEqual(sorted(row["response"] for row in first), sorted(set(row["response"] for row in first)))

    def test_normalize_advantages_centers_rewards(self):
        advantages = normalize_advantages([1.0, 0.0, 1.0])

        self.assertAlmostEqual(float(advantages.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(advantages.std(unbiased=False)), 1.0, places=6)

    def test_normalize_advantages_handles_constant_rewards(self):
        advantages = normalize_advantages([1.0, 1.0])

        self.assertTrue(torch.equal(advantages, torch.zeros(2)))


    def test_build_advantages_supports_raw_and_centered_modes(self):
        raw = build_advantages([1.0, -0.5], mode="raw")
        centered = build_advantages([1.0, -0.5], mode="centered")

        self.assertTrue(torch.equal(raw, torch.tensor([1.0, -0.5])))
        self.assertAlmostEqual(float(centered.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(centered[0]), 0.75, places=6)

    def test_filter_training_rows_applies_reward_bounds(self):
        rows = [
            {"response": "q1", "reward_score": 1.0},
            {"response": "q2", "reward_score": -0.2},
            {"response": "q3", "reward_score": -0.5},
        ]

        filtered = filter_training_rows(rows, min_reward_score=1.0)

        self.assertEqual([row["response"] for row in filtered], ["q1"])

    def test_filter_training_rows_can_require_clean_new_evidence(self):
        rows = [
            {
                "response": "clean",
                "reward_score": 1.0,
                "extra_info": {"evidence_indices": [2], "new_evidence_indices": [2], "repeated_evidence_indices": []},
            },
            {
                "response": "mixed",
                "reward_score": 1.0,
                "extra_info": {"evidence_indices": [2, 3], "new_evidence_indices": [3], "repeated_evidence_indices": [2]},
            },
            {
                "response": "no_evidence",
                "reward_score": -0.5,
                "extra_info": {"evidence_indices": [], "new_evidence_indices": [], "repeated_evidence_indices": []},
            },
        ]

        filtered = filter_training_rows(rows, min_reward_score=1.0, require_clean_new_evidence=True)

        self.assertEqual([row["response"] for row in filtered], ["clean"])

    def test_filter_training_rows_can_limit_new_evidence_count(self):
        rows = [
            {
                "response": "single",
                "reward_score": 1.0,
                "extra_info": {"evidence_indices": [2], "new_evidence_indices": [2]},
            },
            {
                "response": "multi",
                "reward_score": 1.0,
                "extra_info": {"evidence_indices": [2, 3], "new_evidence_indices": [2, 3]},
            },
        ]

        filtered = filter_training_rows(rows, min_reward_score=1.0, max_new_evidence_count=1)

        self.assertEqual([row["response"] for row in filtered], ["single"])

    def test_compute_ppo_loss_uses_clipped_objective_and_kl(self):
        new_logprobs = torch.log(torch.tensor([1.4, 0.6]))
        old_logprobs = torch.log(torch.tensor([1.0, 1.0]))
        advantages = torch.tensor([1.0, -1.0])
        ref_logprobs = old_logprobs.clone()

        loss, stats = compute_ppo_loss(
            new_logprobs=new_logprobs,
            old_logprobs=old_logprobs,
            advantages=advantages,
            ref_logprobs=ref_logprobs,
            clip_range=0.2,
            kl_coef=0.0,
        )

        expected_policy_objective = (1.2 + -0.8) / 2
        self.assertAlmostEqual(float(loss), -expected_policy_objective, places=6)
        self.assertAlmostEqual(stats["clip_fraction"], 1.0, places=6)
        self.assertTrue(math.isfinite(stats["approx_kl"]))


if __name__ == "__main__":
    unittest.main()
