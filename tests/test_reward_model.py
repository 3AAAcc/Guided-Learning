import unittest

from scripts.reward_model import EvidenceRewardState, score_turn, summarize_episode_rewards


class RewardModelTest(unittest.TestCase):
    def test_new_evidence_gets_reward_one_and_updates_state(self):
        state = EvidenceRewardState()

        result = score_turn([2, 4], state)

        self.assertEqual(result["reward"], 1)
        self.assertEqual(result["new_evidence_indices"], [2, 4])
        self.assertEqual(result["covered_evidence_indices"], [2, 4])

    def test_repeated_evidence_gets_reward_zero(self):
        state = EvidenceRewardState(covered_evidence_indices={2})

        result = score_turn([2], state)

        self.assertEqual(result["reward"], 0)
        self.assertEqual(result["new_evidence_indices"], [])
        self.assertEqual(result["covered_evidence_indices"], [2])

    def test_mixed_new_and_repeated_evidence_gets_reward_one_for_new_information(self):
        state = EvidenceRewardState(covered_evidence_indices={2})

        result = score_turn([2, 3], state)

        self.assertEqual(result["reward"], 1)
        self.assertEqual(result["new_evidence_indices"], [3])
        self.assertEqual(result["covered_evidence_indices"], [2, 3])

    def test_no_evidence_gets_reward_zero(self):
        state = EvidenceRewardState()

        result = score_turn([], state)

        self.assertEqual(result["reward"], 0)
        self.assertEqual(result["new_evidence_indices"], [])
        self.assertEqual(result["covered_evidence_indices"], [])

    def test_shaped_reward_penalizes_repeated_evidence(self):
        state = EvidenceRewardState(covered_evidence_indices={2}, reward_mode="shaped")

        result = score_turn([2], state)

        self.assertEqual(result["binary_reward"], 0)
        self.assertEqual(result["reward"], -0.2)
        self.assertEqual(result["new_evidence_indices"], [])
        self.assertEqual(result["repeated_evidence_indices"], [2])

    def test_shaped_reward_penalizes_no_evidence_more_strongly(self):
        state = EvidenceRewardState(reward_mode="shaped")

        result = score_turn([], state)

        self.assertEqual(result["binary_reward"], 0)
        self.assertEqual(result["reward"], -0.5)
        self.assertEqual(result["new_evidence_indices"], [])
        self.assertEqual(result["repeated_evidence_indices"], [])

    def test_shaped_reward_keeps_new_evidence_positive(self):
        state = EvidenceRewardState(covered_evidence_indices={2}, reward_mode="shaped")

        result = score_turn([2, 3], state)

        self.assertEqual(result["binary_reward"], 1)
        self.assertEqual(result["reward"], 1.0)
        self.assertEqual(result["new_evidence_indices"], [3])
        self.assertEqual(result["repeated_evidence_indices"], [2])

    def test_shaped_v2_keeps_clean_new_evidence_at_full_reward(self):
        state = EvidenceRewardState(reward_mode="shaped-v2")

        result = score_turn([3], state)

        self.assertEqual(result["binary_reward"], 1)
        self.assertEqual(result["reward"], 1.0)
        self.assertEqual(result["reward_components"]["new_evidence_reward"], 1.0)
        self.assertEqual(result["reward_components"]["repeat_penalty"], 0.0)

    def test_shaped_v2_downweights_mixed_new_and_repeated_evidence(self):
        state = EvidenceRewardState(covered_evidence_indices={2}, reward_mode="shaped-v2")

        result = score_turn([2, 3], state)

        self.assertEqual(result["binary_reward"], 1)
        self.assertEqual(result["new_evidence_indices"], [3])
        self.assertEqual(result["repeated_evidence_indices"], [2])
        self.assertLess(result["reward"], 1.0)
        self.assertGreater(result["reward"], 0.0)
        self.assertEqual(result["reward_components"]["repeat_penalty"], 0.25)

    def test_shaped_v2_penalizes_broad_slot_repeats_more_strongly(self):
        evidence_items = [
            {"index": 2, "kind": "profile_field", "key": "learning_goal", "text": "目标是通过考试"},
            {"index": 3, "kind": "profile_field", "key": "time_budget", "text": "每天 1 小时"},
        ]
        state = EvidenceRewardState(
            covered_evidence_indices={2},
            reward_mode="shaped-v2",
            evidence_items=evidence_items,
        )

        mixed = score_turn([2, 3], state)
        repeat_only = score_turn([2], state)

        self.assertEqual(mixed["reward"], 0.55)
        self.assertEqual(mixed["reward_components"]["repeat_penalty"], 0.45)
        self.assertEqual(repeat_only["reward"], -0.45)
        self.assertEqual(repeat_only["reward_components"]["repeat_penalty"], 0.45)

    def test_shaped_v2_keeps_no_evidence_penalty(self):
        state = EvidenceRewardState(reward_mode="shaped-v2")

        result = score_turn([], state)

        self.assertEqual(result["binary_reward"], 0)
        self.assertEqual(result["reward"], -0.5)
        self.assertEqual(result["reward_components"]["no_evidence_penalty"], 0.5)

    def test_summarize_episode_rewards_reports_reward_and_coverage(self):
        turns = [
            {"reward": 1, "evidence_indices": [0], "new_evidence_indices": [0]},
            {"reward": 0, "evidence_indices": [0], "new_evidence_indices": []},
            {"reward": 1, "evidence_indices": [2, 3], "new_evidence_indices": [2, 3]},
        ]

        summary = summarize_episode_rewards(turns, total_evidence_count=6)

        self.assertEqual(summary["turn_count"], 3)
        self.assertEqual(summary["reward_sum"], 2)
        self.assertAlmostEqual(summary["mean_reward"], 2 / 3)
        self.assertEqual(summary["unique_evidence_count"], 3)
        self.assertAlmostEqual(summary["unique_evidence_coverage"], 0.5)

    def test_summarize_episode_rewards_reports_askable_output_preference_coverage(self):
        turns = [
            {"reward": 1, "raw_evidence_indices": [0, 2], "new_evidence_indices": [0, 2]},
            {"reward": 1, "raw_evidence_indices": [3], "new_evidence_indices": [3]},
        ]
        evidence_items = [
            {"index": 0, "kind": "profile_field", "key": "prior_knowledge"},
            {"index": 1, "kind": "profile_field", "key": "time_budget"},
            {"index": 2, "kind": "askable_output_preference", "key": "format_preference"},
            {"index": 3, "kind": "output_requirement", "key": "requirement_0"},
        ]

        summary = summarize_episode_rewards(turns, total_evidence_count=4, evidence_items=evidence_items)

        self.assertAlmostEqual(summary["profile_evidence_coverage"], 0.5)
        self.assertAlmostEqual(summary["askable_output_preference_coverage"], 1.0)
        self.assertAlmostEqual(summary["legacy_output_requirement_coverage"], 1.0)
        self.assertAlmostEqual(summary["output_evidence_coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
