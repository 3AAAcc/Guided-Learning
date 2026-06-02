import unittest

from scripts.summarize_rollouts import summarize_rollout_records


class SummarizeRolloutsTest(unittest.TestCase):
    def test_summarize_rollout_records_computes_core_metrics(self):
        records = [
            {
                "id": "edu_1",
                "turn_count": 2,
                "reward_sum": 0.8,
                "binary_reward_sum": 1,
                "unique_evidence_coverage": 0.25,
                "profile_evidence_coverage": 0.5,
                "output_evidence_coverage": 0.25,
                "stopped_by_policy": True,
                "stop_turn": 3,
                "turns": [
                    {"reward": 1, "binary_reward": 1, "evidence_indices": [1], "new_evidence_indices": [1]},
                    {
                        "reward": -0.2,
                        "binary_reward": 0,
                        "evidence_indices": [1],
                        "new_evidence_indices": [],
                        "repeated_evidence_indices": [1],
                    },
                ],
            },
            {
                "id": "edu_2",
                "turn_count": 3,
                "reward_sum": 3,
                "unique_evidence_coverage": 0.5,
                "profile_evidence_coverage": 0.75,
                "output_evidence_coverage": 0.0,
                "turns": [
                    {"reward": 1, "evidence_indices": [2], "new_evidence_indices": [2]},
                    {"reward": 1, "evidence_indices": [], "new_evidence_indices": []},
                    {
                        "reward": 1,
                        "evidence_indices": [2, 3],
                        "new_evidence_indices": [3],
                        "repeated_evidence_indices": [2],
                    },
                ],
            },
        ]

        summary = summarize_rollout_records(records)

        self.assertEqual(summary["records"], 2)
        self.assertAlmostEqual(summary["mean_turns"], 2.5)
        self.assertAlmostEqual(summary["mean_reward_sum"], 1.9)
        self.assertAlmostEqual(summary["mean_binary_reward_sum"], 2.0)
        self.assertAlmostEqual(summary["mean_coverage"], 0.375)
        self.assertAlmostEqual(summary["mean_profile_evidence_coverage"], 0.625)
        self.assertAlmostEqual(summary["mean_output_evidence_coverage"], 0.125)
        self.assertEqual(summary["reward_negative_turns"], 1)
        self.assertEqual(summary["reward_zero_turns"], 0)
        self.assertEqual(summary["binary_reward_zero_turns"], 1)
        self.assertEqual(summary["total_turns"], 5)
        self.assertEqual(summary["repeated_turns"], 2)
        self.assertEqual(summary["no_evidence_turns"], 1)
        self.assertEqual(summary["clean_new_turns"], 2)
        self.assertEqual(summary["repeat_only_turns"], 1)
        self.assertEqual(summary["mixed_new_repeated_turns"], 1)
        self.assertEqual(summary["late_turn_negative_turns"], 0)
        self.assertEqual(summary["late_turn_positive_turns"], 0)
        self.assertEqual(summary["new_evidence_mentions"], 3)
        self.assertEqual(summary["repeated_evidence_mentions"], 2)
        self.assertEqual(summary["stopped_by_policy_records"], 1)
        self.assertAlmostEqual(summary["stopped_by_policy_rate"], 0.5)
        self.assertAlmostEqual(summary["mean_stop_turn"], 3.0)
        self.assertEqual(summary["stop_turn_counts"], {3: 1})


    def test_summarize_rollout_records_infers_repeats_for_legacy_rollouts(self):
        records = [
            {
                "id": "edu_1",
                "turn_count": 3,
                "reward_sum": 2,
                "turns": [
                    {"reward": 1, "evidence_indices": [1]},
                    {"reward": 0, "evidence_indices": [1]},
                    {"reward": 1, "evidence_indices": [1, 2]},
                ],
            }
        ]

        summary = summarize_rollout_records(records)

        self.assertEqual(summary["repeated_turns"], 2)
        self.assertEqual(summary["mixed_new_repeated_turns"], 1)
        self.assertEqual(summary["new_evidence_mentions"], 2)
        self.assertEqual(summary["repeated_evidence_mentions"], 2)
        self.assertEqual(summary["stopped_by_policy_records"], 0)
        self.assertAlmostEqual(summary["stopped_by_policy_rate"], 0.0)
        self.assertAlmostEqual(summary["mean_stop_turn"], 0.0)
        self.assertEqual(summary["stop_turn_counts"], {})

    def test_summarize_rollout_records_counts_late_turn_failures(self):
        records = [
            {
                "id": "edu_1",
                "turn_count": 5,
                "reward_sum": 1.3,
                "turns": [
                    {"turn": 1, "reward": 1, "evidence_indices": [0], "new_evidence_indices": [0]},
                    {"turn": 2, "reward": 1, "evidence_indices": [1], "new_evidence_indices": [1]},
                    {"turn": 3, "reward": 1, "evidence_indices": [2], "new_evidence_indices": [2]},
                    {
                        "turn": 4,
                        "reward": -0.2,
                        "evidence_indices": [2],
                        "new_evidence_indices": [],
                        "repeated_evidence_indices": [2],
                    },
                    {"turn": 5, "reward": -0.5, "evidence_indices": [], "new_evidence_indices": []},
                ],
            }
        ]

        summary = summarize_rollout_records(records)

        self.assertEqual(summary["repeat_only_turns"], 1)
        self.assertEqual(summary["late_turn_negative_turns"], 2)
        self.assertEqual(summary["late_turn_positive_turns"], 0)
        self.assertEqual(summary["late_repeat_only_turns"], 1)
        self.assertEqual(summary["late_no_evidence_turns"], 1)

    def test_summarize_rollout_records_handles_empty_input(self):
        summary = summarize_rollout_records([])

        self.assertEqual(summary["records"], 0)
        self.assertEqual(summary["mean_turns"], 0.0)
        self.assertEqual(summary["reward_zero_turns"], 0)
        self.assertEqual(summary["repeated_turns"], 0)
        self.assertEqual(summary["no_evidence_turns"], 0)
        self.assertEqual(summary["stopped_by_policy_records"], 0)
        self.assertEqual(summary["stop_turn_counts"], {})


if __name__ == "__main__":
    unittest.main()
