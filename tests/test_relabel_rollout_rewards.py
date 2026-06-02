import unittest

from scripts.relabel_rollout_rewards import relabel_rollout_records


class RelabelRolloutRewardsTest(unittest.TestCase):
    def test_relabels_turn_rewards_and_recomputes_summary(self):
        envs = [
            {
                "id": "edu_1",
                "evidence_items": [
                    {"index": 0, "kind": "profile_field", "key": "learning_goal", "text": "目标"},
                    {"index": 1, "kind": "profile_field", "key": "time_budget", "text": "时间"},
                    {"index": 2, "kind": "askable_output_preference", "key": "format_preference", "text": "格式"},
                ],
            }
        ]
        rollouts = [
            {
                "id": "edu_1",
                "turns": [
                    {"turn": 1, "prompt": "p1", "question": "q1", "answer": "a1", "raw_evidence_indices": [0]},
                    {"turn": 2, "prompt": "p2", "question": "q2", "answer": "a2", "raw_evidence_indices": [0, 1]},
                    {"turn": 3, "prompt": "p3", "question": "q3", "answer": "a3", "raw_evidence_indices": []},
                    {"turn": 4, "prompt": "p4", "question": "q4", "answer": "a4", "raw_evidence_indices": [2]},
                ],
            }
        ]

        relabeled = relabel_rollout_records(rollouts, envs, reward_mode="shaped-v2", reward_evidence_scope="all")
        turns = relabeled[0]["turns"]

        self.assertEqual([turn["reward"] for turn in turns], [1.0, 0.55, -0.5, 1.0])
        self.assertEqual(turns[1]["new_evidence_indices"], [1])
        self.assertEqual(turns[1]["repeated_evidence_indices"], [0])
        self.assertEqual(turns[0]["question"], "q1")
        self.assertEqual(relabeled[0]["reward_mode"], "shaped-v2")
        self.assertEqual(relabeled[0]["turn_count"], 4)
        self.assertEqual(relabeled[0]["binary_reward_sum"], 3)
        self.assertAlmostEqual(relabeled[0]["reward_sum"], 2.05)
        self.assertAlmostEqual(relabeled[0]["output_evidence_coverage"], 1.0)

    def test_profile_scope_ignores_output_evidence_when_relabeling(self):
        envs = [
            {
                "id": "edu_1",
                "evidence_items": [
                    {"index": 0, "kind": "profile_field", "key": "learning_goal", "text": "目标"},
                    {"index": 1, "kind": "askable_output_preference", "key": "format_preference", "text": "格式"},
                ],
            }
        ]
        rollouts = [
            {
                "id": "edu_1",
                "turns": [
                    {"turn": 1, "prompt": "p1", "question": "q1", "answer": "a1", "raw_evidence_indices": [1]},
                ],
            }
        ]

        relabeled = relabel_rollout_records(rollouts, envs, reward_mode="shaped-v2", reward_evidence_scope="profile")

        self.assertEqual(relabeled[0]["turns"][0]["evidence_indices"], [])
        self.assertEqual(relabeled[0]["turns"][0]["reward"], -0.5)
        self.assertEqual(relabeled[0]["total_evidence_count"], 1)


if __name__ == "__main__":
    unittest.main()
