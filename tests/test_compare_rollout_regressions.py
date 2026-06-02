import unittest

from scripts.compare_rollout_regressions import (
    analyze_training_rows,
    compare_rollout_records,
    resolve_training_environments,
    turn_category,
)


def sample_env():
    return {
        "id": "edu_000001",
        "task_type": "skill_learning",
        "difficulty": "beginner",
        "domain": "programming",
        "evidence_items": [
            {"index": 0, "kind": "profile_field", "key": "learning_preference", "text": "偏好项目式学习"},
            {"index": 1, "kind": "profile_field", "key": "learning_goal", "text": "完成课程项目"},
            {
                "index": 2,
                "kind": "askable_output_preference",
                "key": "evaluation_preference",
                "slot_label": "评价/自测标准",
                "text": "希望包含自测标准。",
            },
        ],
    }


def turn(number, new=None, repeated=None, evidence=None, question="问题"):
    new = list(new or [])
    repeated = list(repeated or [])
    if evidence is None:
        evidence = sorted(set(new + repeated))
    return {
        "turn": number,
        "question": question,
        "evidence_indices": evidence,
        "new_evidence_indices": new,
        "repeated_evidence_indices": repeated,
    }


class CompareRolloutRegressionsTest(unittest.TestCase):
    def test_turn_category_distinguishes_clean_mixed_repeat_and_no_evidence(self):
        self.assertEqual(turn_category(turn(1, new=[0])), "clean")
        self.assertEqual(turn_category(turn(1, new=[2], repeated=[0])), "mixed")
        self.assertEqual(turn_category(turn(1, repeated=[0])), "repeat_only")
        self.assertEqual(turn_category(turn(1, evidence=[])), "no_evidence")

    def test_compare_rollout_records_reports_pos_to_neg_slot_regressions(self):
        before = [
            {
                "id": "edu_000001",
                "reward_sum": 2.0,
                "turns": [
                    turn(1, new=[0], question="你喜欢什么学习方式？"),
                    turn(2, new=[2], question="你希望怎么检查学习效果？"),
                ],
            }
        ]
        after = [
            {
                "id": "edu_000001",
                "reward_sum": 0.8,
                "turns": [
                    turn(1, new=[0], question="你喜欢什么学习方式？"),
                    turn(2, repeated=[0], question="你希望通过哪种活动形式学习？"),
                ],
            }
        ]

        report = compare_rollout_records(before, after, [sample_env()])

        self.assertEqual(report["worsened_pos_to_neg"], 1)
        self.assertEqual(report["improved_neg_to_pos"], 0)
        self.assertEqual(report["worsened_by_turn"], {2: 1})
        self.assertEqual(report["worsened_repeated_labels"]["学习偏好"], 1)
        self.assertEqual(report["worsened_repeated_kinds"]["profile_field"], 1)
        self.assertEqual(report["largest_reward_drops"][0]["id"], "edu_000001")
        self.assertIn("活动形式", report["worsened_examples"][0]["after_question"])

    def test_analyze_training_rows_counts_mixed_positive_repeated_labels(self):
        rows = [
            {
                "reward_score": 1.0,
                "extra_info": {
                    "id": "edu_000001",
                    "turn": 4,
                    "new_evidence_indices": [2],
                    "repeated_evidence_indices": [0],
                    "evidence_indices": [0, 2],
                },
            },
            {
                "reward_score": -0.2,
                "extra_info": {
                    "id": "edu_000001",
                    "turn": 5,
                    "new_evidence_indices": [],
                    "repeated_evidence_indices": [1],
                    "evidence_indices": [1],
                },
            },
        ]

        report = analyze_training_rows(rows, [sample_env()])

        self.assertEqual(report["reward_counts"], {"-0.2": 1, "1.0": 1})
        self.assertEqual(report["mixed_positive_repeated_labels"]["学习偏好"], 1)
        self.assertEqual(report["mixed_positive_new_labels"]["评价/自测标准"], 1)
        self.assertEqual(report["repeat_only_labels"]["学习目标"], 1)

    def test_resolve_training_environments_uses_training_env_when_provided(self):
        eval_envs = [sample_env()]
        train_envs = [sample_env() | {"id": "edu_train"}]

        self.assertIs(resolve_training_environments(eval_envs, None), eval_envs)
        self.assertIs(resolve_training_environments(eval_envs, train_envs), train_envs)


if __name__ == "__main__":
    unittest.main()
