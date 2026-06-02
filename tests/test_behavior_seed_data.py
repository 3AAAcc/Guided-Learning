import unittest

from scripts.build_behavior_seed_data import (
    build_seed_rollout,
    build_seed_training_rows,
    question_for_evidence,
    select_seed_evidence,
)


def sample_env():
    return {
        "id": "edu_000001",
        "task_type": "project_based",
        "domain": "programming",
        "difficulty": "beginner",
        "split": "train",
        "visible": {
            "objective": "为学习者制定项目式 Python 学习路线。",
            "user_input": "我想做个 Python 小项目，但不知道怎么规划。",
        },
        "hidden": {"profile": "hidden profile", "output_spec": "hidden output"},
        "evidence_items": [
            {"index": 0, "kind": "profile_field", "key": "learner_background", "text": "大一学生"},
            {"index": 1, "kind": "profile_field", "key": "prior_knowledge", "text": "有一点 C 语言基础"},
            {"index": 2, "kind": "profile_field", "key": "learning_goal", "text": "完成一个数据分析小项目"},
            {"index": 3, "kind": "profile_field", "key": "time_budget", "text": "每周 6 小时"},
            {"index": 4, "kind": "askable_output_preference", "key": "plan_granularity", "text": "希望计划细化到每周任务。"},
            {"index": 5, "kind": "askable_output_preference", "key": "format_preference", "text": "希望用表格呈现。"},
            {"index": 6, "kind": "askable_output_preference", "key": "evaluation_preference", "text": "希望包含自测标准。"},
        ],
        "turn_budget": 5,
    }


class BehaviorSeedDataTest(unittest.TestCase):
    def test_select_seed_evidence_prefers_three_profile_then_two_askable_output_items(self):
        selected = select_seed_evidence(sample_env(), max_turns=5)

        self.assertEqual([item["index"] for item in selected], [1, 2, 3, 4, 5])
        self.assertEqual([item["kind"] for item in selected[:3]], ["profile_field"] * 3)
        self.assertEqual([item["kind"] for item in selected[3:]], ["askable_output_preference"] * 2)

    def test_question_for_askable_output_preference_uses_output_spec_language(self):
        question = question_for_evidence(
            {"kind": "askable_output_preference", "key": "format_preference", "text": "希望用表格呈现。"}
        )

        self.assertIn("最终方案", question)
        self.assertIn("表格", question)

    def test_build_seed_rollout_creates_positive_late_output_preference_turns(self):
        rollout = build_seed_rollout(sample_env())

        self.assertEqual(rollout["id"], "edu_000001")
        self.assertEqual(len(rollout["turns"]), 5)
        self.assertEqual(rollout["turns"][3]["evidence_indices"], [4])
        self.assertEqual(rollout["turns"][4]["evidence_indices"], [5])
        self.assertTrue(all(turn["reward"] == 1.0 for turn in rollout["turns"]))
        self.assertIn("已覆盖信息槽", rollout["turns"][4]["prompt"])
        self.assertNotIn("希望用表格呈现", rollout["turns"][4]["prompt"])

    def test_build_seed_training_rows_outputs_one_positive_row_per_turn(self):
        rows = build_seed_training_rows([sample_env()])

        self.assertEqual(len(rows), 5)
        self.assertTrue(all(row["reward_score"] == 1.0 for row in rows))
        self.assertEqual(rows[3]["extra_info"]["evidence_kind"], "askable_output_preference")
        self.assertIn("最终方案", rows[3]["response"])


if __name__ == "__main__":
    unittest.main()
