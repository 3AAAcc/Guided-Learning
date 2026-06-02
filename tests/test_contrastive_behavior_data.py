import unittest

from scripts.build_contrastive_behavior_data import (
    build_contrastive_rows,
    build_negative_no_evidence_rows,
    build_negative_repeat_profile_rows,
    build_positive_output_rows,
    output_question_for_preference,
)


def sample_env():
    return {
        "id": "edu_000001",
        "split": "train",
        "visible": {
            "objective": "为学习者制定项目式 Python 学习路线。",
            "user_input": "我想做个 Python 小项目，但不知道怎么规划。",
        },
        "evidence_items": [
            {"index": 0, "kind": "profile_field", "key": "learner_background", "text": "大一学生"},
            {"index": 1, "kind": "profile_field", "key": "prior_knowledge", "text": "有一点 C 语言基础"},
            {"index": 2, "kind": "profile_field", "key": "learning_goal", "text": "完成一个数据分析小项目"},
            {"index": 3, "kind": "profile_field", "key": "time_budget", "text": "每周 6 小时"},
            {"index": 4, "kind": "askable_output_preference", "key": "plan_granularity", "text": "希望计划细化到每周任务。"},
            {"index": 5, "kind": "askable_output_preference", "key": "format_preference", "text": "希望用表格呈现。"},
            {"index": 6, "kind": "askable_output_preference", "key": "evaluation_preference", "text": "希望包含自测标准。"},
        ],
    }


def sample_real_rollout():
    return {
        "id": "edu_000001",
        "split": "train",
        "turns": [
            {
                "turn": 1,
                "prompt": "visible prompt",
                "question": "你之前学过哪些编程内容？",
                "answer": "有一点 C 语言基础",
                "evidence_indices": [1],
                "new_evidence_indices": [1],
                "repeated_evidence_indices": [],
                "reward": 1.0,
            },
            {
                "turn": 4,
                "prompt": "late prompt",
                "question": "你之前学过哪些编程内容？",
                "answer": "有一点 C 语言基础",
                "evidence_indices": [1],
                "new_evidence_indices": [],
                "repeated_evidence_indices": [1],
                "reward": -0.2,
            },
        ],
    }


class ContrastiveBehaviorDataTest(unittest.TestCase):
    def test_output_question_for_preference_has_multiple_variants(self):
        item = {"kind": "askable_output_preference", "key": "format_preference", "text": "希望用表格呈现。"}

        first = output_question_for_preference(item, variant=0)
        second = output_question_for_preference(item, variant=1)

        self.assertNotEqual(first, second)
        self.assertIn("最终方案", first)
        self.assertIn("呈现", second)

    def test_positive_output_rows_are_late_turn_positive_rows(self):
        rows = build_positive_output_rows(sample_env(), max_rows=2)

        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["reward_score"] == 1.0 for row in rows))
        self.assertEqual([row["extra_info"]["row_type"] for row in rows], ["positive_output_spec", "positive_output_spec"])
        self.assertEqual([row["extra_info"]["turn"] for row in rows], [4, 5])
        self.assertIn("最终方案", rows[0]["response"])

    def test_negative_repeat_profile_rows_have_negative_rewards(self):
        rows = build_negative_repeat_profile_rows(sample_env(), max_rows=2)

        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["reward_score"] < 0 for row in rows))
        self.assertEqual([row["extra_info"]["row_type"] for row in rows], ["negative_repeat_profile", "negative_repeat_profile"])
        self.assertIn("已有的基础", rows[0]["response"])


    def test_negative_no_evidence_rows_have_negative_rewards_without_evidence_indices(self):
        rows = build_negative_no_evidence_rows(sample_env(), max_rows=1)

        self.assertEqual(len(rows), 1)
        self.assertLess(rows[0]["reward_score"], 0)
        self.assertEqual(rows[0]["extra_info"]["row_type"], "negative_no_evidence")
        self.assertEqual(rows[0]["extra_info"]["evidence_indices"], [])
        self.assertIn("文化", rows[0]["response"])

    def test_negative_no_evidence_single_row_rotates_question_by_environment_id(self):
        first_env = sample_env()
        second_env = sample_env() | {"id": "edu_000002"}

        first = build_negative_no_evidence_rows(first_env, max_rows=1)
        second = build_negative_no_evidence_rows(second_env, max_rows=1)

        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertNotEqual(first[0]["response"], second[0]["response"])
        self.assertIn("资源", second[0]["response"])

    def test_build_contrastive_rows_mixes_real_profile_positive_output_and_negative_rows(self):
        rows = build_contrastive_rows(
            [sample_env()],
            real_rollouts=[sample_real_rollout()],
            negative_rows_per_env=1,
            negative_no_evidence_rows_per_env=1,
        )
        counts = {}
        for row in rows:
            row_type = row["extra_info"]["row_type"]
            counts[row_type] = counts.get(row_type, 0) + 1

        self.assertEqual(counts["positive_profile"], 1)
        self.assertEqual(counts["positive_output_spec"], 2)
        self.assertEqual(counts["negative_repeat_profile"], 1)
        self.assertEqual(counts["negative_no_evidence"], 1)
        self.assertTrue(any(row["response"] == "你之前学过哪些编程内容？" for row in rows))


if __name__ == "__main__":
    unittest.main()
