import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_outputs import evaluate_answers
from scripts.generate_final_answers import (
    MockFinalAnswerGenerator,
    build_final_answer_prompt,
    build_final_answer_records,
    dialogue_history_from_rollout,
)
from scripts.pipeline_utils import load_jsonl, write_jsonl
from scripts.prepare_rl_data import build_environment


def sample_task():
    return {
        "id": "edu_000001",
        "task_type": "skill_learning",
        "domain": "programming",
        "difficulty": "beginner",
        "o": "为学习者制定个性化 Python 入门学习计划。",
        "i": "我想学 Python，但不知道怎么开始。",
        "p": "隐藏资料：大一学生，有一点 C 语言基础，每周 6 小时。",
        "s": "隐藏规格：输出应包含阶段性学习目标、每周学习安排、项目建议、进度检查点、难度适配方式。",
        "profile_fields": {
            "learner_background": "大一学生",
            "prior_knowledge": "有一点 C 语言基础",
            "time_budget": "每周 6 小时",
            "learning_preference": "偏好项目式学习",
            "constraints": "容易在纯语法学习中失去兴趣",
        },
        "output_requirements": [
            "包含阶段性学习目标",
            "包含每周学习安排",
            "包含项目建议",
            "包含进度检查点",
            "包含难度适配方式",
        ],
        "metadata": {"language": "zh", "source": "synthetic", "split": "dev"},
    }


def sample_rollout():
    return {
        "id": "edu_000001",
        "turns": [
            {"turn": 1, "question": "你现在有什么基础？", "answer": "我有一点 C 语言基础。"},
            {"turn": 2, "question": "每周能学多久？", "answer": "每周 6 小时。"},
        ],
    }


class GenerateFinalAnswersTest(unittest.TestCase):
    def test_dialogue_history_from_rollout_filters_blank_turns_and_limits(self):
        rollout = {"turns": [{"question": "Q1", "answer": "A1"}, {"question": "", "answer": "A2"}, {"question": "Q3", "answer": "A3"}]}

        history = dialogue_history_from_rollout(rollout, max_turns=1)

        self.assertEqual(history, [{"question": "Q1", "answer": "A1"}])

    def test_final_answer_prompt_uses_visible_and_dialogue_but_not_hidden_fields(self):
        env = build_environment(sample_task())
        prompt = build_final_answer_prompt(env, sample_rollout())

        self.assertIn("我想学 Python", prompt)
        self.assertIn("我有一点 C 语言基础", prompt)
        self.assertIn("每周 6 小时", prompt)
        self.assertNotIn("隐藏资料", prompt)
        self.assertNotIn("隐藏规格", prompt)
        self.assertNotIn("output_requirements", prompt)

    def test_general_final_answer_prompt_does_not_force_education_plan_framing(self):
        env = build_environment(sample_task())
        prompt = build_final_answer_prompt(env, sample_rollout(), prompt_mode="general")

        self.assertIn("我想学 Python", prompt)
        self.assertIn("我有一点 C 语言基础", prompt)
        self.assertIn("最终回答", prompt)
        self.assertNotIn("教育规划助手", prompt)
        self.assertNotIn("学习方案", prompt)

    def test_build_final_answer_records_marks_clarification_usage(self):
        env = build_environment(sample_task())
        records = build_final_answer_records([env], MockFinalAnswerGenerator(), rollouts=[sample_rollout()], generator_name="mock")

        self.assertEqual(records[0]["id"], "edu_000001")
        self.assertTrue(records[0]["used_clarification"])
        self.assertEqual(records[0]["clarification_turns"], 2)
        self.assertIn("有一点 C 语言基础", records[0]["answer"])

    def test_mock_final_answers_can_be_evaluated_against_output_requirements(self):
        env = build_environment(sample_task())
        answers = build_final_answer_records([env], MockFinalAnswerGenerator(), rollouts=[sample_rollout()])
        results, summary = evaluate_answers([env], answers)

        self.assertEqual(results[0]["total_requirements"], 5)
        self.assertGreaterEqual(results[0]["covered_count"], 4)
        self.assertGreater(summary["mean_coverage"], 0.0)


    def test_build_final_answer_records_can_require_matching_rollouts(self):
        env = build_environment(sample_task())

        with self.assertRaisesRegex(ValueError, "missing clarification rollout"):
            build_final_answer_records([env], MockFinalAnswerGenerator(), rollouts=[], require_rollouts=True)

    def test_cli_writes_answer_jsonl_with_prompt_when_requested(self):
        from scripts.generate_final_answers import main
        import sys

        env = build_environment(sample_task())
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            env_path = tmp / "env.jsonl"
            rollout_path = tmp / "rollouts.jsonl"
            output_path = tmp / "answers.jsonl"
            write_jsonl(env_path, [env])
            write_jsonl(rollout_path, [sample_rollout()])
            old_argv = sys.argv
            try:
                sys.argv = [
                    "generate_final_answers.py",
                    "--environments",
                    str(env_path),
                    "--rollouts",
                    str(rollout_path),
                    "--output",
                    str(output_path),
                    "--include-prompt",
                ]
                self.assertEqual(main(), 0)
            finally:
                sys.argv = old_argv
            records = load_jsonl(output_path)
            self.assertEqual(len(records), 1)
            self.assertIn("prompt", records[0])
            self.assertTrue(records[0]["used_clarification"])


if __name__ == "__main__":
    unittest.main()
