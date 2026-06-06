import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_outputs_llm_judge import MockChecklistJudge, QwenChecklistJudge, build_judge_prompt, evaluate_answer_with_judge, evaluate_answers_with_judge
from scripts.pipeline_utils import load_jsonl, write_jsonl


def sample_env():
    return {
        "id": "task_1",
        "split": "dev",
        "visible": {"objective": "Make a study plan", "user_input": "I need help."},
        "evidence_items": [
            {"kind": "output_requirement", "text": "weekly schedule", "index": 0},
            {"kind": "output_requirement", "text": "self-test checklist", "index": 1},
        ],
    }


class EvaluateOutputsLlmJudgeTest(unittest.TestCase):
    def test_build_judge_prompt_contains_answer_and_requirements(self):
        prompt = build_judge_prompt(sample_env(), {"answer": "A weekly schedule with tests."})

        self.assertIn("weekly schedule", prompt)
        self.assertIn("self-test checklist", prompt)
        self.assertIn("A weekly schedule", prompt)
        self.assertIn("JSON", prompt)

    def test_evaluate_answer_with_mock_judge_scores_items(self):
        result = evaluate_answer_with_judge(sample_env(), {"id": "task_1", "answer": "This includes a weekly schedule."}, MockChecklistJudge())

        self.assertEqual(result["covered_count"], 1)
        self.assertEqual(result["total_requirements"], 2)
        self.assertAlmostEqual(result["coverage"], 0.5)
        self.assertEqual(result["judgments"][0]["covered"], True)
        self.assertEqual(result["judgments"][1]["covered"], False)

    def test_evaluate_answers_with_judge_summarizes(self):
        results, summary = evaluate_answers_with_judge([sample_env()], [{"id": "task_1", "answer": "weekly schedule and self-test checklist"}], MockChecklistJudge())

        self.assertEqual(results[0]["covered_count"], 2)
        self.assertAlmostEqual(summary["mean_coverage"], 1.0)

    def test_qwen_judge_parser_accepts_first_json_object_with_extra_data(self):
        judge = QwenChecklistJudge(model=None, tokenizer=None)

        parsed = judge._parse_json('{"judgments": [{"index": 1, "covered": true}]}\n{"note": "extra"}')

        self.assertEqual(parsed["judgments"][0]["index"], 1)

    def test_cli_writes_judge_outputs(self):
        from scripts.evaluate_outputs_llm_judge import main
        import sys

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            env_path = tmp / "env.jsonl"
            answers_path = tmp / "answers.jsonl"
            output_path = tmp / "eval.jsonl"
            summary_path = tmp / "summary.json"
            write_jsonl(env_path, [sample_env()])
            write_jsonl(answers_path, [{"id": "task_1", "answer": "weekly schedule"}])
            old_argv = sys.argv
            try:
                sys.argv = ["evaluate_outputs_llm_judge.py", "--environments", str(env_path), "--answers", str(answers_path), "--output", str(output_path), "--summary", str(summary_path), "--judge", "mock"]
                self.assertEqual(main(), 0)
            finally:
                sys.argv = old_argv
            rows = load_jsonl(output_path)
            self.assertEqual(rows[0]["covered_count"], 1)
            self.assertTrue(summary_path.exists())


if __name__ == "__main__":
    unittest.main()
