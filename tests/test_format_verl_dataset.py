import json
import tempfile
import unittest
from pathlib import Path

from scripts.format_verl_dataset import build_verl_rows, write_jsonl_rows


def sample_rollout():
    return {
        "id": "edu_000001",
        "split": "train",
        "iteration": 0,
        "policy_checkpoint": "models/Qwen2.5-7B-Instruct",
        "oracle_checkpoint": "models/Qwen2.5-72B-Instruct",
        "reward_sum": 1,
        "turns": [
            {
                "turn": 1,
                "prompt": "任务目标：学 Python\n用户输入：我想入门",
                "question": "你每周能学多久？",
                "answer": "每周 6 小时。",
                "reward": 1,
                "evidence_indices": [2],
                "new_evidence_indices": [2],
                "covered_evidence_indices": [2],
            },
            {
                "turn": 2,
                "prompt": "已有对话：第1轮...",
                "question": "你有编程基础吗？",
                "answer": "有一点 C 语言基础。",
                "reward": -0.2,
                "binary_reward": 0,
                "evidence_indices": [1],
                "new_evidence_indices": [],
                "repeated_evidence_indices": [1],
                "covered_evidence_indices": [2],
            },
        ],
    }


class FormatVerlDatasetTest(unittest.TestCase):
    def test_build_verl_rows_creates_one_row_per_turn(self):
        rows = build_verl_rows([sample_rollout()])

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["data_source"], "guided_learning_pig")
        self.assertEqual(rows[0]["ability"], "proactive_information_gathering")
        self.assertEqual(rows[0]["prompt"][0]["role"], "system")
        self.assertEqual(rows[0]["prompt"][1]["content"], "任务目标：学 Python\n用户输入：我想入门")
        self.assertEqual(rows[0]["response"], "你每周能学多久？")
        self.assertEqual(rows[0]["reward_score"], 1.0)
        self.assertEqual(rows[0]["reward_model"], {"style": "precomputed", "ground_truth": 1.0})
        self.assertEqual(rows[0]["extra_info"]["id"], "edu_000001")
        self.assertEqual(rows[0]["extra_info"]["turn"], 1)
        self.assertEqual(rows[0]["extra_info"]["answer"], "每周 6 小时。")
        self.assertEqual(rows[1]["reward_score"], -0.2)
        self.assertEqual(rows[1]["extra_info"]["binary_reward"], 0)
        self.assertEqual(rows[1]["extra_info"]["repeated_evidence_indices"], [1])

    def test_build_verl_rows_skips_blank_question_or_prompt(self):
        rollout = sample_rollout()
        rollout["turns"][0]["question"] = ""
        rollout["turns"][1]["prompt"] = ""

        rows = build_verl_rows([rollout])

        self.assertEqual(rows, [])

    def test_write_jsonl_rows_writes_utf8_json_lines(self):
        rows = build_verl_rows([sample_rollout()])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "train.jsonl"
            write_jsonl_rows(path, rows)
            loaded = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]["response"], "你每周能学多久？")


if __name__ == "__main__":
    unittest.main()
