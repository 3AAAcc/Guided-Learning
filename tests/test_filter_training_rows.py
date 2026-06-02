import tempfile
import unittest
from pathlib import Path

from scripts.filter_training_rows import (
    build_candidate_rows,
    evaluate_candidate_gate,
    row_category,
    summarize_candidate_rows,
    write_candidate_rows,
)
from scripts.pipeline_utils import load_jsonl


def sample_env():
    return {
        "id": "edu_000001",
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


def row(name, reward, turn, new=None, repeated=None):
    new = list(new or [])
    repeated = list(repeated or [])
    return {
        "response": name,
        "reward_score": reward,
        "reward_model": {"ground_truth": reward},
        "extra_info": {
            "id": "edu_000001",
            "turn": turn,
            "evidence_indices": sorted(set(new + repeated)),
            "new_evidence_indices": new,
            "repeated_evidence_indices": repeated,
        },
    }


class FilterTrainingRowsTest(unittest.TestCase):
    def test_row_category_uses_new_and_repeated_evidence(self):
        self.assertEqual(row_category(row("clean", 1.0, 1, new=[2])), "clean")
        self.assertEqual(row_category(row("mixed", 1.0, 1, new=[2], repeated=[0])), "mixed")
        self.assertEqual(row_category(row("repeat", -0.2, 1, repeated=[0])), "repeat_only")
        self.assertEqual(row_category(row("none", -0.5, 1)), "no_evidence")

    def test_drop_broad_mixed_removes_only_risky_positive_mixed_rows(self):
        rows = [
            row("clean", 1.0, 3, new=[2]),
            row("risky_mixed", 1.0, 4, new=[2], repeated=[0]),
            row("safe_mixed", 1.0, 4, new=[2], repeated=[2]),
            row("negative", -0.2, 5, repeated=[1]),
        ]

        candidate = build_candidate_rows(rows, [sample_env()], strategy="drop_broad_mixed")

        self.assertEqual([item["response"] for item in candidate], ["clean", "safe_mixed", "negative"])

    def test_clean_only_positive_keeps_clean_positive_and_all_negative_rows(self):
        rows = [
            row("clean", 1.0, 3, new=[2]),
            row("mixed", 1.0, 4, new=[2], repeated=[0]),
            row("negative", -0.2, 5, repeated=[1]),
            row("no_evidence", -0.5, 5),
        ]

        candidate = build_candidate_rows(rows, [sample_env()], strategy="clean_only_positive")

        self.assertEqual([item["response"] for item in candidate], ["clean", "negative", "no_evidence"])

    def test_downweight_mixed_changes_reward_without_mutating_input_rows(self):
        rows = [row("mixed", 1.0, 4, new=[2], repeated=[0])]

        candidate = build_candidate_rows(rows, [sample_env()], strategy="downweight_mixed", mixed_reward=0.5)

        self.assertEqual(rows[0]["reward_score"], 1.0)
        self.assertEqual(candidate[0]["reward_score"], 0.5)
        self.assertEqual(candidate[0]["reward_model"]["ground_truth"], 0.5)

    def test_downweight_broad_mixed_only_changes_risky_mixed_rows(self):
        rows = [
            row("risky", 1.0, 4, new=[2], repeated=[0]),
            row("safe", 1.0, 4, new=[2], repeated=[2]),
        ]

        candidate = build_candidate_rows(rows, [sample_env()], strategy="downweight_broad_mixed", mixed_reward=0.5)

        self.assertEqual([item["reward_score"] for item in candidate], [0.5, 1.0])

    def test_write_candidate_rows_outputs_selected_strategy_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            rows = [
                row("clean", 1.0, 3, new=[2]),
                row("risky_mixed", 1.0, 4, new=[2], repeated=[0]),
                row("negative", -0.2, 5, repeated=[1]),
            ]

            written = write_candidate_rows(
                rows,
                [sample_env()],
                strategy="drop_broad_mixed",
                output_path=output_dir / "candidate.jsonl",
            )

            loaded = load_jsonl(output_dir / "candidate.jsonl")
            self.assertEqual(written, 2)
            self.assertEqual([item["response"] for item in loaded], ["clean", "negative"])

    def test_evaluate_candidate_gate_accepts_drop_broad_mixed_shape(self):
        summary = {
            "rows": 1867,
            "risky_mixed_positive_rows": 0,
            "late_positive_rows": 586,
            "positive_new_output_labels": {
                "plan_granularity": 251,
                "evaluation_preference": 205,
                "format_preference": 121,
            },
        }

        result = evaluate_candidate_gate(summary)

        self.assertTrue(result["passed"])
        self.assertEqual(result["failed_checks"], [])

    def test_summarize_candidate_rows_reports_output_positive_and_risky_mixed(self):
        rows = [
            row("clean_output", 1.0, 4, new=[2]),
            row("risky_mixed", 1.0, 5, new=[2], repeated=[0]),
            row("negative", -0.2, 5, repeated=[1]),
        ]

        summary = summarize_candidate_rows("baseline", rows, [sample_env()])

        self.assertEqual(summary["name"], "baseline")
        self.assertEqual(summary["rows"], 3)
        self.assertEqual(summary["reward_counts"]["1.0"], 2)
        self.assertEqual(summary["category_counts"]["mixed"], 1)
        self.assertEqual(summary["positive_new_output_labels"]["评价/自测标准"], 2)
        self.assertEqual(summary["risky_mixed_positive_rows"], 1)


if __name__ == "__main__":
    unittest.main()
