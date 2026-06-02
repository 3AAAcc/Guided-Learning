from collections import Counter

import json
import unittest

from scripts.assign_stratified_splits import domain_bucket_for


class AssignStratifiedSplitsTest(unittest.TestCase):
    def test_domain_bucket_for_known_and_pattern_domains(self):
        self.assertEqual(domain_bucket_for("mathematics"), "math_science")
        self.assertEqual(domain_bucket_for("python_data_analysis"), "programming_data")
        self.assertEqual(domain_bucket_for("english_writing"), "language_writing")
        self.assertEqual(domain_bucket_for("music_theory"), "arts_music_design")
        self.assertEqual(domain_bucket_for("history"), "humanities_social")
        self.assertEqual(domain_bucket_for("python_certification_exam"), "exam_certification")
        self.assertEqual(domain_bucket_for("nutrition"), "life_practical")
        self.assertEqual(domain_bucket_for("unknown_domain"), "other")

    def _record(self, index, task_type, domain, difficulty="beginner", legacy_split="train"):
        return {
            "id": f"edu_{index:06d}",
            "task_type": task_type,
            "domain": domain,
            "difficulty": difficulty,
            "o": "任务目标",
            "i": f"用户输入 {index}",
            "p": "学习者背景；已有基础；学习目标；可投入时间；学习限制；学习偏好。",
            "s": "输出应包含阶段计划、练习安排、评估方式。",
            "profile_fields": {
                "learner_background": "学习者背景",
                "prior_knowledge": "已有基础",
                "learning_goal": "学习目标",
                "time_budget": "可投入时间",
                "constraints": "学习限制",
                "learning_preference": "学习偏好",
            },
            "output_requirements": ["包含阶段计划", "包含练习安排", "包含评估方式"],
            "metadata": {"language": "zh", "source": "synthetic", "split": legacy_split},
        }

    def test_assign_stratified_splits_preserves_exact_targets_and_metadata(self):
        from scripts.assign_stratified_splits import assign_stratified_splits

        records = []
        idx = 1
        for task_type, total in {
            "skill_learning": 200,
            "exam_preparation": 100,
            "project_based": 100,
            "diagnosis_remediation": 100,
        }.items():
            domains = ["mathematics", "programming", "language_learning", "history"]
            difficulties = ["beginner", "intermediate", "advanced"]
            for offset in range(total):
                records.append(
                    self._record(idx, task_type, domains[offset % len(domains)], difficulties[offset % len(difficulties)])
                )
                idx += 1

        output = assign_stratified_splits(records, seed=20260527)

        counts = Counter(record["metadata"]["split"] for record in output)
        self.assertEqual(counts, {"train": 400, "dev": 50, "test": 50})
        task_split_counts = Counter((record["task_type"], record["metadata"]["split"]) for record in output)
        self.assertEqual(task_split_counts[("skill_learning", "train")], 160)
        self.assertEqual(task_split_counts[("skill_learning", "dev")], 20)
        self.assertEqual(task_split_counts[("skill_learning", "test")], 20)
        self.assertEqual(task_split_counts[("exam_preparation", "train")], 80)
        self.assertEqual(task_split_counts[("project_based", "dev")], 10)
        self.assertEqual(task_split_counts[("diagnosis_remediation", "test")], 10)
        self.assertTrue(all(record["metadata"]["legacy_split"] == "train" for record in output))
        self.assertTrue(all(record["metadata"]["split_strategy"] == "stratified_v1" for record in output))
        self.assertTrue(all(record["metadata"]["split_seed"] == 20260527 for record in output))
        self.assertTrue(all(record["metadata"]["domain_bucket"] for record in output))

    def test_assign_stratified_splits_is_deterministic_for_same_seed(self):
        from scripts.assign_stratified_splits import assign_stratified_splits

        records = [self._record(index, "skill_learning", "mathematics") for index in range(1, 201)]
        targets = {"skill_learning": {"train": 160, "dev": 20, "test": 20}}

        first = assign_stratified_splits(records, seed=11, task_split_targets=targets)
        second = assign_stratified_splits(records, seed=11, task_split_targets=targets)

        self.assertEqual(
            [(record["id"], record["metadata"]["split"]) for record in first],
            [(record["id"], record["metadata"]["split"]) for record in second],
        )

    def test_main_writes_output_jsonl(self):
        import tempfile
        from pathlib import Path
        from scripts.assign_stratified_splits import main

        records = [self._record(index, "skill_learning", "mathematics") for index in range(1, 201)]
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.jsonl"
            output_path = Path(tmpdir) / "output.jsonl"
            with input_path.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

            exit_code = main([
                "--input", str(input_path),
                "--output", str(output_path),
                "--seed", "11",
                "--task-target-json", '{"skill_learning":{"train":160,"dev":20,"test":20}}',
            ])

            self.assertEqual(exit_code, 0)
            written = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(written), 200)
            self.assertEqual(Counter(record["metadata"]["split"] for record in written), {"train": 160, "dev": 20, "test": 20})


if __name__ == "__main__":
    unittest.main()
