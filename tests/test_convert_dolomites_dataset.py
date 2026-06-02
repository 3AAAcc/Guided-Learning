import tempfile
import unittest
from pathlib import Path

from scripts.convert_dolomites_dataset import build_dolomites_environment_records, extract_checklist_items, split_text_evidence
from scripts.pipeline_utils import load_jsonl, write_jsonl


class ConvertDolomitesDatasetTest(unittest.TestCase):
    def test_extract_checklist_items_splits_numbered_output_spec(self):
        spec = "Final answer should include: 1. a step-by-step plan; 2. interactive quizzes; 3. differentiated activities."

        items = extract_checklist_items(spec)

        self.assertEqual(items, ["a step-by-step plan", "interactive quizzes", "differentiated activities"])

    def test_split_text_evidence_filters_short_chunks(self):
        chunks = split_text_evidence("One useful sentence.\n\nToo. Another useful sentence.")

        self.assertEqual(chunks, ["One useful sentence.", "Another useful sentence."])

    def test_build_dolomites_environment_records_from_examples_and_tasks(self):
        tasks = [
            {
                "task_id": "task_a",
                "task_objective": "Create a lesson plan.",
                "task_procedure": "Ask about students. Ask about constraints.",
                "output_specification": "Include objectives; include checks.",
                "domain": "education",
            }
        ]
        examples = [
            {
                "id": "example_1",
                "task_id": "task_a",
                "input": "Teach fractions to a mixed class.",
                "output_specification": "1. learning objectives; 2. formative checks",
            }
        ]

        records = build_dolomites_environment_records(tasks, examples, split="dev", limit=1)

        self.assertEqual(records[0]["id"], "dolomites_example_1")
        self.assertEqual(records[0]["visible"]["objective"], "Create a lesson plan.")
        self.assertIn("Teach fractions", records[0]["visible"]["user_input"])
        self.assertEqual(records[0]["hidden"]["output_spec"], "1. learning objectives; 2. formative checks")
        self.assertTrue(any(item["kind"] == "dolomites_procedure" for item in records[0]["evidence_items"]))
        self.assertTrue(any(item["kind"] == "output_requirement" for item in records[0]["evidence_items"]))
        self.assertEqual(records[0]["split"], "dev")

    def test_cli_writes_converted_records(self):
        from scripts.convert_dolomites_dataset import main
        import sys

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tasks_path = tmp / "tasks.jsonl"
            examples_path = tmp / "examples.jsonl"
            output_path = tmp / "out.jsonl"
            write_jsonl(tasks_path, [{"task_id": "t1", "task_objective": "Obj", "task_procedure": "Procedure sentence.", "output_specification": "Need rubric."}])
            write_jsonl(examples_path, [{"example_id": "e1", "task_id": "t1", "input_section": "Visible input", "output_specification": "Need checklist."}])
            old_argv = sys.argv
            try:
                sys.argv = ["convert_dolomites_dataset.py", "--tasks", str(tasks_path), "--examples", str(examples_path), "--output", str(output_path), "--split", "test"]
                self.assertEqual(main(), 0)
            finally:
                sys.argv = old_argv
            rows = load_jsonl(output_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["split"], "test")


if __name__ == "__main__":
    unittest.main()
