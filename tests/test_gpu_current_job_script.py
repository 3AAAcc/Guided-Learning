import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_current_gpu_job.sh"
DOC = ROOT / "docs/gpu_commands_current.md"


class GpuCurrentJobScriptTest(unittest.TestCase):
    def test_script_is_idle_when_no_gpu_action_is_required(self):
        text = SCRIPT.read_text(encoding="utf-8")

        self.assertIn("No GPU action is currently required", text)
        self.assertIn("docs/gpu_commands_current.md", text)
        self.assertNotIn("scripts/generate_rollout_batch.py", text)
        self.assertNotIn("scripts/generate_final_answers.py", text)
        self.assertNotIn("scripts/evaluate_outputs_llm_judge.py", text)
        self.assertNotIn("scripts/run_auto_serial_training.py", text)
        self.assertNotIn("scripts/train_precomputed_ppo.py", text)

    def test_gpu_command_doc_records_idle_after_general_prompt_rerun(self):
        text = DOC.read_text(encoding="utf-8")

        self.assertIn("No GPU action is currently required.", text)
        self.assertIn("corrected DOLOMITES dev20 general-prompt final-answer rerun completed", text)
        self.assertIn("With clarification scored lower than no clarification", text)
        self.assertNotIn("bash scripts/run_current_gpu_job.sh", text)
        self.assertNotIn("automatic serial training run from base", text)


if __name__ == "__main__":
    unittest.main()
