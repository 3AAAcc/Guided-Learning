import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "learning_web/run_gpu_web_demo.sh"
PLANNER_WEB_SCRIPT = ROOT / "learning_web/run_gpu_web_demo_with_planner.sh"


class LearningWebGpuScriptTest(unittest.TestCase):
    def test_gpu_web_demo_script_is_independent_from_current_gpu_job_and_keepalive(self):
        text = SCRIPT.read_text(encoding="utf-8")

        self.assertIn("python3 -m learning_web.app", text)
        self.assertIn('PORT="${PORT:-8081}"', text)
        self.assertIn("checkpoints/best_proactive_questioner", text)
        self.assertIn("models/Qwen3.6-35B-A3B", text)
        self.assertIn("logs/learning_web_gpu_demo.log", text)
        self.assertIn("TRANSFORMERS_OFFLINE=1", text)
        self.assertNotIn("pkill -f keep_gpu.py", text)
        self.assertNotIn("run_current_gpu_job.sh", text)
        self.assertNotIn("scripts/train_precomputed_ppo.py", text)

    def test_planner_script_reuses_qwen3_answer_model_and_has_no_deepseek_runtime(self):
        web_text = PLANNER_WEB_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("models/Qwen3.6-35B-A3B", web_text)
        self.assertIn("--planner-use-answer-model", web_text)
        self.assertIn('PYTHON_BIN="${PYTHON_BIN:-python3}"', web_text)
        self.assertIn('AUTO_BOOTSTRAP_QWEN36="${AUTO_BOOTSTRAP_QWEN36:-1}"', web_text)
        self.assertIn('QWEN36_VENV="${QWEN36_VENV:-learning_web/.qwen36_text_torch26_venv}"', web_text)
        self.assertIn('WHEEL_DIR="${WHEEL_DIR:-learning_web/wheels-qwen36}"', web_text)
        self.assertIn('MAX_TURNS="${MAX_TURNS:-5}"', web_text)
        self.assertIn('--max-turns "$MAX_TURNS"', web_text)
        self.assertIn('"$PYTHON_BIN" -m venv --system-site-packages', web_text)
        self.assertIn("--no-index", web_text)
        self.assertIn("--find-links", web_text)
        self.assertNotIn("--upgrade", web_text)
        self.assertIn("Qwen3.6 venv already passes preflight; skipping package install", web_text)
        self.assertNotIn("torch transformers", web_text)
        self.assertIn("run_preflight", web_text)
        self.assertIn("\"$python_bin\" - <<'PY'", web_text)
        self.assertIn("sys.executable", web_text)
        self.assertIn("transformers.__version__", web_text)
        self.assertIn("torch.__version__", web_text)
        self.assertIn("qwen3_5_moe supported", web_text)
        self.assertIn("AutoModelForImageTextToText import: OK", web_text)
        self.assertIn("AutoTokenizer import: OK", web_text)
        self.assertIn("prepare_qwen36_text_runtime", web_text)
        self.assertIn('"$APP_PYTHON" -m learning_web.qwen36_runtime_runner', web_text)
        self.assertIn("logs/learning_web_gpu_demo_with_planner.log", web_text)
        self.assertNotIn("DeepSeek", web_text)
        self.assertNotIn("deepseek", web_text)
        self.assertNotIn("vllm", web_text)
        self.assertNotIn("PLANNER_BACKEND", web_text)
        self.assertNotIn("--planner-base-url", web_text)
        self.assertNotIn("--planner-model-path", web_text)
        self.assertNotIn("pkill -f keep_gpu.py", web_text)
        self.assertNotIn("run_current_gpu_job.sh", web_text)
        self.assertNotIn("scripts/train_precomputed_ppo.py", web_text)

    def test_deepseek_helper_scripts_were_removed(self):
        self.assertFalse((ROOT / "learning_web/run_deepseek_planner_server.sh").exists())
        self.assertFalse((ROOT / "learning_web/download_deepseek_v4_flash.sh").exists())
        self.assertFalse((ROOT / "learning_web/run_gpu_web_demo_with_deepseek_planner.sh").exists())


if __name__ == "__main__":
    unittest.main()
