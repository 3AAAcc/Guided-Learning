import argparse
import unittest
from pathlib import Path

try:
    from fastapi.testclient import TestClient
except Exception:
    TestClient = None

from learning_web.app import build_service, create_app
from learning_web.model_clients import MockLearningModels
from learning_web.service import LearningDemoService


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(TestClient is None, "fastapi test client is not installed")
class LearningWebAppTest(unittest.TestCase):
    def test_health_endpoint(self):
        app = create_app(LearningDemoService(models=MockLearningModels()))
        client = TestClient(app)

        response = client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])

    def test_start_answer_finalize_flow(self):
        service = LearningDemoService(
            models=MockLearningModels(
                questions=["你有什么基础？"],
                readiness=[{"ready": True, "reason": "足够", "missing": []}],
                final_answer="最终方案文本",
            )
        )
        app = create_app(service)
        client = TestClient(app)

        start = client.post("/api/start", json={"user_input": "我想学 Python"})
        answer = client.post("/api/answer", json={"answer": "零基础，每周 5 小时。"})
        final = client.post("/api/finalize")

        self.assertEqual(start.status_code, 200)
        self.assertEqual(start.json()["assistant_message"], "你有什么基础？")
        self.assertEqual(answer.json()["status"], "ready")
        self.assertEqual(final.json()["final_answer"], "最终方案文本")
        self.assertIn("roadmap", final.json())

    def test_start_logs_request_receipt_before_model_work(self):
        app = create_app(LearningDemoService(models=MockLearningModels()))
        client = TestClient(app)

        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            response = client.post("/api/start", json={"user_input": "我想学 Python"})

        self.assertEqual(response.status_code, 200)
        joined = "\n".join(logs.output)
        self.assertIn("learning_web api_start received", joined)
        self.assertIn("learning_web api_start completed", joined)

    def test_start_rejects_blank_input(self):
        app = create_app(LearningDemoService(models=MockLearningModels()))
        client = TestClient(app)

        response = client.post("/api/start", json={"user_input": "  "})

        self.assertEqual(response.status_code, 400)
        self.assertIn("user_input", response.json()["detail"])

    def test_cli_default_answer_model_is_qwen25_72b(self):
        text = (ROOT / "learning_web/app.py").read_text(encoding="utf-8")

        self.assertIn('parser.add_argument("--answer-model-path", default="models/Qwen2.5-72B-Instruct")', text)

    def test_build_service_uses_mock_planner(self):
        args = argparse.Namespace(
            mock=True,
            mock_planner=True,
            planner_use_answer_model=False,
            planner_base_url="",
            planner_model="unused",
            planner_timeout_seconds=60.0,
            planner_temperature=0.0,
            question_model_path="unused",
            answer_model_path="unused",
            question_device_map="auto",
            answer_device_map="auto",
            torch_dtype="auto",
            min_turns=1,
            max_turns=10,
        )

        service = build_service(args)

        self.assertIsNotNone(service.planner)
        self.assertEqual(service.start("我想学 CV")["status"], "asking")

    def test_build_service_reuses_answer_model_as_planner(self):
        class FakeAnswerGenerator:
            def generate_text(self, prompt):
                return '{"next_action":"ready","ready_reason":"复用 answer model"}'

        class FakeLocalModels(MockLearningModels):
            def __init__(self):
                super().__init__()
                self.answer_generator = FakeAnswerGenerator()

        args = argparse.Namespace(
            mock=True,
            mock_planner=False,
            planner_use_answer_model=True,
            planner_model_path="",
            planner_device_map="auto",
            planner_torch_dtype="auto",
            planner_max_new_tokens=512,
            planner_base_url="",
            planner_model="unused",
            planner_timeout_seconds=60.0,
            planner_temperature=0.0,
            question_model_path="unused",
            answer_model_path="unused",
            question_device_map="auto",
            answer_device_map="auto",
            torch_dtype="auto",
            min_turns=1,
            max_turns=10,
        )

        from unittest.mock import patch
        with patch("learning_web.app.MockLearningModels", FakeLocalModels):
            service = build_service(args)

        self.assertIsNotNone(service.planner)
        service.start("我想学 CV")
        self.assertEqual(service.answer("零基础")["status"], "ready")


if __name__ == "__main__":
    unittest.main()
