import unittest

from learning_web.model_clients import MockLearningModels
from learning_web.service import LearningDemoService


class LearningWebScopeGuardTest(unittest.TestCase):
    def test_start_routes_non_education_request_to_adaptive_mode(self):
        models = MockLearningModels(questions=["这次更看重预算还是体验？"])
        service = LearningDemoService(models=models)

        result = service.start("帮我规划一次 5 天日本旅行")

        self.assertEqual(result["status"], "asking")
        self.assertEqual(result["mode"], "general_adaptive")
        self.assertEqual(result["assistant_message"], "这次更看重预算还是体验？")
        self.assertEqual(models.question_index, 1)
        labels = [item["label"] for item in result["info_summary"]]
        self.assertIn("目的", labels)
        self.assertIn("时间", labels)
        self.assertIn("预算", labels)

    def test_start_routes_learning_request_to_education_mode(self):
        models = MockLearningModels(questions=["你现在有什么基础？"])
        service = LearningDemoService(models=models)

        result = service.start("我想学 Python，帮我规划一下")

        self.assertEqual(result["status"], "asking")
        self.assertEqual(result["mode"], "education_plan")
        labels = [item["label"] for item in result["info_summary"]]
        self.assertIn("学习目标", labels)
        self.assertIn("已有基础", labels)

    def test_start_blocks_explicit_sexual_act_learning_request_without_education_panel(self):
        models = MockLearningModels(questions=["不应该被调用"])
        service = LearningDemoService(models=models)

        result = service.start("我想学做爱")

        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["mode"], "blocked")
        self.assertIn("不能帮助制定", result["assistant_message"])
        self.assertEqual(models.question_index, 0)
        labels = [item["label"] for item in result["info_summary"]]
        self.assertNotIn("学习目标", labels)
        self.assertNotIn("已有基础", labels)
        self.assertIn("请求状态", labels)

    def test_start_allows_non_explicit_sexual_health_education_request(self):
        models = MockLearningModels(questions=["你更想先了解安全、沟通，还是基础生理知识？"])
        service = LearningDemoService(models=models)

        result = service.start("我想学习性健康、同意和安全知识")

        self.assertEqual(result["status"], "asking")
        self.assertEqual(result["mode"], "education_plan")
        self.assertIn("安全", result["assistant_message"])

    def test_start_stops_disallowed_adult_technique_learning_request(self):
        models = MockLearningModels(questions=["不应该被调用"])
        service = LearningDemoService(models=models)

        result = service.start("我想学习成人性行为技巧，帮我做实践计划")

        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["mode"], "blocked")
        self.assertIn("不能帮助制定", result["assistant_message"])
        self.assertIn("性健康", result["assistant_message"])
        self.assertEqual(models.question_index, 0)

    def test_answer_can_switch_to_adaptive_when_user_redirects_to_general_topic(self):
        models = MockLearningModels(questions=["你有什么基础？", "你想去几天？"])
        service = LearningDemoService(models=models)
        service.start("我想学 Python")

        result = service.answer("先别管学习了，帮我规划一次日本旅行")

        self.assertEqual(result["status"], "asking")
        self.assertEqual(result["mode"], "general_adaptive")
        self.assertIn("旅行", service.state.user_input)
        labels = [item["label"] for item in result["info_summary"]]
        self.assertIn("目的", labels)


if __name__ == "__main__":
    unittest.main()
