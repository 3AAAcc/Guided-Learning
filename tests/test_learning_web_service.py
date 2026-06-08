import unittest

from learning_web.model_clients import MockLearningModels, parse_readiness_json
from learning_web.planner_clients import MockPlannerClient
from learning_web.service import LearningDemoService


class LearningWebServiceTest(unittest.TestCase):
    def test_parse_readiness_json_accepts_fenced_json(self):
        parsed = parse_readiness_json('```json\n{"ready": false, "reason": "缺少时间", "missing": ["可投入时间"]}\n```')

        self.assertFalse(parsed["ready"])
        self.assertEqual(parsed["missing"], ["可投入时间"])

    def test_parse_readiness_json_falls_back_on_bad_json(self):
        parsed = parse_readiness_json("信息还不够")

        self.assertFalse(parsed["ready"])
        self.assertIn("无法解析", parsed["reason"])
        self.assertEqual(parsed["missing"], [])

    def test_parse_readiness_json_treats_string_false_as_false(self):
        parsed = parse_readiness_json('{"ready": "false", "reason": "还缺时间", "missing": []}')

        self.assertFalse(parsed["ready"])
        self.assertEqual(parsed["reason"], "还缺时间")

    def test_start_returns_first_question(self):
        service = LearningDemoService(models=MockLearningModels(questions=["你有什么基础？"]))

        result = service.start("我想学 Python")

        self.assertEqual(result["status"], "asking")
        self.assertEqual(result["assistant_message"], "你有什么基础？")
        self.assertEqual(result["turn_count"], 0)
        self.assertIn("info_summary", result)
        self.assertTrue(any(item["key"] == "learning_goal" for item in result["info_summary"]))

    def test_start_response_includes_initial_timeline(self):
        service = LearningDemoService(models=MockLearningModels(questions=["你有什么基础？"]))

        result = service.start("我想学 CV")

        self.assertIn("timeline", result)
        self.assertEqual(len(result["timeline"]), 1)
        self.assertEqual(result["timeline"][0]["turn"], 0)
        self.assertEqual(result["timeline"][0]["event_type"], "session_start")

    def test_planner_ready_decision_stops_question_loop(self):
        service = LearningDemoService(
            models=MockLearningModels(
                questions=["你有什么基础？", "这个问题不应该再出现"],
                readiness=[{"ready": False, "reason": "旧判断还不够", "missing": ["学习方向"]}],
            ),
            planner=MockPlannerClient(decisions=[{"next_action": "ready", "ready_reason": "用户是新手且不知道方向"}]),
        )
        service.start("我想学CV")

        result = service.answer("我是小白，也不知道方向")

        self.assertEqual(result["status"], "ready")
        self.assertIn("用户是新手", result["readiness"]["reason"])
        self.assertNotEqual(result["assistant_message"], "这个问题不应该再出现")

    def test_followup_learning_request_restarts_after_greeting(self):
        service = LearningDemoService(
            models=MockLearningModels(questions=["你想了解些什么呢？", "你之前有过编程经验吗？"])
        )
        service.start("你好")

        result = service.answer("想学CV")

        self.assertEqual(result["status"], "asking")
        self.assertEqual(result["mode"], "education_plan")
        self.assertEqual(result["turn_count"], 0)
        self.assertEqual(service.state.user_input, "想学CV")
        self.assertEqual(result["assistant_message"], "你之前有过编程经验吗？")

    def test_planner_updates_slots_and_guides_next_question_goal(self):
        service = LearningDemoService(
            models=MockLearningModels(),
            planner=MockPlannerClient(
                decisions=[
                    {
                        "next_action": "ask",
                        "next_question_goal": "确认是否愿意从看图识物小练习开始",
                        "slot_updates": [
                            {"slot": "已有基础", "status": "collected", "value": "新手"},
                            {"slot": "可投入时间", "status": "collected", "value": "每天一小时"},
                        ],
                        "do_not_ask": ["不要问图像处理或目标检测方向"],
                    }
                ]
            ),
        )
        service.start("我想学CV")

        result = service.answer("我是小白，但一天一小时")

        self.assertEqual(result["status"], "asking")
        self.assertIn("看图识物", result["assistant_message"])
        self.assertEqual(service.state.slot_states["已有基础"]["value"], "新手")
        self.assertIn("不要问图像处理", service.state.do_not_ask[0])

    def test_answer_continues_when_not_ready(self):
        service = LearningDemoService(
            models=MockLearningModels(
                questions=["你有什么基础？", "每周能学多久？"],
                readiness=[{"ready": False, "reason": "缺少时间", "missing": ["可投入时间"]}],
            )
        )
        service.start("我想学 Python")

        result = service.answer("零基础。")

        self.assertEqual(result["status"], "asking")
        self.assertEqual(result["assistant_message"], "每周能学多久？")
        self.assertEqual(result["turn_count"], 1)
        by_key = {item["key"]: item for item in result["info_summary"]}
        self.assertEqual(by_key["time_budget"]["status"], "missing")

    def test_answer_marks_ready_when_judge_is_ready(self):
        service = LearningDemoService(
            models=MockLearningModels(
                questions=["你有什么基础？"],
                readiness=[{"ready": True, "reason": "足够", "missing": []}],
            )
        )
        service.start("我想学 Python")

        result = service.answer("零基础，每周 5 小时。")

        self.assertEqual(result["status"], "ready")
        self.assertIn("了解得差不多", result["assistant_message"])
        self.assertEqual(result["turn_count"], 1)

    def test_answer_does_not_accept_ready_before_min_turns(self):
        service = LearningDemoService(
            models=MockLearningModels(
                questions=["你有什么基础？", "每周能学多久？"],
                readiness=[{"ready": True, "reason": "过早", "missing": []}],
            ),
            min_turns=2,
        )
        service.start("我想学 Python")

        result = service.answer("零基础。")

        self.assertEqual(result["status"], "asking")
        self.assertEqual(result["assistant_message"], "每周能学多久？")
        self.assertEqual(result["turn_count"], 1)

    def test_answer_forces_ready_at_max_turns(self):
        service = LearningDemoService(
            models=MockLearningModels(
                questions=["你有什么基础？"],
                readiness=[{"ready": False, "reason": "还缺很多", "missing": ["可投入时间"]}],
            ),
            max_turns=1,
        )
        service.start("我想学 Python")

        result = service.answer("零基础。")

        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["turn_count"], 1)

    def test_novice_repeated_unknown_answers_force_ready_instead_of_looping(self):
        service = LearningDemoService(
            models=MockLearningModels(
                questions=[
                    "你对计算机视觉已经有了一些了解，还是完全新手呢？",
                    "你希望先从哪个方面开始学习，比如图像处理或者目标检测？",
                    "那你平时有空闲时间吗？比如每天能花多少时间在学习上？",
                    "那你更倾向于通过视频教程、书籍阅读还是实践项目来学习呢？",
                    "那你希望通过项目实现什么样的具体成果呢？",
                    "这个问题不应该再出现",
                ],
                readiness=[
                    {"ready": False, "reason": "还缺方向", "missing": ["学习方向"]},
                    {"ready": False, "reason": "还缺时间", "missing": ["可投入时间"]},
                    {"ready": False, "reason": "还缺偏好", "missing": ["学习偏好"]},
                    {"ready": False, "reason": "还缺成果", "missing": ["目标成果"]},
                    {"ready": False, "reason": "还缺成果", "missing": ["目标成果"]},
                ],
            )
        )
        service.start("我想学CV")
        self.assertEqual(service.answer("新手")["status"], "asking")
        self.assertEqual(service.answer("我也不知道，你说的这些我都不知道是啥")["status"], "asking")
        self.assertEqual(service.answer("一天一小时")["status"], "asking")
        self.assertEqual(service.answer("项目")["status"], "asking")

        result = service.answer("不知道")

        self.assertEqual(result["status"], "ready")
        self.assertIn("不知道", result["readiness"]["reason"])
        self.assertNotEqual(result["assistant_message"], "这个问题不应该再出现")

    def test_general_adaptive_ready_message_uses_dynamic_output_label(self):
        service = LearningDemoService(
            models=MockLearningModels(
                questions=["这次更看重预算还是体验？"],
                readiness=[{"ready": True, "reason": "足够", "missing": []}],
            )
        )
        service.start("帮我规划一次 5 天日本旅行")

        result = service.answer("日本，5 天，预算一万以内。")

        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["final_output_label"], "个性化旅行方案")
        self.assertIn("个性化旅行方案", result["assistant_message"])
        self.assertNotIn("学习方案", result["assistant_message"])

    def test_finalize_generates_final_answer(self):
        service = LearningDemoService(models=MockLearningModels(questions=["你有什么基础？"], final_answer="最终方案文本"))
        service.start("我想学 Python")
        service.answer("零基础。")

        result = service.finalize()

        self.assertEqual(result["status"], "final")
        self.assertEqual(result["final_answer"], "最终方案文本")
        self.assertIn("roadmap", result)
        self.assertTrue(result["roadmap"])
        self.assertIn("learning_graph", result)
        self.assertTrue(result["learning_graph"]["nodes"])
        self.assertTrue(result["learning_graph"]["edges"])
        self.assertIn("visual_view", result)
        self.assertEqual(result["visual_view"]["type"], "semantic_learning_route")
        self.assertTrue(result["visual_view"]["profile"]["fields"])


    def test_finalize_roadmap_links_collected_profile_to_execution_flow(self):
        final_answer = """# 个性化学习方案
## 阶段 1：口语激活
- 每天做 15 分钟跟读
- 检查点：能完成 1 分钟自我介绍
## 阶段 2：场景交流
- 围绕日常话题进行问答
"""
        service = LearningDemoService(
            models=MockLearningModels(questions=["你有什么基础？"], final_answer=final_answer)
        )
        service.start("我想学英语")
        service.answer("高中学过，每天一小时，喜欢和外国人交流。")

        result = service.finalize()

        first = result["roadmap"][0]
        self.assertIn("user_state", first)
        self.assertIn("next_condition", first)
        self.assertTrue(any("每天一小时" in item for item in first["user_state"]))
        self.assertTrue(any("高中学过" in item for item in first["user_state"]))
        self.assertIn("1 分钟自我介绍", first["next_condition"])

    def test_finalize_allows_user_to_end_early_with_pending_question(self):
        service = LearningDemoService(models=MockLearningModels(questions=["你有什么基础？"], final_answer="提前方案"))
        service.start("我想学 Python")

        result = service.finalize()

        self.assertEqual(result["status"], "final")
        self.assertEqual(result["final_answer"], "提前方案")
        self.assertIsNone(service.state.pending_question)

    def test_general_adaptive_mock_finalize_uses_dynamic_output_label(self):
        service = LearningDemoService(models=MockLearningModels(questions=["这次更看重预算还是体验？"]))
        service.start("帮我规划一次 5 天日本旅行")
        service.answer("日本，5 天，预算一万以内。")

        result = service.finalize()

        self.assertEqual(result["final_output_label"], "个性化旅行方案")
        self.assertIn("个性化旅行方案", result["final_answer"])
        self.assertNotIn("学习方案", result["final_answer"])

    def test_planner_slots_drive_info_summary(self):
        service = LearningDemoService(
            models=MockLearningModels(),
            planner=MockPlannerClient(
                decisions=[
                    {
                        "next_action": "ask",
                        "next_question_goal": "确认是否愿意从看图识物小练习开始",
                        "slot_updates": [
                            {"slot": "已有基础", "status": "collected", "value": "新手"},
                            {"slot": "可投入时间", "status": "collected", "value": "每天一小时"},
                        ],
                        "inferred_updates": [
                            {"slot": "学习阶段", "status": "inferred", "value": "入门探索"}
                        ],
                        "missing": ["设备环境"],
                    }
                ]
            ),
        )
        service.start("我想学CV")

        result = service.answer("我是小白，但一天一小时")
        by_label = {item["label"]: item for item in result["info_summary"]}

        self.assertEqual(by_label["已有基础"]["value"], "新手")
        self.assertEqual(by_label["可投入时间"]["value"], "每天一小时")
        self.assertEqual(by_label["学习阶段"]["status"], "inferred")
        self.assertEqual(by_label["设备环境"]["status"], "missing")

    def test_cv_career_novice_context_forces_ready_by_fourth_answer(self):
        service = LearningDemoService(
            models=MockLearningModels(
                questions=[
                    "你对计算机视觉感兴趣是想从事相关工作还是只是想了解一下这个领域呢？",
                    "你希望从现在开始多久内看到一些进展？",
                    "你希望每天投入多少时间在学习上呢？",
                    "你之前提到希望一个月内看到一些进展，有什么具体的目标或者想要学习的内容吗？",
                    "这个问题不应该再出现",
                ],
                readiness=[{"ready": False, "reason": "旧判断还想继续问", "missing": ["具体技术概念"]}] * 10,
            ),
            planner=MockPlannerClient(
                decisions=[
                    {"next_action": "ask", "next_question_goal": "确认职业目标"},
                    {"next_action": "ask", "next_question_goal": "确认期限"},
                    {"next_action": "ask", "next_question_goal": "确认每天时间"},
                    {"next_action": "ask", "next_question_goal": "继续让用户选择基础概念"},
                ]
            ),
        )
        service.start("想学CV")
        self.assertEqual(service.answer("想从事相关工作")["status"], "asking")
        self.assertEqual(service.answer("一个月吧")["status"], "asking")
        self.assertEqual(service.answer("1h左右")["status"], "asking")

        result = service.answer("没有，不太了解这方面的知识。")

        self.assertEqual(result["status"], "ready")
        self.assertIn("新手", result["readiness"]["reason"])
        self.assertNotEqual(result["assistant_message"], "这个问题不应该再出现")

    def test_forced_ready_runs_before_planner_when_novice_loop_has_enough_context(self):
        service = LearningDemoService(
            models=MockLearningModels(
                questions=[
                    "你之前有过编程经验吗？",
                    "你大概有多少时间可以用来学习CV呢？",
                    "你对计算机视觉具体感兴趣的是哪方面呢？",
                    "你对计算机视觉有哪些初步的想法或者好奇的地方呢？",
                    "那你对图像处理的具体操作感兴趣吗？",
                    "你有没有试过安装一个简单的开发环境？",
                    "这个问题不应该再出现",
                ],
                readiness=[{"ready": False, "reason": "旧判断还想继续问", "missing": ["方向"]}] * 10,
            ),
            planner=MockPlannerClient(
                decisions=[
                    {"next_action": "ask", "next_question_goal": "继续问方向"},
                    {"next_action": "ask", "next_question_goal": "继续问时间"},
                    {"next_action": "ask", "next_question_goal": "继续问兴趣"},
                    {"next_action": "ask", "next_question_goal": "继续问操作"},
                    {"next_action": "ask", "next_question_goal": "继续问环境"},
                    {"next_action": "ask", "next_question_goal": "继续问概念"},
                ]
            ),
        )
        service.start("我想学CV")
        self.assertEqual(service.answer("没有")["status"], "asking")
        self.assertEqual(service.answer("1小时")["status"], "asking")
        self.assertEqual(service.answer("没有")["status"], "asking")
        self.assertEqual(service.answer("感觉图像处理很厉害，但是不知道什么原理")["status"], "asking")

        result = service.answer("我不太清楚你说的这些是什么，但是应该还好")

        self.assertEqual(result["status"], "ready")
        self.assertIn("新手", result["readiness"]["reason"])
        self.assertNotEqual(result["assistant_message"], "这个问题不应该再出现")


if __name__ == "__main__":
    unittest.main()
