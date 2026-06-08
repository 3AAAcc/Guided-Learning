import unittest

from learning_web.dialogue_state import DialogueState
from learning_web.info_summary import summarize_collected_info


class LearningWebInfoSummaryTest(unittest.TestCase):
    def test_summary_marks_goal_time_and_prior_knowledge_from_dialogue(self):
        state = DialogueState(user_input="我想学 Python，目标是做数据分析。")
        state.add_question("你现在有什么基础？")
        state.add_answer("学过一点 C，但 Python 零基础。")
        state.add_question("每周能学多久？")
        state.add_answer("每周大概 5 小时。")

        summary = summarize_collected_info(state)
        by_key = {item["key"]: item for item in summary}

        self.assertEqual(by_key["learning_goal"]["status"], "confirmed")
        self.assertIn("数据分析", by_key["learning_goal"]["value"])
        self.assertEqual(by_key["prior_knowledge"]["status"], "confirmed")
        self.assertIn("Python 零基础", by_key["prior_knowledge"]["value"])
        self.assertEqual(by_key["time_budget"]["status"], "confirmed")
        self.assertIn("每周大概 5 小时", by_key["time_budget"]["value"])

    def test_cv_goal_does_not_count_as_prior_c_language_knowledge(self):
        state = DialogueState(user_input="我想学CV")

        summary = summarize_collected_info(state)
        by_key = {item["key"]: item for item in summary}

        self.assertEqual(by_key["learning_goal"]["status"], "confirmed")
        self.assertEqual(by_key["prior_knowledge"]["status"], "missing")

    def test_summary_marks_readiness_missing_categories(self):
        state = DialogueState(user_input="我想学 Python。")
        state.readiness = {"ready": False, "reason": "缺少时间", "missing": ["可投入时间", "输出形式"]}

        summary = summarize_collected_info(state)
        by_key = {item["key"]: item for item in summary}

        self.assertEqual(by_key["time_budget"]["status"], "missing")
        self.assertEqual(by_key["output_preference"]["status"], "missing")

    def test_summary_uses_adaptive_schema_for_general_requests(self):
        state = DialogueState(user_input="帮我规划一次 5 天日本旅行。")
        state.mode = "general_adaptive"
        state.info_schema = [
            {"key": "destination", "label": "目的地", "description": "想去哪里"},
            {"key": "duration", "label": "时间", "description": "出行天数或日期"},
            {"key": "budget", "label": "预算", "description": "费用范围"},
        ]
        state.add_question("这次想去哪里，大概几天？")
        state.add_answer("日本，5 天，预算一万以内。")
        state.readiness = {"ready": False, "reason": "还缺同行人", "missing": ["同行人"]}

        summary = summarize_collected_info(state)
        by_key = {item["key"]: item for item in summary}

        self.assertEqual([item["label"] for item in summary], ["目的地", "时间", "预算", "同行人"])
        self.assertEqual(by_key["destination"]["status"], "confirmed")
        self.assertIn("日本", by_key["destination"]["value"])
        self.assertEqual(by_key["duration"]["status"], "confirmed")
        self.assertEqual(by_key["budget"]["status"], "confirmed")
        self.assertEqual(by_key["adaptive_missing_同行人"]["status"], "missing")

    def test_summary_prefers_planner_slot_states_when_available(self):
        state = DialogueState(user_input="我想学 CV")
        state.slot_states = {
            "已有基础": {"status": "confirmed", "value": "新手", "reason": "用户明确说明"},
            "可投入时间": {"status": "confirmed", "value": "每天一小时"},
            "学习阶段": {"status": "inferred", "value": "入门探索"},
        }
        state.readiness = {"ready": False, "reason": "还缺设备", "missing": ["设备环境"]}

        summary = summarize_collected_info(state)
        by_label = {item["label"]: item for item in summary}

        self.assertEqual([item["label"] for item in summary], ["已有基础", "可投入时间", "学习阶段", "设备环境"])
        self.assertEqual(by_label["已有基础"]["status"], "confirmed")
        self.assertEqual(by_label["已有基础"]["value"], "新手")
        self.assertEqual(by_label["学习阶段"]["status"], "inferred")
        self.assertEqual(by_label["设备环境"]["status"], "missing")

    def test_summary_makes_prior_knowledge_value_specific_when_planner_is_generic(self):
        state = DialogueState(user_input="我想学俄语")
        state.slot_states = {
            "已有基础": {"status": "confirmed", "value": "学过英语", "reason": "用户明确说明"},
            "学习目标": {"status": "confirmed", "value": "比赛中交流"},
        }

        summary = summarize_collected_info(state)
        by_label = {item["label"]: item for item in summary}

        self.assertEqual(by_label["已有基础"]["value"], "已有英语基础")

    def test_summary_adds_do_not_ask_items(self):
        state = DialogueState(user_input="我想学 CV")
        state.do_not_ask = ["不要再问专业技术方向"]

        summary = summarize_collected_info(state)

        self.assertTrue(any(item["status"] == "do_not_ask" for item in summary))
        self.assertTrue(any("专业技术方向" in item["value"] for item in summary))


if __name__ == "__main__":
    unittest.main()
