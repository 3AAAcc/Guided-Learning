import unittest

from learning_web.dialogue_state import DialogueState
from learning_web.explainers import build_assistant_explanation, build_explanation_event, normalize_profile_status


class LearningWebExplainersTest(unittest.TestCase):
    def test_normalize_profile_status_maps_planner_statuses(self):
        self.assertEqual(normalize_profile_status("collected"), "confirmed")
        self.assertEqual(normalize_profile_status("inferred"), "inferred")
        self.assertEqual(normalize_profile_status("missing"), "missing")
        self.assertEqual(normalize_profile_status("do_not_ask"), "do_not_ask")
        self.assertEqual(normalize_profile_status("unknown"), "missing")

    def test_build_explanation_event_uses_safe_summary_not_chain_of_thought(self):
        state = DialogueState(user_input="我想学CV")
        state.add_question("你有什么目标？")
        state.add_answer("想以后从事相关工作，但现在不了解")
        state.slot_states = {
            "学习目标": {"status": "collected", "value": "从事相关工作", "source": "用户回答", "reason": "明确目标"},
            "学习阶段": {"status": "inferred", "value": "入门探索", "reason": "用户不了解方向"},
        }
        state.do_not_ask = ["不要再问专业技术方向"]
        state.next_question_goal = "确认每天可投入时间"

        event = build_explanation_event(state, event_type="profile_update")

        self.assertEqual(event["turn"], 1)
        self.assertEqual(event["event_type"], "profile_update")
        self.assertIn("学习目标", event["confirmed"])
        self.assertIn("学习阶段", event["inferred"])
        self.assertIn("不要再问专业技术方向", event["do_not_ask"])
        self.assertEqual(event["next_question_goal"], "确认每天可投入时间")
        serialized = str(event).lower()
        self.assertNotIn("thinking process", serialized)
        self.assertNotIn("chain-of-thought", serialized)

    def test_build_explanation_event_falls_back_to_visible_info_summary(self):
        state = DialogueState(user_input="我想刷 LeetCode 找工作，C++ 有基础")
        state.add_question("你每天能投入多久？")
        state.add_answer("每天 3 小时，主要困难是想不清楚题目怎么拆解")
        state.readiness = {"ready": False, "reason": "还缺偏好", "missing": ["学习偏好"]}

        event = build_explanation_event(state, event_type="profile_update")

        self.assertIn("学习目标", event["confirmed"])
        self.assertIn("已有基础", event["confirmed"])
        self.assertIn("可投入时间", event["confirmed"])
        self.assertIn("学习限制", event["confirmed"])
        self.assertIn("学习偏好", event["missing"])
        self.assertNotEqual(event["summary"], "已记录用户回答，并继续判断还需要补充哪些信息。")

    def test_build_assistant_explanation_prefers_next_question_goal(self):
        event = {
            "summary": "已记录目标偏就业。",
            "missing": ["可投入时间"],
            "next_question_goal": "确认学习节奏",
        }

        text = build_assistant_explanation(event, status="asking")

        self.assertIn("已记录目标偏就业", text)
        self.assertIn("确认学习节奏", text)
        self.assertNotIn("思维链", text)


if __name__ == "__main__":
    unittest.main()
