import unittest

from learning_web.dialogue_state import DialogueState
from learning_web.planner_clients import MockPlannerClient, TextGeneratorPlannerClient, parse_planner_decision_json
from learning_web.prompts import build_question_prompt


class LearningWebPlannerTest(unittest.TestCase):
    def test_parse_planner_decision_accepts_fenced_json_and_normalizes_lists(self):
        text = '```json\n{"next_action":"ask","next_question_goal":"确认时间","slot_updates":[{"slot":"已有基础","status":"collected","value":"新手"}],"do_not_ask":["不要问专业方向"]}\n```'

        decision = parse_planner_decision_json(text)

        self.assertEqual(decision["next_action"], "ask")
        self.assertEqual(decision["next_question_goal"], "确认时间")
        self.assertEqual(decision["slot_updates"][0]["slot"], "已有基础")
        self.assertEqual(decision["do_not_ask"], ["不要问专业方向"])

    def test_mock_planner_can_return_scripted_decision(self):
        planner = MockPlannerClient(decisions=[{"next_action": "ready", "ready_reason": "足够"}])
        state = DialogueState(user_input="我想学CV")

        decision = planner.plan(state, min_turns=1, max_turns=10)

        self.assertEqual(decision["next_action"], "ready")
        self.assertEqual(decision["ready_reason"], "足够")

    def test_question_prompt_includes_planner_goal_and_do_not_ask(self):
        state = DialogueState(user_input="我想学CV")
        state.next_question_goal = "确认是否愿意从看图识物小练习开始"
        state.do_not_ask = ["不要再问图像处理或目标检测方向", "不要问具体项目成果"]
        state.slot_states = {"已有基础": {"status": "collected", "value": "新手"}}

        prompt = build_question_prompt(state)

        self.assertIn("确认是否愿意从看图识物小练习开始", prompt)
        self.assertIn("不要再问图像处理或目标检测方向", prompt)
        self.assertIn("已有基础", prompt)
        self.assertIn("新手", prompt)

    def test_text_generator_planner_uses_injected_generator(self):
        planner = TextGeneratorPlannerClient(lambda prompt: '{"next_action":"ready","ready_reason":"复用本地模型"}')

        decision = planner.plan(DialogueState(user_input="我想学CV"))

        self.assertEqual(decision["next_action"], "ready")
        self.assertEqual(decision["ready_reason"], "复用本地模型")


if __name__ == "__main__":
    unittest.main()
