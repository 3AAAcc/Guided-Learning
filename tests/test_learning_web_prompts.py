import unittest

from learning_web.dialogue_state import DialogueState
from learning_web.prompts import (
    build_adaptive_schema_prompt,
    build_final_answer_prompt,
    build_planner_prompt,
    build_question_prompt,
    build_readiness_prompt,
    format_history,
)


class LearningWebPromptsTest(unittest.TestCase):
    def state_with_history(self):
        state = DialogueState(user_input="我想学 Python，帮我规划一下。")
        state.add_question("你现在有什么编程基础？")
        state.add_answer("学过一点 C，但没做过项目。")
        return state

    def test_format_history_uses_natural_dialogue_lines(self):
        text = format_history(self.state_with_history().history)

        self.assertIn("第1轮 Assistant 问：你现在有什么编程基础？", text)
        self.assertIn("第1轮 User 答：学过一点 C", text)

    def test_question_prompt_asks_one_question_and_not_final_plan(self):
        prompt = build_question_prompt(self.state_with_history(), max_turns=10)

        self.assertIn("主动信息收集助手", prompt)
        self.assertIn("我想学 Python", prompt)
        self.assertIn("学过一点 C", prompt)
        self.assertIn("只输出一个自然的追问", prompt)
        self.assertIn("不要输出最终方案", prompt)
        self.assertIn("不要重复询问", prompt)
        self.assertIn("承接用户上一句话", prompt)
        self.assertIn("避免像表单一样", prompt)

    def test_question_prompt_uses_readiness_missing_to_guide_next_question(self):
        state = self.state_with_history()
        state.readiness = {"ready": False, "reason": "还缺时间和输出形式", "missing": ["可投入时间", "输出形式"]}

        prompt = build_question_prompt(state, max_turns=10)

        self.assertIn("上一轮信息完整性判断", prompt)
        self.assertIn("还缺时间和输出形式", prompt)
        self.assertIn("可投入时间", prompt)
        self.assertIn("输出形式", prompt)
        self.assertIn("优先围绕这些缺口自然追问", prompt)

    def test_question_prompt_can_use_adaptive_general_schema(self):
        state = DialogueState(user_input="帮我规划一次 5 天日本旅行。")
        state.mode = "general_adaptive"
        state.task_label = "旅行规划"
        state.info_schema = [
            {"key": "destination", "label": "目的地", "description": "想去哪里"},
            {"key": "budget", "label": "预算", "description": "费用范围"},
        ]

        prompt = build_question_prompt(state, max_turns=10)

        self.assertIn("当前请求类型：旅行规划", prompt)
        self.assertIn("目的地", prompt)
        self.assertIn("预算", prompt)
        self.assertIn("不要强行套用学习规划措辞", prompt)

    def test_final_answer_prompt_uses_general_output_when_not_education(self):
        state = DialogueState(user_input="帮我规划一次 5 天日本旅行。")
        state.mode = "general_adaptive"
        state.task_label = "旅行规划"
        state.final_output_label = "个性化旅行方案"

        prompt = build_final_answer_prompt(state)

        self.assertIn("个性化旅行方案", prompt)
        self.assertIn("不要写成学习方案", prompt)

    def test_question_prompt_treats_novice_unknown_as_information(self):
        state = DialogueState(user_input="我想学CV")
        state.add_question("你对计算机视觉已经有了一些了解，还是完全新手呢？")
        state.add_answer("新手")
        state.add_question("你希望先从哪个方面开始学习，比如图像处理或者目标检测？")
        state.add_answer("我也不知道，你说的这些我都不知道是啥")
        state.readiness = {"ready": False, "reason": "用户不了解方向", "missing": ["可投入时间"]}

        prompt = build_question_prompt(state, max_turns=10)

        self.assertIn("用户说不知道、不清楚或看不懂选项时，这本身就是有效信息", prompt)
        self.assertIn("不要继续要求新手选择专业方向、项目成果或能力等级", prompt)
        self.assertIn("入门探索型方案", prompt)

    def test_question_prompt_forbids_asking_novices_to_choose_technical_concepts(self):
        state = DialogueState(user_input="想学CV")
        state.add_question("你希望每天投入多少时间在学习上呢？")
        state.add_answer("1h左右")
        state.add_question("有什么具体目标或者想要学习的内容吗？")
        state.add_answer("没有，不太了解这方面的知识。")
        state.readiness = {"ready": False, "reason": "用户是新手", "missing": ["基础概念"]}

        prompt = build_question_prompt(state, max_turns=5)

        self.assertIn("不要问用户希望先从哪些基础概念或技术概念开始", prompt)
        self.assertIn("由助手替新手选择合理的入门起点", prompt)
        self.assertIn("当前最多允许 5 轮澄清", prompt)

    def test_all_model_prompts_constrain_outputs_to_chinese(self):
        state = self.state_with_history()

        planner_prompt = build_planner_prompt(state, min_turns=1, max_turns=5)
        question_prompt = build_question_prompt(state, max_turns=5)
        readiness_prompt = build_readiness_prompt(state, min_turns=1, max_turns=5)
        schema_prompt = build_adaptive_schema_prompt("帮我规划一次旅行")

        self.assertIn("JSON 中所有字符串值必须使用简体中文", planner_prompt)
        self.assertIn("必须使用简体中文", question_prompt)
        self.assertIn("reason 和 missing 必须使用简体中文", readiness_prompt)
        self.assertIn("标签、描述和值必须使用简体中文", schema_prompt)

    def test_final_answer_prompt_requires_simplified_chinese_output(self):
        prompt = build_final_answer_prompt(self.state_with_history())

        self.assertIn("必须全程使用简体中文", prompt)
        self.assertIn("不要输出英文段落、英文标题或英文解释", prompt)
        self.assertIn("英文缩写或专有名词可以保留", prompt)
        self.assertIn("不要输出思考过程、分析过程、草稿", prompt)
        self.assertIn("不要展示任何中间思考", prompt)

    def test_final_answer_prompt_handles_unknown_direction_for_novices(self):
        state = DialogueState(user_input="我想学CV")
        state.add_question("你有什么基础？")
        state.add_answer("新手")
        state.add_question("想做什么项目成果？")
        state.add_answer("不知道")

        prompt = build_final_answer_prompt(state)

        self.assertIn("如果用户是新手且不知道方向或成果", prompt)
        self.assertIn("入门探索路径", prompt)

    def test_readiness_prompt_requests_strict_json(self):
        prompt = build_readiness_prompt(self.state_with_history(), min_turns=1, max_turns=10)

        self.assertIn('"ready"', prompt)
        self.assertIn('"missing"', prompt)
        self.assertIn("只输出 JSON", prompt)
        self.assertIn("如果继续追问会明显重复", prompt)

    def test_final_answer_prompt_uses_collected_facts(self):
        prompt = build_final_answer_prompt(self.state_with_history())

        self.assertIn("最终的个性化学习方案", prompt)
        self.assertIn("用户原始需求", prompt)
        self.assertIn("学过一点 C", prompt)
        self.assertIn("不要继续提问", prompt)


if __name__ == "__main__":
    unittest.main()
