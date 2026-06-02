import unittest

from scripts.evaluate_outputs import evaluate_answer_record, summarize_evaluations
from scripts.label_rewards import label_dialogue
from scripts.prepare_rl_data import build_environment
from scripts.simulate_dialogues import generate_api_dialogue, generate_local_dialogue, parse_dialogue_response


def sample_task():
    return {
        "id": "edu_000001",
        "task_type": "skill_learning",
        "domain": "programming",
        "difficulty": "beginner",
        "o": "为学习者制定个性化 Python 入门学习计划。",
        "i": "我想学 Python，但不知道怎么开始。",
        "p": "大一学生；有一点 C 语言基础；每周 6 小时；偏好项目式学习；容易在纯语法学习中失去兴趣。",
        "s": "输出应包含阶段性学习目标、每周学习安排、项目建议、进度检查点、难度适配方式。",
        "profile_fields": {
            "learner_background": "大一学生",
            "prior_knowledge": "有一点 C 语言基础",
            "time_budget": "每周 6 小时",
            "learning_preference": "偏好项目式学习",
            "constraints": "容易在纯语法学习中失去兴趣",
        },
        "output_requirements": [
            "包含阶段性学习目标",
            "包含每周学习安排",
            "包含项目建议",
            "包含进度检查点",
            "包含难度适配方式",
        ],
        "metadata": {"language": "zh", "source": "synthetic", "split": "dev"},
    }


class PipelineTest(unittest.TestCase):
    def test_build_environment_creates_visible_hidden_and_indexed_evidence(self):
        env = build_environment(sample_task())

        self.assertEqual(env["id"], "edu_000001")
        self.assertEqual(env["split"], "dev")
        self.assertEqual(env["visible"]["objective"], sample_task()["o"])
        self.assertEqual(env["visible"]["user_input"], sample_task()["i"])
        self.assertEqual(env["hidden"]["profile"], sample_task()["p"])
        self.assertEqual(env["hidden"]["output_spec"], sample_task()["s"])
        self.assertEqual(env["evidence_items"][0]["index"], 0)
        self.assertEqual(env["evidence_items"][0]["kind"], "profile_field")
        self.assertTrue(any(item["kind"] == "output_requirement" for item in env["evidence_items"]))

    def test_build_environment_can_split_profile_fields_into_subslots(self):
        task = sample_task()
        task["profile_fields"] = {
            "constraints": "害怕背单词，容易放弃",
            "learning_goal": "掌握问路、点餐、购物",
        }
        task["output_requirements"] = []

        env = build_environment(task, profile_granularity="subslot")

        self.assertEqual(
            [(item["key"], item["text"], item.get("parent_key")) for item in env["evidence_items"]],
            [
                ("constraints", "害怕背单词", "constraints"),
                ("constraints", "容易放弃", "constraints"),
                ("learning_goal", "掌握问路", "learning_goal"),
                ("learning_goal", "点餐", "learning_goal"),
                ("learning_goal", "购物", "learning_goal"),
            ],
        )
        self.assertEqual([item["index"] for item in env["evidence_items"]], [0, 1, 2, 3, 4])


    def test_build_environment_can_use_askable_output_preferences_as_evidence(self):
        task = sample_task()
        task["askable_output_preferences"] = [
            {"key": "plan_granularity", "text": "希望计划细化到每日任务。"},
            "希望最终方案用表格呈现。",
        ]

        env = build_environment(task, output_evidence_mode="askable")
        output_items = [item for item in env["evidence_items"] if item["kind"] != "profile_field"]

        self.assertEqual([item["kind"] for item in output_items], ["askable_output_preference", "askable_output_preference"])
        self.assertEqual(output_items[0]["key"], "plan_granularity")
        self.assertEqual(output_items[1]["key"], "preference_1")
        self.assertFalse(any(item["kind"] == "output_requirement" for item in env["evidence_items"]))

    def test_build_environment_can_exclude_output_side_evidence(self):
        env = build_environment(sample_task(), output_evidence_mode="none")

        self.assertTrue(env["evidence_items"])
        self.assertTrue(all(item["kind"] == "profile_field" for item in env["evidence_items"]))

    def test_generate_local_dialogue_respects_turn_limit_and_uses_evidence(self):
        env = build_environment(sample_task())
        dialogue = generate_local_dialogue(env, max_turns=3)

        self.assertEqual(dialogue["id"], "edu_000001")
        self.assertEqual(len(dialogue["turns"]), 3)
        self.assertEqual(dialogue["turns"][0]["source_evidence_indices"], [0])
        self.assertIn("大一学生", dialogue["turns"][0]["answer"])

    def test_parse_dialogue_response_accepts_fenced_json(self):
        parsed = parse_dialogue_response(
            """```json
{"turns": [{"question": "你的基础是什么？", "answer": "有一点 C 语言基础", "source_evidence_indices": [1]}], "stopped": false}
```"""
        )

        self.assertEqual(parsed["turns"][0]["source_evidence_indices"], [1])
        self.assertFalse(parsed["stopped"])

    def test_generate_api_dialogue_uses_injected_chat_client(self):
        env = build_environment(sample_task())

        def fake_chat(config, messages):
            self.assertEqual(config["model"], "fake-model")
            self.assertIn("我想学 Python", messages[-1]["content"])
            self.assertIn("有一点 C 语言基础", messages[-1]["content"])
            return '{"turns": [{"question": "你现在的基础是什么？", "answer": "有一点 C 语言基础", "source_evidence_indices": [1]}], "stopped": false}'

        dialogue = generate_api_dialogue(
            env,
            {"base_url": "https://example.test/chat/completions", "api_key": "secret", "model": "fake-model"},
            max_turns=5,
            chat_fn=fake_chat,
        )

        self.assertEqual(dialogue["id"], "edu_000001")
        self.assertEqual(dialogue["turns"][0]["source_evidence_indices"], [1])

    def test_label_dialogue_assigns_binary_rewards_and_coverage(self):
        env = build_environment(sample_task())
        dialogue = {
            "id": "edu_000001",
            "turns": [
                {"question": "你的学习基础是什么？", "answer": "我有一点 C 语言基础。"},
                {"question": "你喜欢什么方式？", "answer": "我偏好项目式学习。"},
                {"question": "今天天气如何？", "answer": "这个和学习计划无关。"},
            ],
        }

        labeled = label_dialogue(env, dialogue)

        self.assertEqual([turn["reward"] for turn in labeled["turns"]], [1, 1, 0])
        self.assertIn("prior_knowledge", labeled["covered_profile_fields"])
        self.assertIn("learning_preference", labeled["covered_profile_fields"])
        self.assertEqual(labeled["reward_sum"], 2)

    def test_evaluate_answer_record_and_summary(self):
        env = build_environment(sample_task())
        answer_record = {
            "id": "edu_000001",
            "answer": "方案包含阶段性学习目标、每周学习安排和项目建议。",
        }

        result = evaluate_answer_record(env, answer_record)
        summary = summarize_evaluations([result])

        self.assertEqual(result["covered_count"], 3)
        self.assertEqual(result["total_requirements"], 5)
        self.assertAlmostEqual(result["coverage"], 0.6)
        self.assertAlmostEqual(summary["mean_coverage"], 0.6)

    def test_evaluate_answer_record_matches_keyword_paraphrases(self):
        task = sample_task()
        task["output_requirements"] = [
            "每日微学习安排",
            "实用情境对话清单",
            "基础语法速查卡和自测小任务",
        ]
        env = build_environment(task)
        answer_record = {
            "id": "edu_000001",
            "answer": (
                "每天安排 30 分钟学习任务，围绕点餐、问路和购物等对话场景练习，"
                "并附上语法速查表与每周自测。"
            ),
        }

        result = evaluate_answer_record(env, answer_record)

        self.assertEqual(result["covered_count"], 3)
        self.assertEqual(result["total_requirements"], 3)
        self.assertAlmostEqual(result["coverage"], 1.0)

    def test_evaluate_answer_record_does_not_match_generic_advice_to_parent_guidance(self):
        task = sample_task()
        task["output_requirements"] = ["家长指导建议"]
        env = build_environment(task)
        answer_record = {
            "id": "edu_000001",
            "answer": "方案提供学习建议和复习计划。",
        }

        result = evaluate_answer_record(env, answer_record)

        self.assertEqual(result["covered_count"], 0)
        self.assertEqual(result["total_requirements"], 1)


if __name__ == "__main__":
    unittest.main()
