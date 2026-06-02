import unittest

from scripts.oracle_client import (
    build_oracle_messages,
    oracle_answer_question,
    parse_oracle_response,
    validate_evidence_indices,
)


def sample_env():
    return {
        "id": "edu_000001",
        "visible": {
            "objective": "为学习者制定个性化 Python 入门学习计划。",
            "user_input": "我想学 Python，但不知道怎么开始。",
        },
        "hidden": {
            "profile": "大一学生；有一点 C 语言基础；每周 6 小时。",
            "output_spec": "输出应包含阶段性学习目标。",
        },
        "evidence_items": [
            {"index": 0, "kind": "profile_field", "key": "learner_background", "text": "大一学生"},
            {"index": 1, "kind": "profile_field", "key": "prior_knowledge", "text": "有一点 C 语言基础"},
            {"index": 2, "kind": "profile_field", "key": "time_budget", "text": "每周 6 小时"},
        ],
    }


class OracleClientTest(unittest.TestCase):
    def test_build_oracle_messages_contains_hidden_evidence_and_question(self):
        messages = build_oracle_messages(
            sample_env(),
            question="你现在有什么编程基础？",
            history=[{"question": "你是什么身份？", "answer": "大一学生。"}],
        )
        content = messages[-1]["content"]

        self.assertIn("你现在有什么编程基础", content)
        self.assertIn("有一点 C 语言基础", content)
        self.assertIn("大一学生", content)
        self.assertIn("source evidence", content.lower())
        self.assertIn("JSON", content)

    def test_build_oracle_messages_requires_user_facts_not_advice(self):
        messages = build_oracle_messages(sample_env(), question="你有什么学习目标？", history=[])
        content = messages[-1]["content"]

        self.assertIn("扮演用户本人", content)
        self.assertIn("只回答事实", content)
        self.assertIn("不要给建议", content)
        self.assertIn("不要替 Assistant 制定方案", content)
        self.assertIn("不要出现“建议”“应该”“适合”“可以学习”等指导性表达", content)

    def test_parse_oracle_response_accepts_fenced_json(self):
        parsed = parse_oracle_response(
            """```json
{"answer": "我有一点 C 语言基础。", "evidence_indices": [1]}
```"""
        )

        self.assertEqual(parsed["answer"], "我有一点 C 语言基础。")
        self.assertEqual(parsed["evidence_indices"], [1])

    def test_validate_evidence_indices_drops_invalid_indices(self):
        valid = validate_evidence_indices([1, 99, "2", -1], sample_env())

        self.assertEqual(valid, [1])

    def test_oracle_answer_question_uses_injected_chat_client(self):
        def fake_chat(config, messages):
            self.assertEqual(config["model"], "fake-model")
            self.assertIn("你现在有什么编程基础", messages[-1]["content"])
            return '{"answer": "我有一点 C 语言基础。", "evidence_indices": [1]}'

        result = oracle_answer_question(
            sample_env(),
            question="你现在有什么编程基础？",
            history=[],
            config={"base_url": "https://example.test/chat/completions", "api_key": "secret", "model": "fake-model"},
            chat_fn=fake_chat,
        )

        self.assertEqual(result["answer"], "我有一点 C 语言基础。")
        self.assertEqual(result["evidence_indices"], [1])

    def test_oracle_answer_question_allows_no_hidden_evidence(self):
        def fake_chat(config, messages):
            return '{"answer": "这个问题在已知隐藏信息中没有对应内容。", "evidence_indices": []}'

        result = oracle_answer_question(
            sample_env(),
            question="你喜欢什么颜色？",
            history=[],
            config={"base_url": "https://example.test/chat/completions", "api_key": "secret", "model": "fake-model"},
            chat_fn=fake_chat,
        )

        self.assertEqual(result["evidence_indices"], [])
        self.assertTrue(result["answer"])


if __name__ == "__main__":
    unittest.main()
