import unittest

from scripts.local_model_oracle import LocalModelOracle, parse_local_oracle_response


class FakeInputs(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 9

    def __call__(self, text, return_tensors=None):
        self.last_text = text
        return FakeInputs({"input_ids": [[1, 2, 3]]})

    def decode(self, tokens, skip_special_tokens=True):
        return '{"answer": "零英语基础", "evidence_indices": [1]}'


class FakeModel:
    device = "cpu"

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return [[1, 2, 3, 4, 5]]


def sample_env():
    return {
        "id": "edu_000161",
        "visible": {
            "objective": "为英语零基础成人制定30天日常会话突破计划。",
            "user_input": "我完全没学过英语，工作需要用。",
        },
        "evidence_items": [
            {"index": 0, "kind": "profile_field", "key": "learner_background", "text": "30岁职场人士"},
            {"index": 1, "kind": "profile_field", "key": "prior_knowledge", "text": "零英语基础"},
        ],
    }


class LocalModelOracleTest(unittest.TestCase):
    def test_parse_local_oracle_response_accepts_fenced_json(self):
        parsed = parse_local_oracle_response('''```json
{"answer": "零英语基础", "evidence_indices": [1]}
```''')

        self.assertEqual(parsed["answer"], "零英语基础")
        self.assertEqual(parsed["evidence_indices"], [1])

    def test_parse_local_oracle_response_rejects_empty_answer(self):
        with self.assertRaises(ValueError):
            parse_local_oracle_response('{"answer": "", "evidence_indices": []}')

    def test_local_model_oracle_prompt_requires_user_facts_not_advice(self):
        oracle = LocalModelOracle(model=FakeModel(), tokenizer=FakeTokenizer())

        prompt = oracle.build_prompt(sample_env(), "你现在有什么英语基础？", history=[])

        self.assertIn("扮演用户", prompt)
        self.assertIn("只回答事实", prompt)
        self.assertIn("不要给建议", prompt)
        self.assertIn("不要替 Assistant 制定方案", prompt)

    def test_local_model_oracle_answers_with_fake_model(self):
        tokenizer = FakeTokenizer()
        model = FakeModel()
        oracle = LocalModelOracle(model=model, tokenizer=tokenizer, max_new_tokens=32)

        result = oracle.answer_question(sample_env(), "你现在有什么英语基础？", history=[])

        self.assertEqual(result["answer"], "零英语基础")
        self.assertEqual(result["evidence_indices"], [1])
        self.assertIn("你现在有什么英语基础", tokenizer.last_text)
        self.assertIn("[1]", tokenizer.last_text)
        self.assertEqual(model.kwargs["max_new_tokens"], 32)

    def test_local_model_oracle_filters_invalid_evidence_indices(self):
        tokenizer = FakeTokenizer()
        tokenizer.decode = lambda tokens, skip_special_tokens=True: '{"answer": "零英语基础", "evidence_indices": [1, 99]}'
        oracle = LocalModelOracle(model=FakeModel(), tokenizer=tokenizer)

        result = oracle.answer_question(sample_env(), "你现在有什么英语基础？", history=[])

        self.assertEqual(result["evidence_indices"], [1])

    def test_local_model_oracle_falls_back_to_evidence_text_for_empty_answer(self):
        tokenizer = FakeTokenizer()
        tokenizer.decode = lambda tokens, skip_special_tokens=True: '{"answer": "", "evidence_indices": [1]}'
        oracle = LocalModelOracle(model=FakeModel(), tokenizer=tokenizer)

        result = oracle.answer_question(sample_env(), "你现在有什么英语基础？", history=[])

        self.assertEqual(result["answer"], "零英语基础")
        self.assertEqual(result["evidence_indices"], [1])
        self.assertTrue(result["oracle_fallback"])

    def test_local_model_oracle_falls_back_to_unknown_for_empty_answer_without_evidence(self):
        tokenizer = FakeTokenizer()
        tokenizer.decode = lambda tokens, skip_special_tokens=True: '{"answer": "", "evidence_indices": []}'
        oracle = LocalModelOracle(model=FakeModel(), tokenizer=tokenizer)

        result = oracle.answer_question(sample_env(), "你现在有什么英语基础？", history=[])

        self.assertEqual(result["answer"], "这个问题在已知隐藏信息中没有对应内容。")
        self.assertEqual(result["evidence_indices"], [])
        self.assertTrue(result["oracle_fallback"])

    def test_local_model_oracle_falls_back_for_invalid_json(self):
        tokenizer = FakeTokenizer()
        tokenizer.decode = lambda tokens, skip_special_tokens=True: '我不知道'
        oracle = LocalModelOracle(model=FakeModel(), tokenizer=tokenizer)

        result = oracle.answer_question(sample_env(), "你现在有什么英语基础？", history=[])

        self.assertEqual(result["answer"], "这个问题在已知隐藏信息中没有对应内容。")
        self.assertEqual(result["evidence_indices"], [])
        self.assertTrue(result["oracle_fallback"])
        self.assertIn("local oracle", result["oracle_error"])

    def test_local_model_oracle_from_pretrained_accepts_max_memory(self):
        import sys
        import types
        from unittest.mock import patch

        calls = {}

        class FakeAutoTokenizer:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                calls["tokenizer"] = {"path": path, **kwargs}
                return FakeTokenizer()

        class FakeAutoModelForCausalLM:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                calls["model"] = {"path": path, **kwargs}
                return FakeModel()

        fake_transformers = types.SimpleNamespace(
            AutoModelForCausalLM=FakeAutoModelForCausalLM,
            AutoTokenizer=FakeAutoTokenizer,
        )
        with patch.dict(sys.modules, {"transformers": fake_transformers}):
            LocalModelOracle.from_pretrained(
                "models/Qwen2.5-72B-Instruct",
                device_map="auto",
                max_memory={0: "120GiB", 1: "120GiB", 2: "0GiB"},
            )

        self.assertEqual(calls["model"]["max_memory"], {0: "120GiB", 1: "120GiB", 2: "0GiB"})
        self.assertEqual(calls["model"]["device_map"], "auto")


if __name__ == "__main__":
    unittest.main()
