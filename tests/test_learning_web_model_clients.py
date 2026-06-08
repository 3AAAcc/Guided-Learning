import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from learning_web.dialogue_state import DialogueState
from learning_web.model_clients import HuggingFaceTextGenerator, LocalQwenLearningModels


ROOT = Path(__file__).resolve().parents[1]


class _FakeLoader:
    calls = []

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        cls.calls.append((path, kwargs))
        return cls()

    def eval(self):
        pass


class _FakeTensor:
    shape = (1, 3)

    def to(self, device):
        return self

    def __getitem__(self, item):
        return [101, 102]


class _FakeInputs(dict):
    def __init__(self):
        super().__init__({"input_ids": _FakeTensor()})

    def to(self, device):
        return self


class _FakeProcessor(_FakeLoader):
    def apply_chat_template(self, messages, add_generation_prompt, tokenize, return_dict, return_tensors):
        self.messages = messages
        return _FakeInputs()

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["最终回答"]

    def decode(self, ids, skip_special_tokens=True):
        return "最终回答"


class _FakeTokenizer(_FakeLoader):
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "formatted"

    def __call__(self, text, return_tensors):
        return _FakeInputs()

    def decode(self, ids, skip_special_tokens=True):
        return "普通回答"


class _FakeModel(_FakeLoader):
    device = "cpu"

    def generate(self, **kwargs):
        return [_FakeTensor()]


class _ScriptedGenerator:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def generate_text(self, prompt):
        self.prompts.append(prompt)
        if not self.outputs:
            return ""
        return self.outputs.pop(0)


class LearningWebModelClientsTest(unittest.TestCase):
    def test_local_qwen_learning_models_default_answer_path_is_qwen25_72b(self):
        import inspect

        signature = inspect.signature(LocalQwenLearningModels.from_pretrained)

        self.assertEqual(str(signature.parameters["answer_model_path"].default), "models/Qwen2.5-72B-Instruct")

    def setUp(self):
        _FakeProcessor.calls = []
        _FakeTokenizer.calls = []
        _FakeModel.calls = []

    def test_qwen36_model_type_uses_image_text_model_with_text_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe"}), encoding="utf-8")
            fake_transformers = types.SimpleNamespace(
                AutoProcessor=_FakeProcessor,
                AutoModelForImageTextToText=_FakeModel,
                AutoTokenizer=_FakeTokenizer,
                AutoModelForCausalLM=_FakeModel,
            )

            with patch.dict(sys.modules, {"transformers": fake_transformers}):
                generator = HuggingFaceTextGenerator.from_pretrained(model_dir, system_prompt="system")

        self.assertIsInstance(generator.tokenizer, _FakeTokenizer)
        self.assertEqual(len(_FakeTokenizer.calls), 1)
        self.assertEqual(len(_FakeModel.calls), 1)
        self.assertEqual(len(_FakeProcessor.calls), 0)

    def test_non_qwen36_model_type_keeps_causal_lm_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
            fake_transformers = types.SimpleNamespace(
                AutoProcessor=_FakeProcessor,
                AutoModelForImageTextToText=_FakeModel,
                AutoTokenizer=_FakeTokenizer,
                AutoModelForCausalLM=_FakeModel,
            )

            with patch.dict(sys.modules, {"transformers": fake_transformers}):
                generator = HuggingFaceTextGenerator.from_pretrained(model_dir, system_prompt="system")

        self.assertIsInstance(generator.tokenizer, _FakeTokenizer)
        self.assertEqual(len(_FakeTokenizer.calls), 1)
        self.assertEqual(len(_FakeModel.calls), 1)
        self.assertEqual(len(_FakeProcessor.calls), 0)

    def test_final_answer_rewrites_mostly_english_output_to_chinese(self):
        state = DialogueState(user_input="我想学CV")
        state.add_question("你每天能学多久？")
        state.add_answer("1h左右")
        answer_generator = _ScriptedGenerator([
            "Here is a one-month computer vision roadmap with weekly goals and tasks.",
            "这是一份一个月计算机视觉入门路线，包含每周目标和练习任务。",
        ])
        models = LocalQwenLearningModels(question_generator=_ScriptedGenerator([]), answer_generator=answer_generator)

        result = models.generate_final_answer(state)

        self.assertEqual(result, "这是一份一个月计算机视觉入门路线，包含每周目标和练习任务。")
        self.assertEqual(len(answer_generator.prompts), 2)
        self.assertIn("改写成简体中文", answer_generator.prompts[1])
        self.assertIn("不要输出英文段落", answer_generator.prompts[1])

    def test_final_answer_strips_leaked_thinking_process_before_plan_body(self):
        state = DialogueState(user_input="我想学英语")
        state.add_question("你每天能学多久？")
        state.add_answer("1小时")
        leaked = """Here's a thinking process:

1. Analyze User Input:
- Role/Constraint: Rigorous Chinese personalized plan assistant.

3. Draft Generation:
**一、学习目标与适用对象判断**
本方案适用于每天学习一小时、以自学为主、主要提升听力的学习者。
"""
        answer_generator = _ScriptedGenerator([leaked])
        models = LocalQwenLearningModels(question_generator=_ScriptedGenerator([]), answer_generator=answer_generator)

        result = models.generate_final_answer(state)

        self.assertNotIn("thinking process", result.lower())
        self.assertNotIn("Analyze User Input", result)
        self.assertNotIn("Draft Generation", result)
        self.assertTrue(result.startswith("**一、学习目标"))
        self.assertEqual(len(answer_generator.prompts), 1)

    def test_final_answer_rewrites_leaked_thinking_process(self):
        state = DialogueState(user_input="我想学CV")
        state.add_question("你每天能学多久？")
        state.add_answer("1h左右")
        leaked = """Here's a thinking process:

1. Analyze User Input:
- Role: Rigorous Chinese personalized plan assistant
- Constraint: Only use explicitly stated info

## 学习目标和适用对象判断
针对计算机视觉入门考试，先建立基础概念。
"""
        cleaned = """## 学习目标和适用对象判断
针对计算机视觉入门考试，先建立基础概念。"""
        answer_generator = _ScriptedGenerator([leaked, cleaned])
        models = LocalQwenLearningModels(question_generator=_ScriptedGenerator([]), answer_generator=answer_generator)

        result = models.generate_final_answer(state)

        self.assertEqual(result, cleaned)
        self.assertEqual(len(answer_generator.prompts), 1)

    def test_final_answer_strips_numbered_draft_after_leaked_thinking_process(self):
        state = DialogueState(user_input="我想学Python，帮我规划一下")
        state.add_question("你每天能学多久？")
        state.add_answer("2小时")
        leaked = """Here's a thinking process:

1. Analyze User Input:
- Role/Constraint: Rigorous Chinese personalized plan assistant.
- Original Request: 我想学Python，帮我规划一下

3. Draft - Section by Section:
   *1. 学习目标和适用对象判断*
   目标是掌握 Python 核心语法，并为后续自学 AI 相关知识打基础。
"""
        answer_generator = _ScriptedGenerator([leaked])
        models = LocalQwenLearningModels(question_generator=_ScriptedGenerator([]), answer_generator=answer_generator)

        result = models.generate_final_answer(state)

        self.assertNotIn("thinking process", result.lower())
        self.assertNotIn("Analyze User Input", result)
        self.assertNotIn("Draft - Section", result)
        self.assertTrue(result.startswith("*1. 学习目标"))
        self.assertEqual(len(answer_generator.prompts), 1)

    def test_final_answer_does_not_return_original_leak_when_rewrite_still_leaks(self):
        state = DialogueState(user_input="我想学Python")
        leaked = """Here's a thinking process:
1. Analyze User Input:
- Role: plan assistant
"""
        still_leaked = """Here's a thinking process:
1. Analyze User Input:
- Constraint: Chinese only
"""
        answer_generator = _ScriptedGenerator([leaked, still_leaked])
        models = LocalQwenLearningModels(question_generator=_ScriptedGenerator([]), answer_generator=answer_generator)

        result = models.generate_final_answer(state)

        self.assertNotIn("thinking process", result.lower())
        self.assertNotIn("Analyze User Input", result)
        self.assertIn("重新生成", result)

    def test_final_answer_extracts_visible_plan_after_chinese_reasoning_block(self):
        state = DialogueState(user_input="我想学计算机视觉")
        state.add_question("你每周能学多久？")
        state.add_answer("每周 5 小时，是新手。")
        leaked = """思考过程：
先分析用户基础、时间和目标，这些内容不应该展示给用户。

# 个性化学习方案
## 第一阶段：建立计算机视觉直觉
- 每周安排 2 次入门学习。
- 先用图片分类案例认识任务边界。
"""
        answer_generator = _ScriptedGenerator([leaked])
        models = LocalQwenLearningModels(question_generator=_ScriptedGenerator([]), answer_generator=answer_generator)

        result = models.generate_final_answer(state)

        self.assertNotIn("思考过程", result)
        self.assertNotIn("先分析用户", result)
        self.assertTrue(result.startswith("# 个性化学习方案"))
        self.assertIn("第一阶段：建立计算机视觉直觉", result)
        self.assertEqual(len(answer_generator.prompts), 1)

    def test_final_answer_removes_english_planning_trace_before_section_draft(self):
        state = DialogueState(user_input="我想用 C++ 刷 LeetCode 找工作")
        state.add_question("你每天能学多久？")
        state.add_answer("每天 3 小时，C++ 有基础，但做题想不清楚。")
        leaked = """1. 学习目标和适用对象判断 -> 学习目标和适用对象评估
- Target Audience: C++ basics known, 3 hrs/day, goal: job hunting via LeetCode.
- Objectives: Master algorithmic thinking and pass interviews.

2. **Map to Constraints & Structure:**
I need to output exactly 7 sections.
Structure:
一、学习目标和适用对象评估
二、阶段安排

*Section 1: 学习目标和适用对象评估*
- 适用对象：已掌握 C++ 基础语法，每日可投入约 3 小时，以通过技术面试和求职为主要目标的学习者。
- 学习目标：系统掌握算法思维，熟练运用 C++ 与 STL 高效解决 LeetCode 题目。

*Section 2: 阶段安排*
- 第一阶段：算法思维框架与基础巩固。
"""
        answer_generator = _ScriptedGenerator([leaked])
        models = LocalQwenLearningModels(question_generator=_ScriptedGenerator([]), answer_generator=answer_generator)

        result = models.generate_final_answer(state)

        self.assertNotIn("Target Audience", result)
        self.assertNotIn("Map to Constraints", result)
        self.assertNotIn("I need to output", result)
        self.assertNotIn("Section 1", result)
        self.assertIn("一、学习目标和适用对象评估", result)
        self.assertIn("适用对象：已掌握 C++ 基础语法", result)
        self.assertIn("二、阶段安排", result)
        self.assertEqual(len(answer_generator.prompts), 1)

    def test_question_rewrites_mostly_english_output_to_chinese(self):
        state = DialogueState(user_input="我想学CV")
        question_generator = _ScriptedGenerator([
            "What is your prior programming experience?",
            "你之前有编程经验吗？",
        ])
        models = LocalQwenLearningModels(question_generator=question_generator, answer_generator=_ScriptedGenerator([]))

        result = models.generate_question(state, max_turns=5)

        self.assertEqual(result, "你之前有编程经验吗？")
        self.assertEqual(len(question_generator.prompts), 2)
        self.assertIn("改写成简体中文", question_generator.prompts[1])

    def test_qwen36_runtime_shim_hides_torchvision_imports(self):
        code = """
import importlib.util
from learning_web.qwen36_runtime import hide_incompatible_torchvision
hide_incompatible_torchvision()
print(importlib.util.find_spec('torchvision'))
try:
    import torchvision.io  # noqa: F401
except ImportError:
    print('torchvision blocked')
else:
    print('torchvision import unexpectedly succeeded')
"""
        env = dict(os.environ, QWEN36_HIDE_TORCHVISION="1")
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("None", result.stdout)
        self.assertIn("torchvision blocked", result.stdout)
        self.assertNotIn("unexpectedly succeeded", result.stdout)

    def test_qwen36_runtime_shim_patches_missing_torch_float8(self):
        code = """
import types
import sys
fake_torch = types.SimpleNamespace(float8_e4m3fn='fallback')
sys.modules['torch'] = fake_torch
from learning_web.qwen36_runtime import patch_torch_float8_for_transformers
print(patch_torch_float8_for_transformers())
print(fake_torch.float8_e8m0fnu)
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("True", result.stdout)
        self.assertIn("fallback", result.stdout)


if __name__ == "__main__":
    unittest.main()
