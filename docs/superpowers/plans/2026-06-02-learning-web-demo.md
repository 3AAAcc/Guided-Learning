# Learning Web Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a minimal GPU-local FastAPI web demo for natural personalized-learning dialogue using the best 7B proactive questioner and local Qwen2.5-72B final-answer model.

**Architecture:** Add an isolated `learning_web/` application package. Core dialogue state and prompt construction are testable without FastAPI or model weights; model clients expose a small interface with mock and Hugging Face implementations; `app.py` wires the service to HTTP endpoints and serves static browser assets.

**Tech Stack:** Python `unittest`, FastAPI, Uvicorn, Hugging Face `transformers`, static HTML/CSS/JS, local Qwen checkpoints.

---

## File Structure

Create:

```text
learning_web/__init__.py
learning_web/dialogue_state.py
learning_web/prompts.py
learning_web/model_clients.py
learning_web/service.py
learning_web/app.py
learning_web/static/index.html
learning_web/static/styles.css
learning_web/static/app.js
learning_web/README.md
tests/test_learning_web_dialogue_state.py
tests/test_learning_web_prompts.py
tests/test_learning_web_service.py
tests/test_learning_web_app.py
```

Responsibilities:

- `dialogue_state.py`: dataclasses and state transition helpers; no model or web imports.
- `prompts.py`: product-facing prompt builders for question generation, readiness judging, and final plan generation.
- `model_clients.py`: model-client protocol, mock client, local Hugging Face clients, JSON parsing helpers.
- `service.py`: orchestration for `/start`, `/answer`, `/finalize`, `/reset`, and health.
- `app.py`: FastAPI app factory, static file serving, request/response models, CLI entrypoint.
- `static/*`: one-page chat UI.
- `README.md`: GPU launch and SSH tunnel instructions.

Do not modify training scripts or checkpoint files.

---

### Task 1: Dialogue State Core

**Files:**
- Create: `learning_web/__init__.py`
- Create: `learning_web/dialogue_state.py`
- Test: `tests/test_learning_web_dialogue_state.py`

- [ ] **Step 1: Write the failing state tests**

Create `tests/test_learning_web_dialogue_state.py`:

```python
import unittest

from learning_web.dialogue_state import DialogueState, DialogueTurn


class LearningWebDialogueStateTest(unittest.TestCase):
    def test_new_state_starts_empty(self):
        state = DialogueState(user_input="我想学 Python")

        self.assertEqual(state.session_id, "default")
        self.assertEqual(state.user_input, "我想学 Python")
        self.assertEqual(state.history, [])
        self.assertEqual(state.turn_count, 0)
        self.assertEqual(state.status, "idle")
        self.assertIsNone(state.final_answer)

    def test_add_question_and_answer_updates_history(self):
        state = DialogueState(user_input="我想学 Python")

        state.add_question("你现在有什么编程基础？")
        state.add_answer("学过一点 C。")

        self.assertEqual(state.turn_count, 1)
        self.assertEqual(
            state.history,
            [DialogueTurn(question="你现在有什么编程基础？", answer="学过一点 C。")],
        )
        self.assertEqual(state.status, "asking")

    def test_add_answer_requires_pending_question(self):
        state = DialogueState(user_input="我想学 Python")

        with self.assertRaisesRegex(ValueError, "no pending question"):
            state.add_answer("学过一点 C。")

    def test_to_public_dict_hides_internal_pending_question_when_final(self):
        state = DialogueState(user_input="我想学 Python")
        state.add_question("你现在有什么基础？")
        state.add_answer("零基础。")
        state.mark_final("最终方案")

        public = state.to_public_dict()

        self.assertEqual(public["status"], "final")
        self.assertEqual(public["final_answer"], "最终方案")
        self.assertEqual(public["turn_count"], 1)
        self.assertEqual(public["history"][0]["question"], "你现在有什么基础？")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the state tests and verify they fail**

Run:

```bash
python3 -m unittest tests/test_learning_web_dialogue_state.py -v
```

Expected: FAIL or ERROR because `learning_web.dialogue_state` does not exist.

- [ ] **Step 3: Implement the state module**

Create `learning_web/__init__.py`:

```python
"""Minimal personalized-learning web demo package."""
```

Create `learning_web/dialogue_state.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(eq=True)
class DialogueTurn:
    question: str
    answer: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"question": self.question, "answer": self.answer}


@dataclass
class DialogueState:
    user_input: str
    session_id: str = "default"
    history: list[DialogueTurn] = field(default_factory=list)
    status: str = "idle"
    readiness: dict[str, object] | None = None
    final_answer: str | None = None
    pending_question: str | None = None

    @property
    def turn_count(self) -> int:
        return len(self.history)

    def add_question(self, question: str) -> None:
        question = question.strip()
        if not question:
            raise ValueError("question must be non-empty")
        self.pending_question = question
        self.status = "asking"

    def add_answer(self, answer: str) -> None:
        answer = answer.strip()
        if not self.pending_question:
            raise ValueError("no pending question to answer")
        if not answer:
            raise ValueError("answer must be non-empty")
        self.history.append(DialogueTurn(question=self.pending_question, answer=answer))
        self.pending_question = None
        self.status = "asking"

    def mark_ready(self, readiness: dict[str, object]) -> None:
        self.readiness = readiness
        self.status = "ready"

    def mark_final(self, final_answer: str) -> None:
        final_answer = final_answer.strip()
        if not final_answer:
            raise ValueError("final answer must be non-empty")
        self.final_answer = final_answer
        self.status = "final"
        self.pending_question = None

    def to_public_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "user_input": self.user_input,
            "history": [turn.to_dict() for turn in self.history],
            "turn_count": self.turn_count,
            "status": self.status,
            "readiness": self.readiness,
            "final_answer": self.final_answer,
            "pending_question": self.pending_question,
        }
```

- [ ] **Step 4: Run the state tests and verify they pass**

Run:

```bash
python3 -m unittest tests/test_learning_web_dialogue_state.py -v
```

Expected: PASS.

---

### Task 2: Prompt Builders

**Files:**
- Create: `learning_web/prompts.py`
- Test: `tests/test_learning_web_prompts.py`

- [ ] **Step 1: Write the failing prompt tests**

Create `tests/test_learning_web_prompts.py`:

```python
import unittest

from learning_web.dialogue_state import DialogueState
from learning_web.prompts import (
    build_final_answer_prompt,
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
        self.assertIn("只输出一个澄清问题", prompt)
        self.assertIn("不要输出最终学习方案", prompt)
        self.assertIn("不要重复询问", prompt)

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
```

- [ ] **Step 2: Run the prompt tests and verify they fail**

Run:

```bash
python3 -m unittest tests/test_learning_web_prompts.py -v
```

Expected: ERROR because `learning_web.prompts` does not exist.

- [ ] **Step 3: Implement prompt builders**

Create `learning_web/prompts.py`:

```python
from __future__ import annotations

from learning_web.dialogue_state import DialogueState, DialogueTurn


CORE_INFO_CATEGORIES = (
    "学习者背景/身份",
    "已有基础",
    "学习目标",
    "可投入时间",
    "学习限制",
    "学习偏好",
    "输出形式",
    "方案粒度",
    "评价/自测标准",
)


def format_history(history: list[DialogueTurn]) -> str:
    if not history:
        return "无"
    lines: list[str] = []
    for index, turn in enumerate(history, start=1):
        lines.append(f"第{index}轮 Assistant 问：{turn.question}")
        lines.append(f"第{index}轮 User 答：{turn.answer}")
    return "\n".join(lines)


def build_question_prompt(state: DialogueState, max_turns: int = 10) -> str:
    categories = "、".join(CORE_INFO_CATEGORIES)
    return f"""你是一个主动信息收集助手。用户想获得个性化学习方案，但初始信息可能不完整。
请根据用户原始需求和已有对话，只输出一个澄清问题，用来补足仍缺少且对最终方案有独立价值的信息。

用户原始需求：{state.user_input}

已有对话：
{format_history(state.history)}

可优先考虑的信息类别：{categories}。

要求：
1. 只输出一个澄清问题。
2. 不要输出最终学习方案。
3. 不要重复询问用户已经回答过的内容。
4. 不要询问资源、平台、社群或泛兴趣这类低价值问题。
5. 问题要自然、简短，像真实学习规划助手。
6. 当前最多允许 {max_turns} 轮澄清；如果信息已经比较充分，也仍然只输出一个最有价值的问题，不要自行生成最终方案。
"""


def build_readiness_prompt(state: DialogueState, min_turns: int = 1, max_turns: int = 10) -> str:
    return f"""你是个性化学习助手的对话状态判断器。
请判断当前信息是否已经足够生成一份有用、具体、可执行的个性化学习方案。

用户原始需求：{state.user_input}

已有澄清对话：
{format_history(state.history)}

判断原则：
1. 当前澄清轮数少于 {min_turns} 时，除非用户原始需求已经非常完整，否则 ready 应为 false。
2. 当前澄清轮数达到 {max_turns} 时，ready 应为 true，避免无限追问。
3. 如果已经知道学习目标、基础或背景、时间投入、主要限制或偏好中的大部分，ready 可以为 true。
4. 如果只缺少边缘信息，不要继续追问，ready 应为 true。
5. 如果继续追问会明显重复，ready 应为 true。

只输出 JSON，不要输出 Markdown，不要解释。格式如下：
{{"ready": true, "reason": "信息已经足够生成方案。", "missing": []}}
或：
{{"ready": false, "reason": "还缺少每周可投入时间。", "missing": ["可投入时间"]}}
"""


def build_final_answer_prompt(state: DialogueState) -> str:
    return f"""你是一名严谨的中文教育规划助手。请根据用户原始需求和已经收集到的澄清信息，生成最终的个性化学习方案。
只能使用用户原始需求和澄清对话中已经明示的信息；不要假设未出现的信息。

用户原始需求：{state.user_input}

已收集的澄清信息：
{format_history(state.history)}

请输出最终的个性化学习方案，至少包含：
1. 学习目标和适用对象判断。
2. 阶段安排。
3. 时间或节奏建议。
4. 练习、项目或任务。
5. 检查/自测方式。
6. 根据用户限制和偏好的适配说明。

请直接输出最终方案，不要继续提问。
"""
```

- [ ] **Step 4: Run the prompt tests and verify they pass**

Run:

```bash
python3 -m unittest tests/test_learning_web_prompts.py -v
```

Expected: PASS.

---

### Task 3: Model Clients and JSON Parsing

**Files:**
- Create: `learning_web/model_clients.py`
- Test: `tests/test_learning_web_service.py`

- [ ] **Step 1: Write failing service/model-client tests**

Create `tests/test_learning_web_service.py`:

```python
import unittest

from learning_web.model_clients import MockLearningModels, parse_readiness_json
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

    def test_start_returns_first_question(self):
        service = LearningDemoService(models=MockLearningModels(questions=["你有什么基础？"]))

        result = service.start("我想学 Python")

        self.assertEqual(result["status"], "asking")
        self.assertEqual(result["assistant_message"], "你有什么基础？")
        self.assertEqual(result["turn_count"], 0)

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

    def test_finalize_generates_final_answer(self):
        service = LearningDemoService(models=MockLearningModels(questions=["你有什么基础？"], final_answer="最终方案文本"))
        service.start("我想学 Python")
        service.answer("零基础。")

        result = service.finalize()

        self.assertEqual(result["status"], "final")
        self.assertEqual(result["final_answer"], "最终方案文本")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the service tests and verify they fail**

Run:

```bash
python3 -m unittest tests/test_learning_web_service.py -v
```

Expected: ERROR because `learning_web.model_clients` and `learning_web.service` do not exist.

- [ ] **Step 3: Implement model clients**

Create `learning_web/model_clients.py`:

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from learning_web.dialogue_state import DialogueState
from learning_web.prompts import build_final_answer_prompt, build_question_prompt, build_readiness_prompt


class LearningModels(Protocol):
    def generate_question(self, state: DialogueState) -> str:
        ...

    def judge_readiness(self, state: DialogueState) -> dict[str, Any]:
        ...

    def generate_final_answer(self, state: DialogueState) -> str:
        ...


def strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = [line for line in stripped.splitlines() if not line.strip().startswith("```")]
        return "\n".join(lines).strip()
    return stripped


def parse_readiness_json(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(strip_markdown_fence(text))
        if not isinstance(parsed, dict):
            raise ValueError("readiness response must be an object")
        ready = bool(parsed.get("ready", False))
        reason = str(parsed.get("reason", "")).strip() or "模型未提供原因。"
        missing = parsed.get("missing", [])
        if not isinstance(missing, list):
            missing = []
        return {
            "ready": ready,
            "reason": reason,
            "missing": [str(item) for item in missing if str(item).strip()],
        }
    except Exception as exc:
        return {"ready": False, "reason": f"无法解析 readiness JSON: {exc}", "missing": []}


class MockLearningModels:
    def __init__(
        self,
        questions: list[str] | None = None,
        readiness: list[dict[str, Any]] | None = None,
        final_answer: str = "这是一份模拟生成的个性化学习方案。",
    ) -> None:
        self.questions = list(questions or ["你现在的相关基础是什么？", "你每周能投入多少时间？"])
        self.readiness = list(readiness or [{"ready": True, "reason": "模拟判断为足够。", "missing": []}])
        self.final_answer = final_answer
        self.question_index = 0
        self.readiness_index = 0

    def generate_question(self, state: DialogueState) -> str:
        if self.question_index >= len(self.questions):
            return "你还有哪些限制或偏好需要我考虑？"
        question = self.questions[self.question_index]
        self.question_index += 1
        return question

    def judge_readiness(self, state: DialogueState) -> dict[str, Any]:
        if self.readiness_index >= len(self.readiness):
            return {"ready": True, "reason": "模拟判断为足够。", "missing": []}
        result = self.readiness[self.readiness_index]
        self.readiness_index += 1
        return result

    def generate_final_answer(self, state: DialogueState) -> str:
        return self.final_answer


class HuggingFaceTextGenerator:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        system_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        if hasattr(self.model, "eval"):
            self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        system_prompt: str,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> "HuggingFaceTextGenerator":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            local_files_only=True,
            trust_remote_code=True,
            device_map=device_map,
            torch_dtype=torch_dtype,
        )
        return cls(model, tokenizer, system_prompt, max_new_tokens, temperature, top_p)

    def _format_prompt(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ]
            try:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                return prompt
        return prompt

    def _input_length(self, inputs: Any) -> int:
        input_ids = inputs.get("input_ids") if isinstance(inputs, dict) else getattr(inputs, "input_ids", None)
        if hasattr(input_ids, "shape"):
            return int(input_ids.shape[-1])
        if input_ids and isinstance(input_ids, list):
            return len(input_ids[0])
        return 0

    def generate_text(self, prompt: str) -> str:
        formatted_prompt = self._format_prompt(prompt)
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(device)
        prompt_len = self._input_length(inputs)
        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "eos_token_id": getattr(self.tokenizer, "eos_token_id", None),
        }
        if self.temperature > 0:
            generation_kwargs["temperature"] = self.temperature
            generation_kwargs["top_p"] = self.top_p
        outputs = self.model.generate(**inputs, **generation_kwargs)
        output_ids = outputs[0]
        try:
            generated_ids = output_ids[prompt_len:] if prompt_len else output_ids
        except TypeError:
            generated_ids = output_ids
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


class LocalQwenLearningModels:
    def __init__(self, question_generator: HuggingFaceTextGenerator, answer_generator: HuggingFaceTextGenerator) -> None:
        self.question_generator = question_generator
        self.answer_generator = answer_generator

    @classmethod
    def from_pretrained(
        cls,
        question_model_path: str | Path = Path("checkpoints/best_proactive_questioner"),
        answer_model_path: str | Path = Path("models/Qwen2.5-72B-Instruct"),
        question_device_map: str = "auto",
        answer_device_map: str = "auto",
        torch_dtype: str = "auto",
    ) -> "LocalQwenLearningModels":
        question_generator = HuggingFaceTextGenerator.from_pretrained(
            question_model_path,
            system_prompt="你是主动信息收集助手，只提出一个澄清问题。",
            device_map=question_device_map,
            torch_dtype=torch_dtype,
            max_new_tokens=96,
            temperature=0.7,
            top_p=0.9,
        )
        answer_generator = HuggingFaceTextGenerator.from_pretrained(
            answer_model_path,
            system_prompt="你是严谨的中文教育规划助手。",
            device_map=answer_device_map,
            torch_dtype=torch_dtype,
            max_new_tokens=1024,
            temperature=0.0,
            top_p=0.9,
        )
        return cls(question_generator=question_generator, answer_generator=answer_generator)

    def generate_question(self, state: DialogueState) -> str:
        prompt = build_question_prompt(state)
        text = self.question_generator.generate_text(prompt)
        for prefix in ("Assistant:", "assistant:", "问题：", "澄清问题：", "答："):
            text = text.replace(prefix, "")
        return next((line.strip().strip('"“”') for line in text.splitlines() if line.strip()), "").strip()

    def judge_readiness(self, state: DialogueState) -> dict[str, Any]:
        prompt = build_readiness_prompt(state)
        return parse_readiness_json(self.answer_generator.generate_text(prompt))

    def generate_final_answer(self, state: DialogueState) -> str:
        prompt = build_final_answer_prompt(state)
        return self.answer_generator.generate_text(prompt)
```

- [ ] **Step 4: Implement service orchestration**

Create `learning_web/service.py`:

```python
from __future__ import annotations

from typing import Any

from learning_web.dialogue_state import DialogueState
from learning_web.model_clients import LearningModels


READY_MESSAGE = "我了解得差不多了，下面给你生成一份个性化学习方案。"
FALLBACK_QUESTION = "为了让方案更适合你，你每周大概能投入多少学习时间，以及希望达到什么具体目标？"


class LearningDemoService:
    def __init__(self, models: LearningModels, min_turns: int = 1, max_turns: int = 10) -> None:
        self.models = models
        self.min_turns = min_turns
        self.max_turns = max_turns
        self.state: DialogueState | None = None

    def health(self) -> dict[str, object]:
        return {"ok": self.state is not None or self.models is not None, "session_active": self.state is not None}

    def reset(self) -> dict[str, object]:
        self.state = None
        return {"status": "idle", "session_id": "default"}

    def start(self, user_input: str) -> dict[str, object]:
        user_input = user_input.strip()
        if not user_input:
            raise ValueError("user_input must be non-empty")
        self.state = DialogueState(user_input=user_input)
        question = self._next_question()
        self.state.add_question(question)
        return self._asking_response(question)

    def answer(self, answer: str) -> dict[str, object]:
        state = self._require_state()
        state.add_answer(answer)
        readiness = self.models.judge_readiness(state)
        state.readiness = readiness
        if state.turn_count >= self.max_turns or bool(readiness.get("ready")):
            state.mark_ready(readiness)
            return {
                "session_id": state.session_id,
                "assistant_message": READY_MESSAGE,
                "status": "ready",
                "turn_count": state.turn_count,
                "readiness": readiness,
            }
        question = self._next_question()
        state.add_question(question)
        return self._asking_response(question)

    def finalize(self) -> dict[str, object]:
        state = self._require_state()
        final_answer = self.models.generate_final_answer(state)
        state.mark_final(final_answer)
        return {
            "session_id": state.session_id,
            "status": "final",
            "final_answer": final_answer,
            "turn_count": state.turn_count,
        }

    def public_state(self) -> dict[str, object]:
        return self._require_state().to_public_dict()

    def _next_question(self) -> str:
        state = self._require_state()
        question = self.models.generate_question(state).strip()
        return question or FALLBACK_QUESTION

    def _asking_response(self, question: str) -> dict[str, object]:
        state = self._require_state()
        return {
            "session_id": state.session_id,
            "assistant_message": question,
            "status": "asking",
            "turn_count": state.turn_count,
            "readiness": state.readiness,
        }

    def _require_state(self) -> DialogueState:
        if self.state is None:
            raise ValueError("session has not started")
        return self.state
```

- [ ] **Step 5: Run the service tests and verify they pass**

Run:

```bash
python3 -m unittest tests/test_learning_web_service.py -v
```

Expected: PASS.

---

### Task 4: FastAPI App

**Files:**
- Create: `learning_web/app.py`
- Test: `tests/test_learning_web_app.py`

- [ ] **Step 1: Write failing FastAPI tests**

Create `tests/test_learning_web_app.py`:

```python
import unittest

try:
    from fastapi.testclient import TestClient
except Exception:
    TestClient = None

from learning_web.app import create_app
from learning_web.model_clients import MockLearningModels
from learning_web.service import LearningDemoService


@unittest.skipIf(TestClient is None, "fastapi test client is not installed")
class LearningWebAppTest(unittest.TestCase):
    def test_health_endpoint(self):
        app = create_app(LearningDemoService(models=MockLearningModels()))
        client = TestClient(app)

        response = client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])

    def test_start_answer_finalize_flow(self):
        service = LearningDemoService(
            models=MockLearningModels(
                questions=["你有什么基础？"],
                readiness=[{"ready": True, "reason": "足够", "missing": []}],
                final_answer="最终方案文本",
            )
        )
        app = create_app(service)
        client = TestClient(app)

        start = client.post("/api/start", json={"user_input": "我想学 Python"})
        answer = client.post("/api/answer", json={"answer": "零基础，每周 5 小时。"})
        final = client.post("/api/finalize")

        self.assertEqual(start.status_code, 200)
        self.assertEqual(start.json()["assistant_message"], "你有什么基础？")
        self.assertEqual(answer.json()["status"], "ready")
        self.assertEqual(final.json()["final_answer"], "最终方案文本")

    def test_start_rejects_blank_input(self):
        app = create_app(LearningDemoService(models=MockLearningModels()))
        client = TestClient(app)

        response = client.post("/api/start", json={"user_input": "  "})

        self.assertEqual(response.status_code, 400)
        self.assertIn("user_input", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the FastAPI tests and verify they fail**

Run:

```bash
python3 -m unittest tests/test_learning_web_app.py -v
```

Expected: ERROR because `learning_web.app` does not exist, or SKIP if FastAPI is absent before import resolution.

- [ ] **Step 3: Implement the FastAPI app**

Create `learning_web/app.py`:

```python
from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from learning_web.model_clients import LocalQwenLearningModels, MockLearningModels
from learning_web.service import LearningDemoService


STATIC_DIR = Path(__file__).resolve().parent / "static"


class StartRequest(BaseModel):
    user_input: str


class AnswerRequest(BaseModel):
    answer: str


def create_app(service: LearningDemoService) -> FastAPI:
    app = FastAPI(title="Personalized Learning Demo")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health():
        return service.health()

    @app.post("/api/start")
    def start(request: StartRequest):
        try:
            return service.start(request.user_input)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/answer")
    def answer(request: AnswerRequest):
        try:
            return service.answer(request.answer)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/finalize")
    def finalize():
        try:
            return service.finalize()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/reset")
    def reset():
        return service.reset()

    return app


def build_service(args: argparse.Namespace) -> LearningDemoService:
    if args.mock:
        models = MockLearningModels()
    else:
        models = LocalQwenLearningModels.from_pretrained(
            question_model_path=args.question_model_path,
            answer_model_path=args.answer_model_path,
            question_device_map=args.question_device_map,
            answer_device_map=args.answer_device_map,
            torch_dtype=args.torch_dtype,
        )
    return LearningDemoService(models=models, min_turns=args.min_turns, max_turns=args.max_turns)


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve the personalized learning web demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mock", action="store_true", help="Use mock model clients for CPU smoke tests")
    parser.add_argument("--question-model-path", default="checkpoints/best_proactive_questioner")
    parser.add_argument("--answer-model-path", default="models/Qwen2.5-72B-Instruct")
    parser.add_argument("--question-device-map", default="auto")
    parser.add_argument("--answer-device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument("--min-turns", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=10)
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(create_app(build_service(args)), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the FastAPI tests and verify they pass**

Run:

```bash
python3 -m unittest tests/test_learning_web_app.py -v
```

Expected: PASS if FastAPI is installed; SKIP only if FastAPI is unavailable in the current Python environment.

---

### Task 5: Static Web UI

**Files:**
- Create: `learning_web/static/index.html`
- Create: `learning_web/static/styles.css`
- Create: `learning_web/static/app.js`

- [ ] **Step 1: Add the HTML shell**

Create `learning_web/static/index.html`:

```html
<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>个性化学习助手</title>
    <link rel="stylesheet" href="/static/styles.css" />
  </head>
  <body>
    <main class="app-shell">
      <section class="chat-panel" aria-label="个性化学习对话">
        <header class="topbar">
          <div>
            <h1>个性化学习助手</h1>
            <p id="statusText">输入你的学习需求，助手会先问几个澄清问题。</p>
          </div>
          <button id="resetButton" type="button">重新开始</button>
        </header>

        <div id="messages" class="messages" aria-live="polite"></div>

        <section id="finalPanel" class="final-panel hidden" aria-label="最终学习方案">
          <h2>学习方案</h2>
          <pre id="finalAnswer"></pre>
        </section>

        <form id="chatForm" class="composer">
          <textarea id="messageInput" rows="3" placeholder="例如：我想学 Python，帮我规划一下"></textarea>
          <div class="actions">
            <button id="sendButton" type="submit">发送</button>
            <button id="finalizeButton" type="button">生成方案</button>
          </div>
        </form>
      </section>
    </main>
    <script src="/static/app.js"></script>
  </body>
</html>
```

- [ ] **Step 2: Add responsive styling**

Create `learning_web/static/styles.css`:

```css
:root {
  color-scheme: light;
  --bg: #f5f7fa;
  --panel: #ffffff;
  --text: #20242a;
  --muted: #667085;
  --line: #d8dee8;
  --accent: #1f7a5c;
  --accent-dark: #145942;
  --user: #e8f2ff;
  --assistant: #eef7f1;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

* {
  box-sizing: border-box;
}

body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
}

.app-shell {
  min-height: 100vh;
  display: flex;
  justify-content: center;
  padding: 24px;
}

.chat-panel {
  width: min(960px, 100%);
  min-height: calc(100vh - 48px);
  display: grid;
  grid-template-rows: auto 1fr auto auto;
  gap: 16px;
}

.topbar {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 16px;
  padding: 20px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
}

h1,
h2,
p {
  margin: 0;
}

h1 {
  font-size: 24px;
  font-weight: 700;
}

.topbar p {
  margin-top: 8px;
  color: var(--muted);
}

button {
  border: 0;
  border-radius: 6px;
  padding: 10px 14px;
  background: var(--accent);
  color: white;
  font-weight: 650;
  cursor: pointer;
}

button:hover {
  background: var(--accent-dark);
}

button:disabled {
  cursor: not-allowed;
  opacity: 0.55;
}

#resetButton,
#finalizeButton {
  background: #344054;
}

.messages {
  overflow-y: auto;
  padding: 18px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
}

.message {
  max-width: 78%;
  margin-bottom: 12px;
  padding: 12px 14px;
  border-radius: 8px;
  line-height: 1.6;
  white-space: pre-wrap;
}

.message.user {
  margin-left: auto;
  background: var(--user);
}

.message.assistant {
  margin-right: auto;
  background: var(--assistant);
}

.final-panel {
  padding: 18px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
}

.final-panel pre {
  white-space: pre-wrap;
  line-height: 1.7;
  font-family: inherit;
}

.hidden {
  display: none;
}

.composer {
  padding: 16px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
}

textarea {
  width: 100%;
  resize: vertical;
  min-height: 88px;
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 12px;
  font: inherit;
}

.actions {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
  margin-top: 12px;
}

@media (max-width: 640px) {
  .app-shell {
    padding: 12px;
  }

  .topbar {
    flex-direction: column;
  }

  .message {
    max-width: 100%;
  }

  .actions {
    flex-direction: column;
  }
}
```

- [ ] **Step 3: Add browser behavior**

Create `learning_web/static/app.js`:

```javascript
const messages = document.getElementById("messages");
const form = document.getElementById("chatForm");
const input = document.getElementById("messageInput");
const statusText = document.getElementById("statusText");
const sendButton = document.getElementById("sendButton");
const resetButton = document.getElementById("resetButton");
const finalizeButton = document.getElementById("finalizeButton");
const finalPanel = document.getElementById("finalPanel");
const finalAnswer = document.getElementById("finalAnswer");

let started = false;
let readyForFinal = false;

function appendMessage(role, text) {
  const div = document.createElement("div");
  div.className = `message ${role}`;
  div.textContent = text;
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
}

async function postJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: payload ? JSON.stringify(payload) : undefined,
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "请求失败");
  }
  return data;
}

function setBusy(isBusy) {
  sendButton.disabled = isBusy;
  finalizeButton.disabled = isBusy || !started;
  resetButton.disabled = isBusy;
}

function handleAssistantResponse(data) {
  if (data.assistant_message) {
    appendMessage("assistant", data.assistant_message);
  }
  readyForFinal = data.status === "ready";
  statusText.textContent = readyForFinal ? "信息已基本足够，可以生成学习方案。" : "继续回答助手的问题。";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  appendMessage("user", text);
  setBusy(true);
  try {
    const data = started
      ? await postJson("/api/answer", { answer: text })
      : await postJson("/api/start", { user_input: text });
    started = true;
    handleAssistantResponse(data);
  } catch (error) {
    appendMessage("assistant", `出错了：${error.message}`);
  } finally {
    setBusy(false);
  }
});

finalizeButton.addEventListener("click", async () => {
  if (!started) return;
  setBusy(true);
  statusText.textContent = "正在生成学习方案...";
  try {
    const data = await postJson("/api/finalize");
    finalAnswer.textContent = data.final_answer;
    finalPanel.classList.remove("hidden");
    statusText.textContent = "学习方案已生成。";
  } catch (error) {
    appendMessage("assistant", `生成失败：${error.message}`);
  } finally {
    setBusy(false);
  }
});

resetButton.addEventListener("click", async () => {
  setBusy(true);
  try {
    await postJson("/api/reset");
    started = false;
    readyForFinal = false;
    messages.innerHTML = "";
    finalAnswer.textContent = "";
    finalPanel.classList.add("hidden");
    statusText.textContent = "输入你的学习需求，助手会先问几个澄清问题。";
    input.value = "";
  } finally {
    setBusy(false);
  }
});
```

- [ ] **Step 4: Run existing app tests**

Run:

```bash
python3 -m unittest tests/test_learning_web_app.py -v
```

Expected: PASS if FastAPI is installed; SKIP only if FastAPI is unavailable.

---

### Task 6: README and Local Smoke

**Files:**
- Create: `learning_web/README.md`

- [ ] **Step 1: Add the Web Demo README**

Create `learning_web/README.md`:

```markdown
# 个性化学习 Web Demo

这是独立于训练脚本的最小网页 Demo。它使用：

- `checkpoints/best_proactive_questioner` 生成澄清问题；
- `models/Qwen2.5-72B-Instruct` 判断信息是否足够并生成最终学习方案。

## CPU Mock Smoke

```bash
python3 -m learning_web.app --mock --host 127.0.0.1 --port 8080
```

打开：

```text
http://127.0.0.1:8080
```

## GPU 真实模型启动

在 GPU 机器上运行：

```bash
python3 -m learning_web.app --host 127.0.0.1 --port 8080 --question-model-path checkpoints/best_proactive_questioner --answer-model-path models/Qwen2.5-72B-Instruct --torch-dtype bfloat16
```

在你的个人电脑上建立 SSH tunnel：

```bash
ssh -L 18080:127.0.0.1:8080 root@183.242.150.6 -p 32259
```

然后浏览器打开：

```text
http://127.0.0.1:18080
```

## 测试

```bash
python3 -m unittest tests/test_learning_web_dialogue_state.py tests/test_learning_web_prompts.py tests/test_learning_web_service.py tests/test_learning_web_app.py -v
```
```

- [ ] **Step 2: Run focused learning_web tests**

Run:

```bash
python3 -m unittest tests/test_learning_web_dialogue_state.py tests/test_learning_web_prompts.py tests/test_learning_web_service.py tests/test_learning_web_app.py -v
```

Expected: PASS for core tests. `test_learning_web_app.py` may SKIP only if FastAPI is unavailable in the current environment.

- [ ] **Step 3: Run full test suite**

Run:

```bash
python3 -m unittest discover -s tests -v
```

Expected: PASS, except pre-existing environment-dependent skips.

- [ ] **Step 4: Run mock server smoke**

Run:

```bash
python3 -m learning_web.app --mock --host 127.0.0.1 --port 8080
```

Expected: server starts and prints Uvicorn startup logs. Open `http://127.0.0.1:8080`, enter a learning request, answer one question, and generate a mock final plan.

If port 8080 is occupied, run:

```bash
python3 -m learning_web.app --mock --host 127.0.0.1 --port 8081
```

Expected: same behavior on `http://127.0.0.1:8081`.

---

## Plan Self-Review

Spec coverage:

- GPU-local FastAPI web demo: Task 4 and Task 6.
- Independent `learning_web/` directory: File Structure and all tasks.
- Natural dialogue, not fixed 5 turns: Task 2 readiness prompt and Task 3 service with `max_turns=10`.
- 7B asks questions, 72B judges readiness/final answer: Task 3 model clients.
- Browser UI with start/answer/finalize/reset: Task 5.
- API endpoints: Task 4.
- Tests and mock smoke: Tasks 1-4 and Task 6.

Placeholder scan: no `TBD`, `TODO`, `implement later`, or unspecified code steps remain.

Type consistency:

- `DialogueState`, `DialogueTurn`, `LearningModels`, `MockLearningModels`, and `LearningDemoService` signatures match across tests and implementation tasks.
- API response fields use `assistant_message`, `status`, `turn_count`, `readiness`, and `final_answer` consistently.

