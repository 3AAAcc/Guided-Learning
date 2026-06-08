from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Protocol

from learning_web.dialogue_state import DialogueState
from learning_web.prompts import build_adaptive_schema_prompt, build_final_answer_prompt, build_question_prompt, build_readiness_prompt


class LearningModels(Protocol):
    def generate_question(self, state: DialogueState, max_turns: int = 5) -> str:
        ...

    def judge_readiness(self, state: DialogueState, min_turns: int = 1, max_turns: int = 10) -> dict[str, Any]:
        ...

    def generate_final_answer(self, state: DialogueState) -> str:
        ...

    def build_info_schema(self, user_input: str, task_label: str, final_output_label: str) -> dict[str, Any]:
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
        raw_ready = parsed.get("ready", False)
        if isinstance(raw_ready, bool):
            ready = raw_ready
        elif isinstance(raw_ready, str):
            ready = raw_ready.strip().lower() in {"true", "yes", "1", "是", "ready"}
        else:
            ready = False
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


def _default_adaptive_schema(task_label: str = "通用规划", final_output_label: str = "个性化方案") -> dict[str, Any]:
    return {
        "task_label": task_label,
        "final_output_label": final_output_label,
        "fields": [
            {"key": "goal", "label": "目的", "description": "这次最想达成什么"},
            {"key": "time", "label": "时间", "description": "日期、周期或可投入时间"},
            {"key": "budget", "label": "预算", "description": "费用、资源或投入范围"},
            {"key": "constraints", "label": "限制", "description": "必须避开的条件或现实约束"},
            {"key": "preference", "label": "偏好", "description": "风格、取舍或个人偏好"},
        ],
    }


def _normalize_schema(parsed: Any, task_label: str, final_output_label: str) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        return _default_adaptive_schema(task_label, final_output_label)
    fields = parsed.get("fields", [])
    normalized_fields: list[dict[str, str]] = []
    if isinstance(fields, list):
        for index, field in enumerate(fields[:6], start=1):
            if not isinstance(field, dict):
                continue
            label = str(field.get("label", "")).strip()
            if not label:
                continue
            key = str(field.get("key", "")).strip() or f"field_{index}"
            description = str(field.get("description", "")).strip()
            normalized_fields.append({"key": key, "label": label, "description": description})
    if not normalized_fields:
        return _default_adaptive_schema(task_label, final_output_label)
    return {
        "task_label": str(parsed.get("task_label", "")).strip() or task_label,
        "final_output_label": str(parsed.get("final_output_label", "")).strip() or final_output_label,
        "fields": normalized_fields,
    }


def parse_adaptive_schema_json(text: str, task_label: str = "通用规划", final_output_label: str = "个性化方案") -> dict[str, Any]:
    try:
        return _normalize_schema(json.loads(strip_markdown_fence(text)), task_label, final_output_label)
    except Exception:
        return _default_adaptive_schema(task_label, final_output_label)


def _looks_mostly_english_user_output(text: str) -> bool:
    stripped = str(text or "").strip()
    if not stripped:
        return False
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", stripped))
    ascii_letter_count = len(re.findall(r"[A-Za-z]", stripped))
    english_words = re.findall(r"\b[A-Za-z]{3,}\b", stripped)
    if cjk_count >= 8 and cjk_count * 2 >= ascii_letter_count:
        return False
    return len(english_words) >= 3 and ascii_letter_count > cjk_count * 3


def _leaks_reasoning_trace(text: str) -> bool:
    normalized = str(text or "").lower()
    reasoning_markers = (
        "thinking process",
        "analyze user input",
        "deconstruct constraints",
        "mental refinement",
        "draft - section",
        "target audience:",
        "objectives:",
        "phases:",
        "time/pacing:",
        "practice/tasks:",
        "check/self-test:",
        "adaptation:",
        "novice/exploration path:",
        "map to constraints",
        "i need to output",
        "i will draft",
        "*section ",
        "role:",
        "constraint:",
        "output format:",
        "here's a thinking",
        "思考过程",
        "分析用户输入",
    )
    return any(marker in normalized for marker in reasoning_markers)


_SECTION_NUMERALS = {
    "1": "一",
    "2": "二",
    "3": "三",
    "4": "四",
    "5": "五",
    "6": "六",
    "7": "七",
    "8": "八",
    "9": "九",
    "10": "十",
}


def _clean_reasoning_lines(text: str) -> str:
    cleaned: list[str] = []
    skip_prefixes = (
        "structure:",
        "target audience:",
        "- target audience:",
        "objectives:",
        "- objectives:",
        "phases:",
        "- phases:",
        "time/pacing:",
        "- time/pacing:",
        "practice/tasks:",
        "- practice/tasks:",
        "check/self-test:",
        "- check/self-test:",
        "adaptation:",
        "- adaptation:",
        "novice/exploration path:",
        "- novice/exploration path:",
    )
    skip_fragments = (
        "map to constraints",
        "i need to output",
        "i will draft",
        "note:",
    )
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
            continue
        section = re.match(r"^\*{0,2}section\s+([0-9]{1,2})\s*[:：]\s*(.+?)\*{0,2}$", line, flags=re.I)
        if section:
            title = section.group(2).strip(" *")
            if re.search(r"[\u4e00-\u9fff]", title):
                cleaned.append(f"{_SECTION_NUMERALS.get(section.group(1), section.group(1))}、{title}")
            continue
        lowered = line.lower()
        if lowered.startswith(skip_prefixes) or any(fragment in lowered for fragment in skip_fragments):
            continue
        if "->" in line and re.search(r"[A-Za-z]", line):
            continue
        if not re.search(r"[\u4e00-\u9fff]", line) and len(re.findall(r"[A-Za-z]{3,}", line)) >= 1:
            continue
        cleaned.append(raw_line.strip())
    return "\n".join(cleaned).strip()


def _strip_leaked_reasoning_prefix(text: str) -> str:
    original = str(text or "").strip()
    if not original:
        return original
    if not _leaks_reasoning_trace(original):
        return original
    plan_start_patterns = (
        r"(?im)^\s*\*{0,2}section\s+1\s*[:：]\s*[^\n]*[\u4e00-\u9fff]",
        r"(?m)^\s*(?:#{1,6}\s*)?(?:\*{1,2})?(?:个性化)?(?:学习|复习|备考|项目|入门)?(?:方案|路线|计划|规划|路径)",
        r"(?m)^\s*(?:#{1,6}\s*)?(?:第一|第[一二三四五六七八九十1-9][0-9]*|阶段\s*[一二三四五六七八九十1-9][0-9]*)[阶段步部分：:、.．\s]",
        r"(?m)^\s*(?:#{1,6}\s*)?(?:\*{1,2})?(?:[一二三四五六七八九十]+|[1-9][0-9]*)[、.．]\s*(?:学习目标|目标|阶段安排|时间|练习|检查|适配|新手|入门)",
        r"(?m)^\s*(?:#{1,6}\s*)?(?:\*{1,2})?一[、.．]",
        r"(?m)^\s*#{1,6}\s*(?:学习目标|目标|阶段安排|时间|练习|检查|适配|新手|入门)",
    )
    candidates: list[str] = []
    for pattern in plan_start_patterns:
        for match in re.finditer(pattern, original):
            candidates.append(original[match.start():].strip())
    candidates.append(original)
    for candidate in candidates:
        cleaned = _clean_reasoning_lines(candidate)
        if cleaned and not _leaks_reasoning_trace(cleaned):
            return cleaned
    for candidate in candidates:
        cleaned = _clean_reasoning_lines(candidate)
        if cleaned:
            return cleaned
    return original


def _build_chinese_rewrite_prompt(text: str, output_kind: str, remove_reasoning: bool = False) -> str:
    reasoning_rule = (
        "1. 删除思考过程、分析过程、草稿说明和元信息；不要输出 thinking process、Analyze User Input、Role、Constraint 等内容。\n"
        if remove_reasoning
        else "1. 只输出改写后的简体中文内容，不要解释改写过程。\n"
    )
    return f"""请把下面这段{output_kind}改写成简体中文，要求自然、流畅。
要求：
{reasoning_rule}2. 不要输出英文段落、英文标题或英文说明。
3. CV、Python、OpenCV 这类英文缩写或专有名词可以保留，但要放在中文句子里。
4. 保留原意，不新增用户没有提供的信息。
5. 最终只输出给用户看的{output_kind}正文。

原文：
{text}
"""


def _safe_generation_error(output_kind: str) -> str:
    return f"生成{output_kind}时检测到不应展示的中间分析，请重新生成。"


def _rewrite_if_needed(generator: Any, text: str, output_kind: str) -> str:
    stripped = _strip_leaked_reasoning_prefix(text)
    remove_reasoning = _leaks_reasoning_trace(stripped)
    if not remove_reasoning and not _looks_mostly_english_user_output(stripped):
        return stripped
    rewritten = str(
        generator.generate_text(_build_chinese_rewrite_prompt(stripped, output_kind, remove_reasoning=remove_reasoning))
    ).strip()
    rewritten = _strip_leaked_reasoning_prefix(rewritten)
    if rewritten and not _leaks_reasoning_trace(rewritten):
        return rewritten
    if stripped and not _leaks_reasoning_trace(stripped):
        return stripped
    return _safe_generation_error(output_kind)


class MockLearningModels:
    def __init__(
        self,
        questions: list[str] | None = None,
        readiness: list[dict[str, Any]] | None = None,
        final_answer: str = "这是一份模拟生成的个性化学习方案。",
    ) -> None:
        self.custom_questions = questions is not None
        self.questions = list(questions or ["你现在的相关基础是什么？", "你每周能投入多少时间？"])
        self.readiness = list(readiness or [{"ready": True, "reason": "模拟判断为足够。", "missing": []}])
        self.final_answer = final_answer
        self.question_index = 0
        self.readiness_index = 0

    def generate_question(self, state: DialogueState, max_turns: int = 5) -> str:
        planner_goal = str(getattr(state, "next_question_goal", "")).strip()
        if planner_goal and not self.custom_questions:
            self.question_index += 1
            return planner_goal.rstrip("？?") + "？"
        if state.mode == "general_adaptive" and not self.custom_questions:
            self.question_index += 1
            if state.task_label == "旅行规划":
                return "这次行程你更看重预算控制、轻松节奏，还是多去几个地方？"
            return "这个方案里你最想优先优化的是结果、时间，还是成本？"
        if self.question_index >= len(self.questions):
            return "你还有哪些限制或偏好需要我考虑？"
        question = self.questions[self.question_index]
        self.question_index += 1
        return question

    def judge_readiness(self, state: DialogueState, min_turns: int = 1, max_turns: int = 10) -> dict[str, Any]:
        if self.readiness_index >= len(self.readiness):
            return {"ready": True, "reason": "模拟判断为足够。", "missing": []}
        result = self.readiness[self.readiness_index]
        self.readiness_index += 1
        return result

    def generate_final_answer(self, state: DialogueState) -> str:
        if state.mode == "general_adaptive" and self.final_answer == "这是一份模拟生成的个性化学习方案。":
            return f"这是一份模拟生成的{state.final_output_label}。"
        return self.final_answer

    def build_info_schema(self, user_input: str, task_label: str, final_output_label: str) -> dict[str, Any]:
        normalized = "".join(user_input.lower().split())
        if any(term in normalized for term in ("旅行", "旅游", "行程", "日本")):
            return {
                "task_label": "旅行规划",
                "final_output_label": "个性化旅行方案",
                "fields": [
                    {"key": "goal", "label": "目的", "description": "旅行最看重什么"},
                    {"key": "time", "label": "时间", "description": "日期或天数"},
                    {"key": "budget", "label": "预算", "description": "费用范围"},
                    {"key": "people", "label": "同行人", "description": "几个人去以及关系"},
                    {"key": "preference", "label": "偏好", "description": "节奏、景点或体验偏好"},
                ],
            }
        return _default_adaptive_schema(task_label, final_output_label)


def _model_type(model_path: Path) -> str:
    config_path = model_path / "config.json"
    if not config_path.exists():
        return ""
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return ""
    return str(config.get("model_type", "")).strip()


class HuggingFaceTextGenerator:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        system_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        use_processor_chat_template: bool = False,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.use_processor_chat_template = use_processor_chat_template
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
        model_path = Path(model_path)
        if _model_type(model_path) == "qwen3_5_moe":
            try:
                from transformers import AutoModelForImageTextToText, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "Qwen3.6-35B-A3B requires a recent Transformers build with "
                    "AutoModelForImageTextToText and qwen3_5_moe support."
                ) from exc
            tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
            model = AutoModelForImageTextToText.from_pretrained(
                str(model_path),
                local_files_only=True,
                trust_remote_code=True,
                device_map=device_map,
                torch_dtype=torch_dtype,
            )
            return cls(model, tokenizer, system_prompt, max_new_tokens, temperature, top_p)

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

    def _processor_inputs(self, prompt: str) -> Any:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

    def _eos_token_id(self) -> Any:
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_token_id is not None:
            return eos_token_id
        inner_tokenizer = getattr(self.tokenizer, "tokenizer", None)
        return getattr(inner_tokenizer, "eos_token_id", None)

    def _decode(self, generated_ids: Any) -> str:
        if hasattr(self.tokenizer, "decode"):
            return self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        if hasattr(self.tokenizer, "batch_decode"):
            return self.tokenizer.batch_decode([generated_ids], skip_special_tokens=True)[0]
        raise RuntimeError("Loaded processor/tokenizer does not support decode or batch_decode")

    def generate_text(self, prompt: str) -> str:
        if self.use_processor_chat_template:
            inputs = self._processor_inputs(prompt)
        else:
            formatted_prompt = self._format_prompt(prompt)
            inputs = self.tokenizer(formatted_prompt, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(device)
        prompt_len = self._input_length(inputs)
        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "eos_token_id": self._eos_token_id(),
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
        return self._decode(generated_ids).strip()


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
            system_prompt="你是自然的主动信息收集助手。所有面向用户的输出必须使用简体中文，只提出一个承接上下文的简短追问。",
            device_map=question_device_map,
            torch_dtype=torch_dtype,
            max_new_tokens=96,
            temperature=0.2,
            top_p=0.9,
        )
        answer_generator = HuggingFaceTextGenerator.from_pretrained(
            answer_model_path,
            system_prompt="你是严谨的中文个性化方案助手。所有面向用户的输出必须使用简体中文，不要输出英文段落或英文标题。",
            device_map=answer_device_map,
            torch_dtype=torch_dtype,
            max_new_tokens=1024,
            temperature=0.0,
            top_p=0.9,
        )
        return cls(question_generator=question_generator, answer_generator=answer_generator)

    def generate_question(self, state: DialogueState, max_turns: int = 5) -> str:
        prompt = build_question_prompt(state, max_turns=max_turns)
        text = self.question_generator.generate_text(prompt)
        text = _rewrite_if_needed(self.question_generator, text, "追问")
        for prefix in ("Assistant:", "assistant:", "问题：", "澄清问题：", "答："):
            text = text.replace(prefix, "")
        return next((line.strip().strip('"“”') for line in text.splitlines() if line.strip()), "").strip()

    def judge_readiness(self, state: DialogueState, min_turns: int = 1, max_turns: int = 10) -> dict[str, Any]:
        prompt = build_readiness_prompt(state, min_turns=min_turns, max_turns=max_turns)
        return parse_readiness_json(self.answer_generator.generate_text(prompt))

    def generate_final_answer(self, state: DialogueState) -> str:
        prompt = build_final_answer_prompt(state)
        text = self.answer_generator.generate_text(prompt)
        return _rewrite_if_needed(self.answer_generator, text, "最终方案")

    def build_info_schema(self, user_input: str, task_label: str, final_output_label: str) -> dict[str, Any]:
        prompt = build_adaptive_schema_prompt(user_input)
        text = self.answer_generator.generate_text(prompt)
        return parse_adaptive_schema_json(text, task_label=task_label, final_output_label=final_output_label)
