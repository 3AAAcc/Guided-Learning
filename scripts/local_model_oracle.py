#!/usr/bin/env python3
"""Local model User Oracle for offline PPO rollouts.

This oracle runs a local Hugging Face causal LM, such as Qwen2.5-72B-Instruct,
and asks it to answer Qwen-policy questions using only hidden evidence items.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from scripts.oracle_client import format_history, validate_evidence_indices
except ModuleNotFoundError:
    from oracle_client import format_history, validate_evidence_indices


def _strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = [line for line in stripped.splitlines() if not line.strip().startswith("```")]
        stripped = "\n".join(lines).strip()
    return stripped


def _parse_local_oracle_response_fields(text: str) -> dict[str, Any]:
    parsed = json.loads(_strip_markdown_fence(text))
    if not isinstance(parsed, dict):
        raise ValueError("local oracle response must be a JSON object")
    indices = parsed.get("evidence_indices", [])
    if not isinstance(indices, list):
        indices = []
    return {
        "answer": str(parsed.get("answer", "")).strip(),
        "evidence_indices": [value for value in indices if isinstance(value, int)],
    }


def parse_local_oracle_response(text: str) -> dict[str, Any]:
    parsed = _parse_local_oracle_response_fields(text)
    if not parsed["answer"]:
        raise ValueError("local oracle answer must be non-empty")
    return parsed


def _fallback_answer_from_evidence(env: dict[str, Any], evidence_indices: list[int]) -> str:
    evidence_by_index = {item.get("index"): str(item.get("text", "")).strip() for item in env.get("evidence_items", [])}
    evidence_texts = [evidence_by_index[index] for index in evidence_indices if evidence_by_index.get(index)]
    if evidence_texts:
        return "；".join(evidence_texts)
    return "这个问题在已知隐藏信息中没有对应内容。"


class LocalModelOracle:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        max_new_tokens: int = 192,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        if hasattr(self.model, "eval"):
            self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 192,
        temperature: float = 0.0,
        top_p: float = 0.9,
        max_memory: dict[int | str, str] | None = None,
    ) -> "LocalModelOracle":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
        model_kwargs = {
            "local_files_only": True,
            "trust_remote_code": True,
            "device_map": device_map,
            "torch_dtype": torch_dtype,
        }
        if max_memory is not None:
            model_kwargs["max_memory"] = max_memory
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **model_kwargs)
        return cls(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def build_prompt(
        self, env: dict[str, Any], question: str, history: list[dict[str, str]] | None = None
    ) -> str:
        visible = env.get("visible", {})
        evidence_lines = []
        for item in env.get("evidence_items", []):
            evidence_lines.append(
                f"[{item.get('index')}] kind={item.get('kind')} key={item.get('key')} text={item.get('text')}"
            )
        return f"""你是主动信息收集训练环境中的固定 User Oracle。

你要扮演用户本人，只回答事实，不要给建议，不要替 Assistant 制定方案。
你可以看到用户显式信息和隐藏 evidence。Assistant 正在提问。你的任务是：
1. 只根据隐藏 evidence 回答 Assistant 的问题；
2. 不要编造 evidence 中没有的信息；
3. 返回回答所依据的 evidence index；
4. 如果问题不能从隐藏 evidence 中回答，给出简短自然回答，并返回空 evidence_indices。
5. answer 字段必须像用户自然回复，只陈述个人情况、目标、偏好、限制或需求；不要出现“建议”“应该”“适合”“可以学习”等指导性表达。

显式信息：
objective: {visible.get('objective', '')}
user_input: {visible.get('user_input', '')}

隐藏 evidence：
{chr(10).join(evidence_lines)}

已有对话：
{format_history(history)}

Assistant 当前问题：
{question}

只输出 JSON，不要输出 Markdown，不要解释。格式：
{{"answer": "...", "evidence_indices": [0, 2]}}
"""

    def _format_chat_prompt(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": "你是严格的 User Oracle，只输出可解析 JSON。"},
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

    def answer_question(
        self, env: dict[str, Any], question: str, history: list[dict[str, str]] | None = None
    ) -> dict[str, Any]:
        prompt = self._format_chat_prompt(self.build_prompt(env, question, history=history))
        inputs = self.tokenizer(prompt, return_tensors="pt")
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
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        try:
            parsed = parse_local_oracle_response(text)
            parsed["evidence_indices"] = validate_evidence_indices(parsed["evidence_indices"], env)
            return parsed
        except ValueError as exc:
            try:
                parsed = _parse_local_oracle_response_fields(text)
            except ValueError:
                parsed = {"answer": "", "evidence_indices": []}
            parsed["evidence_indices"] = validate_evidence_indices(parsed["evidence_indices"], env)
            parsed["answer"] = parsed["answer"] or _fallback_answer_from_evidence(env, parsed["evidence_indices"])
            parsed["oracle_fallback"] = True
            parsed["oracle_error"] = f"local oracle fallback: {exc}"
            return parsed
