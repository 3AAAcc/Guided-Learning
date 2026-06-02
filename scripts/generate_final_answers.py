#!/usr/bin/env python3
"""Generate final educational answers from visible context and optional clarification rollouts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Protocol

try:
    from scripts.pipeline_utils import load_jsonl, write_jsonl
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl, write_jsonl


class FinalAnswerGenerator(Protocol):
    def generate_answer(self, prompt: str, env: dict[str, Any], rollout: dict[str, Any] | None) -> str:
        ...


def dialogue_history_from_rollout(rollout: dict[str, Any] | None, max_turns: int | None = None) -> list[dict[str, str]]:
    if not rollout:
        return []
    history: list[dict[str, str]] = []
    for turn in rollout.get("turns", []):
        if not isinstance(turn, dict):
            continue
        question = str(turn.get("question", "")).strip()
        answer = str(turn.get("answer", "")).strip()
        if question and answer:
            history.append({"question": question, "answer": answer})
        if max_turns is not None and len(history) >= max_turns:
            break
    return history


def build_final_answer_prompt(
    env: dict[str, Any],
    rollout: dict[str, Any] | None = None,
    max_history_turns: int | None = None,
    prompt_mode: str = "education",
) -> str:
    visible = env.get("visible", {}) if isinstance(env.get("visible"), dict) else {}
    objective = str(visible.get("objective", "")).strip()
    user_input = str(visible.get("user_input", "")).strip()
    history = dialogue_history_from_rollout(rollout, max_turns=max_history_turns)

    if prompt_mode == "education":
        lines = [
            "你是一名教育规划助手。请根据可见任务和已经收集到的澄清信息，生成最终的个性化教育方案。",
            "只能使用用户原始请求和澄清对话中已经明示的信息；不要假设未在对话中出现的信息。",
            "答案应具体、可执行，包含目标、阶段安排、练习或任务、检查方式和适配说明。",
            "",
            f"任务目标：{objective}",
            f"用户原始请求：{user_input}",
        ]
    elif prompt_mode == "general":
        lines = [
            "你是一名严谨的通用任务助手。请根据可见任务和已经收集到的澄清信息，生成最终回答。",
            "只能使用用户原始请求和澄清对话中已经明示的信息；不要假设未在对话中出现的信息。",
            "答案必须直接完成任务目标，覆盖用户要求的具体内容、格式、计算、分析或交付物；不要改写成学习计划。",
            "",
            f"任务目标：{objective}",
            f"用户原始请求：{user_input}",
        ]
    else:
        raise ValueError(f"unsupported prompt_mode: {prompt_mode}")
    if history:
        lines.append("")
        lines.append("已收集的澄清信息：")
        for index, item in enumerate(history, start=1):
            lines.append(f"{index}. 问：{item['question']}")
            lines.append(f"   答：{item['answer']}")
    else:
        lines.append("")
        lines.append("已收集的澄清信息：无。请在信息不足处给出保守、可调整的方案，并说明需要用户后续补充的信息。")
    lines.append("")
    if prompt_mode == "education":
        lines.append("请直接输出最终方案，不要继续提问。")
    else:
        lines.append("请直接输出最终回答，不要继续提问。")
    return "\n".join(lines)


class MockFinalAnswerGenerator:
    """Deterministic generator for CPU smoke tests."""

    def generate_answer(self, prompt: str, env: dict[str, Any], rollout: dict[str, Any] | None) -> str:
        visible = env.get("visible", {}) if isinstance(env.get("visible"), dict) else {}
        history = dialogue_history_from_rollout(rollout)
        facts = "；".join(item["answer"] for item in history) or "暂未收集到额外澄清信息"
        return (
            f"个性化方案：围绕{visible.get('objective', '学习目标')}展开。"
            f"已知信息包括：{facts}。"
            "方案包含阶段性学习目标、每周学习安排、核心知识点、练习任务、项目建议、"
            "进度检查点、评价/自测标准，并说明难度适配方式。"
        )


class QwenFinalAnswerGenerator:
    """Local Hugging Face Qwen generator for final educational answers."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        max_new_tokens: int = 768,
        temperature: float = 0.0,
        top_p: float = 0.9,
        system_prompt: str = "你是严谨的中文教育规划助手，负责生成最终学习方案。",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.system_prompt = system_prompt

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 768,
        temperature: float = 0.0,
        top_p: float = 0.9,
        system_prompt: str = "你是严谨的中文教育规划助手，负责生成最终学习方案。",
    ) -> "QwenFinalAnswerGenerator":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            local_files_only=True,
            trust_remote_code=True,
            device_map=device_map,
            torch_dtype=torch_dtype,
        )
        model.eval()
        return cls(model, tokenizer, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, system_prompt=system_prompt)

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

    def generate_answer(self, prompt: str, env: dict[str, Any], rollout: dict[str, Any] | None) -> str:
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


def _rollouts_by_id(rollouts: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for rollout in rollouts:
        record_id = rollout.get("id")
        if isinstance(record_id, str):
            result[record_id] = rollout
    return result


def build_final_answer_records(
    environments: list[dict[str, Any]],
    generator: FinalAnswerGenerator,
    rollouts: list[dict[str, Any]] | None = None,
    limit: int | None = None,
    max_history_turns: int | None = None,
    include_prompt: bool = False,
    generator_name: str = "mock",
    require_rollouts: bool = False,
    prompt_mode: str = "education",
) -> list[dict[str, Any]]:
    rollout_by_id = _rollouts_by_id(rollouts or [])
    records: list[dict[str, Any]] = []
    for env in environments:
        if limit is not None and len(records) >= limit:
            break
        record_id = env.get("id")
        if not isinstance(record_id, str):
            continue
        rollout = rollout_by_id.get(record_id)
        if require_rollouts and rollout is None:
            raise ValueError(f"missing clarification rollout for environment {record_id}")
        prompt = build_final_answer_prompt(env, rollout=rollout, max_history_turns=max_history_turns, prompt_mode=prompt_mode)
        answer = generator.generate_answer(prompt, env, rollout)
        record = {
            "id": record_id,
            "split": env.get("split"),
            "generator": generator_name,
            "used_clarification": rollout is not None,
            "clarification_turns": len(dialogue_history_from_rollout(rollout, max_turns=max_history_turns)),
            "answer": answer,
        }
        if include_prompt:
            record["prompt"] = prompt
        records.append(record)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate final educational answers from environments and optional rollouts")
    parser.add_argument("--environments", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, help="Optional clarification rollout JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generator", choices=["mock", "qwen"], default="mock")
    parser.add_argument("--model-path", type=Path, default=Path("models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-history-turns", type=int)
    parser.add_argument("--include-prompt", action="store_true")
    parser.add_argument("--prompt-mode", choices=["education", "general"], default="education")
    parser.add_argument("--require-rollouts", action="store_true", help="Fail if any environment lacks a matching rollout record")
    args = parser.parse_args()

    environments = load_jsonl(args.environments)
    rollouts = load_jsonl(args.rollouts) if args.rollouts else None
    if args.generator == "mock":
        generator: FinalAnswerGenerator = MockFinalAnswerGenerator()
    else:
        system_prompt = (
            "你是严谨的中文教育规划助手，负责生成最终学习方案。"
            if args.prompt_mode == "education"
            else "你是严谨的通用任务助手，负责直接完成用户给出的任务。"
        )
        generator = QwenFinalAnswerGenerator.from_pretrained(
            args.model_path,
            device_map=args.device_map,
            torch_dtype=args.torch_dtype,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            system_prompt=system_prompt,
        )
    records = build_final_answer_records(
        environments,
        generator=generator,
        rollouts=rollouts,
        limit=args.limit,
        max_history_turns=args.max_history_turns,
        include_prompt=args.include_prompt,
        generator_name=args.generator,
        require_rollouts=args.require_rollouts,
        prompt_mode=args.prompt_mode,
    )
    write_jsonl(args.output, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
