#!/usr/bin/env python3
"""Evaluate final answers with a checklist judge model."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Protocol

try:
    from scripts.pipeline_utils import load_jsonl, write_jsonl
    from scripts.evaluate_outputs import summarize_evaluations
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl, write_jsonl
    from evaluate_outputs import summarize_evaluations


class ChecklistJudge(Protocol):
    name: str

    def judge(self, prompt: str, requirements: list[str], answer: str) -> list[dict[str, Any]]:
        ...


def output_requirements_from_env(env: dict[str, Any]) -> list[str]:
    return [
        str(item.get("text", "")).strip()
        for item in env.get("evidence_items", [])
        if item.get("kind") == "output_requirement" and str(item.get("text", "")).strip()
    ]


def build_judge_prompt(env: dict[str, Any], answer_record: dict[str, Any]) -> str:
    requirements = output_requirements_from_env(env)
    answer = str(answer_record.get("answer", ""))
    checklist = "\n".join(f"{idx}. {item}" for idx, item in enumerate(requirements, start=1))
    visible = env.get("visible", {})
    return f"""You are a strict evaluation judge. Score whether the final answer satisfies each checklist item.

Task objective:
{visible.get('objective', '')}

User input:
{visible.get('user_input', '')}

Checklist items:
{checklist}

Final answer:
{answer}

Return only JSON with this schema:
{{"judgments": [{{"index": 1, "covered": true, "reason": "short reason"}}]}}
Use true only when the answer clearly satisfies the checklist item. Do not give credit for vague or unrelated text.
"""


class MockChecklistJudge:
    name = "mock"

    def judge(self, prompt: str, requirements: list[str], answer: str) -> list[dict[str, Any]]:
        lower_answer = answer.lower()
        judgments = []
        for index, requirement in enumerate(requirements, start=1):
            covered = requirement.lower() in lower_answer
            judgments.append({"index": index, "requirement": requirement, "covered": covered, "reason": "substring match" if covered else "not found"})
        return judgments


class QwenChecklistJudge:
    name = "qwen"

    def __init__(self, model: Any, tokenizer: Any, max_new_tokens: int = 512, temperature: float = 0.0) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    @classmethod
    def from_pretrained(
        cls,
        model_path: Path,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> "QwenChecklistJudge":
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
        return cls(model=model, tokenizer=tokenizer, max_new_tokens=max_new_tokens, temperature=temperature)

    def _format_prompt(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": "You are a strict checklist evaluator."},
                {"role": "user", "content": prompt},
            ]
            try:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                return prompt
        return prompt

    def _parse_json(self, text: str) -> dict[str, Any]:
        decoder = json.JSONDecoder()
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        if match:
            return decoder.raw_decode(match.group(1).strip())[0]
        start = text.find("{")
        if start >= 0:
            return decoder.raw_decode(text[start:].strip())[0]
        raise ValueError("judge did not return JSON")

    def judge(self, prompt: str, requirements: list[str], answer: str) -> list[dict[str, Any]]:
        formatted = self._format_prompt(prompt)
        inputs = self.tokenizer(formatted, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(device)
        prompt_len = int(inputs["input_ids"].shape[-1]) if isinstance(inputs, dict) and "input_ids" in inputs else 0
        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "eos_token_id": getattr(self.tokenizer, "eos_token_id", None),
        }
        if self.temperature > 0:
            generation_kwargs["temperature"] = self.temperature
        outputs = self.model.generate(**inputs, **generation_kwargs)
        generated = outputs[0][prompt_len:] if prompt_len else outputs[0]
        parsed = self._parse_json(self.tokenizer.decode(generated, skip_special_tokens=True))
        raw_judgments = parsed.get("judgments", [])
        judgments = []
        for index, requirement in enumerate(requirements, start=1):
            raw = next((item for item in raw_judgments if int(item.get("index", -1)) == index), {}) if isinstance(raw_judgments, list) else {}
            judgments.append(
                {
                    "index": index,
                    "requirement": requirement,
                    "covered": bool(raw.get("covered", False)),
                    "reason": str(raw.get("reason", "")),
                }
            )
        return judgments


def evaluate_answer_with_judge(env: dict[str, Any], answer_record: dict[str, Any], judge: ChecklistJudge) -> dict[str, Any]:
    requirements = output_requirements_from_env(env)
    prompt = build_judge_prompt(env, answer_record)
    judgments = judge.judge(prompt, requirements, str(answer_record.get("answer", "")))
    covered = [item for item in judgments if bool(item.get("covered"))]
    total = len(requirements)
    return {
        "id": env["id"],
        "split": env.get("split"),
        "judge": judge.name,
        "covered_count": len(covered),
        "total_requirements": total,
        "coverage": len(covered) / total if total else 0.0,
        "judgments": judgments,
    }


def evaluate_answers_with_judge(
    environments: list[dict[str, Any]], answers: list[dict[str, Any]], judge: ChecklistJudge
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    env_by_id = {env["id"]: env for env in environments}
    results = []
    for answer in answers:
        env = env_by_id.get(answer.get("id"))
        if env is None:
            raise ValueError(f"missing environment for answer {answer.get('id')}")
        results.append(evaluate_answer_with_judge(env, answer, judge))
    summary = summarize_evaluations(results)
    summary["judge"] = judge.name
    return results, summary


def build_judge(args: argparse.Namespace) -> ChecklistJudge:
    if args.judge == "mock":
        return MockChecklistJudge()
    if args.judge == "qwen":
        return QwenChecklistJudge.from_pretrained(
            args.model_path,
            device_map=args.device_map,
            torch_dtype=args.torch_dtype,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
    raise ValueError(f"unsupported judge: {args.judge}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate final answers with a fixed checklist judge")
    parser.add_argument("--environments", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--judge", choices=["mock", "qwen"], default="mock")
    parser.add_argument("--model-path", type=Path, default=Path("models/Qwen2.5-72B-Instruct"))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    judge = build_judge(args)
    results, summary = evaluate_answers_with_judge(load_jsonl(args.environments), load_jsonl(args.answers), judge)
    write_jsonl(args.output, results)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
