#!/usr/bin/env python3
"""Fixed User Oracle for proactive information-gathering rollouts.

The oracle is an environment component, not the trainable policy. It sees hidden
evidence and answers Qwen-generated questions using only that evidence.
"""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

try:
    from scripts.pipeline_utils import load_jsonl, write_jsonl
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl, write_jsonl

ChatFn = Callable[[dict[str, Any], list[dict[str, str]]], str]


def load_api_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    missing = [key for key in ["base_url", "api_key", "model"] if not str(config.get(key, "")).strip()]
    if missing:
        raise ValueError(f"API config is missing {missing}")
    return config


def call_chat_completions(config: dict[str, Any], messages: list[dict[str, str]]) -> str:
    payload = {
        "model": config["model"],
        "messages": messages,
        "temperature": config.get("temperature", 0.2),
        "max_tokens": config.get("max_tokens", 1024),
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        config["base_url"],
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config['api_key']}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=int(config.get("timeout_seconds", 60))) as response:
            raw = response.read().decode("utf-8")
    except (urllib.error.URLError, http.client.IncompleteRead, socket.timeout) as exc:
        raise RuntimeError(f"Oracle API request failed: {exc}") from exc

    body = json.loads(raw)
    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Unexpected chat-completions response shape") from exc


def format_history(history: list[dict[str, str]] | None) -> str:
    if not history:
        return "无"
    lines: list[str] = []
    for index, turn in enumerate(history, start=1):
        lines.append(f"第{index}轮 Assistant 问：{str(turn.get('question', '')).strip()}")
        lines.append(f"第{index}轮 User 答：{str(turn.get('answer', '')).strip()}")
    return "\n".join(lines)


def build_oracle_messages(
    env: dict[str, Any], question: str, history: list[dict[str, str]] | None = None
) -> list[dict[str, str]]:
    visible = env.get("visible", {})
    evidence_lines = []
    for item in env.get("evidence_items", []):
        evidence_lines.append(
            f"[{item.get('index')}] kind={item.get('kind')} key={item.get('key')} text={item.get('text')}"
        )
    prompt = f"""你是主动信息收集训练环境中的 User Oracle。

你要扮演用户本人，只回答事实，不要给建议，不要替 Assistant 制定方案。
你可以看到用户显式信息和隐藏 source evidence。Assistant 正在提问。你的任务是：
1. 只根据隐藏 source evidence 回答 Assistant 的问题；
2. 不要编造 source evidence 中没有的信息；
3. 返回回答所依据的 evidence index；
4. 如果问题不能从隐藏 evidence 中回答，给出自然的简短回答，并返回空 evidence_indices。
5. answer 字段必须像用户自然回复，只陈述个人情况、目标、偏好、限制或需求；不要出现“建议”“应该”“适合”“可以学习”等指导性表达。

显式信息：
objective: {visible.get('objective', '')}
user_input: {visible.get('user_input', '')}

隐藏 source evidence：
{chr(10).join(evidence_lines)}

已有对话：
{format_history(history)}

Assistant 当前问题：
{question}

只输出 JSON，不要输出 Markdown，不要解释。格式：
{{"answer": "...", "evidence_indices": [0, 2]}}
"""
    return [
        {"role": "system", "content": "你是严格的 User Oracle，只输出可解析 JSON。"},
        {"role": "user", "content": prompt},
    ]


def _strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = [line for line in stripped.splitlines() if not line.strip().startswith("```")]
        stripped = "\n".join(lines).strip()
    return stripped


def parse_oracle_response(text: str) -> dict[str, Any]:
    parsed = json.loads(_strip_markdown_fence(text))
    if not isinstance(parsed, dict):
        raise ValueError("oracle response must be a JSON object")
    answer = str(parsed.get("answer", "")).strip()
    if not answer:
        raise ValueError("oracle response answer must be non-empty")
    indices = parsed.get("evidence_indices", [])
    if not isinstance(indices, list):
        indices = []
    return {"answer": answer, "evidence_indices": [value for value in indices if isinstance(value, int)]}


def validate_evidence_indices(indices: list[Any], env: dict[str, Any]) -> list[int]:
    valid_indices = {
        item.get("index") for item in env.get("evidence_items", []) if isinstance(item.get("index"), int)
    }
    seen: set[int] = set()
    filtered: list[int] = []
    for value in indices:
        if isinstance(value, int) and value in valid_indices and value not in seen:
            filtered.append(value)
            seen.add(value)
    return filtered


def oracle_answer_question(
    env: dict[str, Any],
    question: str,
    history: list[dict[str, str]] | None,
    config: dict[str, Any],
    chat_fn: ChatFn = call_chat_completions,
    retries: int = 2,
) -> dict[str, Any]:
    messages = build_oracle_messages(env, question=question, history=history)
    last_error: Exception | None = None
    for attempt in range(1, retries + 2):
        try:
            parsed = parse_oracle_response(chat_fn(config, messages))
            parsed["evidence_indices"] = validate_evidence_indices(parsed["evidence_indices"], env)
            return parsed
        except Exception as exc:
            last_error = exc
            if attempt > retries:
                break
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"failed to answer oracle question for {env.get('id')}") from last_error


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the fixed User Oracle one question for one environment")
    parser.add_argument("--input", type=Path, required=True, help="PPO/environment JSONL file")
    parser.add_argument("--id", required=True, help="Record id to query")
    parser.add_argument("--question", required=True)
    parser.add_argument("--api-config", type=Path, default=Path("config/api_config.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    records = load_jsonl(args.input)
    env = next((record for record in records if record.get("id") == args.id), None)
    if env is None:
        raise ValueError(f"record id not found: {args.id}")
    result = oracle_answer_question(
        env,
        question=args.question,
        history=[],
        config=load_api_config(args.api_config),
        retries=args.retries,
    )
    output_record = {"id": args.id, "question": args.question, **result}
    if args.output:
        write_jsonl(args.output, [output_record])
    else:
        print(json.dumps(output_record, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
