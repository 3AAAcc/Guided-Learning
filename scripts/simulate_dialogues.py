#!/usr/bin/env python3
"""Generate clarification dialogues for RL environment records.

Local mode is deterministic and free. API mode uses an OpenAI-compatible
chat-completions endpoint configured by config/api_config.json.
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


QUESTION_TEMPLATES = {
    "learner_background": "你的学习背景或当前身份是什么？",
    "prior_knowledge": "你现在已经掌握了哪些相关基础？",
    "learning_goal": "你希望通过这次学习达到什么具体目标？",
    "time_budget": "你每周或每天能投入多少学习时间？",
    "constraints": "目前最影响你学习推进的限制是什么？",
    "learning_preference": "你更适合或更喜欢哪种学习方式？",
    "assessment_context": "这次学习是否有考试、项目或展示等验收场景？",
}

ChatFn = Callable[[dict[str, Any], list[dict[str, str]]], str]


def load_api_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    required = ["base_url", "api_key", "model"]
    missing = [key for key in required if not str(config.get(key, "")).strip()]
    if missing:
        raise ValueError(
            f"API config is missing {missing}. Fill config/api_config.json with an "
            "OpenAI-compatible chat-completions endpoint, key, and model."
        )
    return config


def call_chat_completions(config: dict[str, Any], messages: list[dict[str, str]]) -> str:
    payload = {
        "model": config["model"],
        "messages": messages,
        "temperature": config.get("temperature", 0.4),
        "max_tokens": config.get("max_tokens", 4096),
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
        raise RuntimeError(f"LLM API request failed: {exc}") from exc

    body = json.loads(raw)
    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Unexpected API response shape from chat-completions endpoint") from exc


def _strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = [line for line in stripped.splitlines() if not line.strip().startswith("```")]
        stripped = "\n".join(lines).strip()
    return stripped


def parse_dialogue_response(text: str) -> dict[str, Any]:
    parsed = json.loads(_strip_markdown_fence(text))
    if not isinstance(parsed, dict):
        raise ValueError("dialogue response must be a JSON object")
    turns = parsed.get("turns")
    if not isinstance(turns, list):
        raise ValueError("dialogue response must contain a turns list")
    normalized_turns: list[dict[str, Any]] = []
    for index, turn in enumerate(turns, start=1):
        if not isinstance(turn, dict):
            raise ValueError(f"turn {index} must be a JSON object")
        question = str(turn.get("question", "")).strip()
        answer = str(turn.get("answer", "")).strip()
        raw_indices = turn.get("source_evidence_indices", [])
        if not isinstance(raw_indices, list):
            raw_indices = []
        source_indices = [value for value in raw_indices if isinstance(value, int)]
        if not question or not answer:
            raise ValueError(f"turn {index} must contain non-empty question and answer")
        normalized_turns.append(
            {
                "question": question,
                "answer": answer,
                "source_evidence_indices": source_indices,
            }
        )
    return {"turns": normalized_turns, "stopped": bool(parsed.get("stopped", False))}


def _question_for_evidence(item: dict[str, Any]) -> str:
    key = str(item.get("key", ""))
    if item.get("kind") == "profile_field":
        return QUESTION_TEMPLATES.get(key, "还有哪些个人情况会影响学习安排？")
    return f"最终方案是否需要特别覆盖：{item.get('text', '')}？"


def generate_local_dialogue(env: dict[str, Any], max_turns: int = 5) -> dict[str, Any]:
    turns: list[dict[str, Any]] = []
    profile_items = [
        item for item in env.get("evidence_items", []) if item.get("kind") == "profile_field"
    ]
    output_items = [
        item for item in env.get("evidence_items", []) if item.get("kind") == "output_requirement"
    ]
    candidates = profile_items + output_items

    for item in candidates[:max_turns]:
        evidence_index = item["index"]
        evidence_text = item["text"]
        turns.append(
            {
                "question": _question_for_evidence(item),
                "answer": f"这个信息是：{evidence_text}",
                "source_evidence_indices": [evidence_index],
            }
        )

    return {
        "id": env["id"],
        "task_type": env.get("task_type"),
        "domain": env.get("domain"),
        "difficulty": env.get("difficulty"),
        "split": env.get("split"),
        "visible": env.get("visible"),
        "turns": turns,
        "stopped": len(turns) < max_turns,
    }


def build_api_messages(env: dict[str, Any], max_turns: int) -> list[dict[str, str]]:
    evidence_lines = []
    for item in env.get("evidence_items", []):
        evidence_lines.append(
            f"[{item.get('index')}] kind={item.get('kind')} key={item.get('key')} text={item.get('text')}"
        )
    prompt = f"""你要为主动信息收集训练数据生成一段中文澄清对话。

角色设定：
- Assistant 只能看到显式信息 visible，必须主动提问，不能直接给完整学习方案。
- User Oracle 持有隐藏 evidence，只能根据 evidence 回答，不要编造 evidence 之外的信息。
- 每轮 assistant question 应尽量询问尚未暴露、对个性化教育方案有价值的信息。

显式信息 visible：
objective: {env.get('visible', {}).get('objective', '')}
user_input: {env.get('visible', {}).get('user_input', '')}

隐藏 evidence，assistant 不可见，但 oracle 可用于回答：
{chr(10).join(evidence_lines)}

输出要求：
- 最多生成 {max_turns} 轮。
- 每轮必须包含 question、answer、source_evidence_indices。
- source_evidence_indices 必须引用上方 evidence 的整数 index。
- answer 必须忠实对应 source_evidence_indices 中的信息。
- 优先覆盖学习者背景、已有基础、目标、时间预算、约束、学习偏好。
- 只输出 JSON object，不要 Markdown，不要解释。

JSON 格式：
{{
  "turns": [
    {{"question": "...", "answer": "...", "source_evidence_indices": [0]}}
  ],
  "stopped": false
}}
"""
    return [
        {"role": "system", "content": "你是严格的数据集对话生成器，只输出可解析 JSON。"},
        {"role": "user", "content": prompt},
    ]


def _dialogue_record_from_response(env: dict[str, Any], parsed: dict[str, Any], max_turns: int) -> dict[str, Any]:
    turns = parsed["turns"][:max_turns]
    return {
        "id": env["id"],
        "task_type": env.get("task_type"),
        "domain": env.get("domain"),
        "difficulty": env.get("difficulty"),
        "split": env.get("split"),
        "visible": env.get("visible"),
        "turns": turns,
        "stopped": bool(parsed.get("stopped", False)) or len(turns) < max_turns,
    }


def generate_api_dialogue(
    env: dict[str, Any],
    config: dict[str, Any],
    max_turns: int = 5,
    chat_fn: ChatFn = call_chat_completions,
    retries: int = 2,
) -> dict[str, Any]:
    messages = build_api_messages(env, max_turns=max_turns)
    last_error: Exception | None = None
    for attempt in range(1, retries + 2):
        try:
            content = chat_fn(config, messages)
            parsed = parse_dialogue_response(content)
            return _dialogue_record_from_response(env, parsed, max_turns=max_turns)
        except Exception as exc:
            last_error = exc
            if attempt > retries:
                break
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"failed to generate API dialogue for {env.get('id')}") from last_error


def generate_local_dialogues(environments: list[dict[str, Any]], max_turns: int = 5) -> list[dict[str, Any]]:
    return [generate_local_dialogue(env, max_turns=max_turns) for env in environments]


def generate_api_dialogues(
    environments: list[dict[str, Any]], config: dict[str, Any], max_turns: int = 5, retries: int = 2
) -> list[dict[str, Any]]:
    return [generate_api_dialogue(env, config, max_turns=max_turns, retries=retries) for env in environments]


def generate_api_dialogues_with_checkpoint(
    environments: list[dict[str, Any]],
    config: dict[str, Any],
    output: Path,
    max_turns: int = 5,
    retries: int = 2,
    resume: bool = False,
    sleep_seconds: float = 0.0,
) -> list[dict[str, Any]]:
    dialogues: list[dict[str, Any]] = []
    if resume and output.exists():
        dialogues = load_jsonl(output)
    seen_ids = {dialogue.get("id") for dialogue in dialogues}
    total = len(environments)
    for position, env in enumerate(environments, start=1):
        if env.get("id") in seen_ids:
            print(f"skipping {env.get('id')} ({position}/{total})", flush=True)
            continue
        print(f"generating {env.get('id')} ({position}/{total})", flush=True)
        dialogue = generate_api_dialogue(env, config, max_turns=max_turns, retries=retries)
        dialogues.append(dialogue)
        seen_ids.add(dialogue.get("id"))
        write_jsonl(output, dialogues)
        print(f"wrote {len(dialogues)} dialogues to {output}", flush=True)
        if sleep_seconds:
            time.sleep(sleep_seconds)
    return dialogues


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate clarification dialogues")
    parser.add_argument("--input", type=Path, default=Path("data/rl_environments.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/dialogues.jsonl"))
    parser.add_argument("--mode", choices=["local", "api"], default="local")
    parser.add_argument("--api-config", type=Path, default=Path("config/api_config.json"))
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    args = parser.parse_args()

    environments = load_jsonl(args.input)
    if args.limit is not None:
        environments = environments[: args.limit]

    if args.mode == "api":
        config = load_api_config(args.api_config)
        generate_api_dialogues_with_checkpoint(
            environments,
            config,
            args.output,
            max_turns=args.max_turns,
            retries=args.retries,
            resume=args.resume,
            sleep_seconds=args.sleep_seconds,
        )
    else:
        dialogues = generate_local_dialogues(environments, max_turns=args.max_turns)
        write_jsonl(args.output, dialogues)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
