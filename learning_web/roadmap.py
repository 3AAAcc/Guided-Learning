from __future__ import annotations

import json
import re
from typing import Any

from learning_web.model_clients import strip_markdown_fence


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def normalize_roadmap(raw: Any) -> list[dict[str, object]]:
    items = raw.get("roadmap", raw) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    normalized: list[dict[str, object]] = []
    for index, item in enumerate(items[:6], start=1):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        stage = str(item.get("stage", "")).strip() or f"阶段 {index}"
        normalized.append({
            "stage": stage,
            "title": title,
            "duration": str(item.get("duration", "")).strip(),
            "tasks": _as_str_list(item.get("tasks", [])),
            "rationale": _as_str_list(item.get("rationale", [])),
            "checkpoints": _as_str_list(item.get("checkpoints", [])),
        })
    return normalized


def parse_roadmap_json(text: str) -> list[dict[str, object]]:
    try:
        return normalize_roadmap(json.loads(strip_markdown_fence(text)))
    except Exception:
        return []


def fallback_extract_roadmap(markdown: str) -> list[dict[str, object]]:
    lines = str(markdown or "").splitlines()
    nodes: list[dict[str, object]] = []
    heading_pattern = re.compile(r"^\s*#{1,3}\s*(?:阶段\s*([0-9一二三四五六七八九十]+)[：:、.\s]*)?(.+?)\s*$")
    for line in lines:
        match = heading_pattern.match(line)
        if not match:
            continue
        title = match.group(2).strip()
        if not title or ("方案" in title and not nodes):
            continue
        stage_num = match.group(1)
        stage = f"阶段 {stage_num}" if stage_num else f"阶段 {len(nodes) + 1}"
        nodes.append({
            "stage": stage,
            "title": title,
            "duration": "",
            "tasks": [],
            "rationale": [],
            "checkpoints": [],
        })
        if len(nodes) >= 6:
            break
    if nodes:
        return nodes
    return [{
        "stage": "阶段 1",
        "title": "执行当前个性化方案",
        "duration": "",
        "tasks": [],
        "rationale": [],
        "checkpoints": [],
    }]
