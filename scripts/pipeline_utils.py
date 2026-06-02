#!/usr/bin/env python3
"""Shared helpers for the proactive information-gathering pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


VERB_PREFIXES = (
    "输出应",
    "输出需要",
    "方案必须",
    "方案应",
    "计划应",
    "包含",
    "给出",
    "设置",
    "明确",
    "安排",
    "设计",
    "说明",
    "提供",
    "推荐",
    "列出",
    "并",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"line {line_number}: expected a JSON object")
            records.append(value)
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_requirement(requirement: str) -> str:
    text = requirement.strip()
    changed = True
    while changed:
        changed = False
        for prefix in VERB_PREFIXES:
            if text.startswith(prefix):
                text = text[len(prefix) :].strip(" ，、。")
                changed = True
    return text


def text_matches_evidence(text: str, evidence: str) -> bool:
    if not text or not evidence:
        return False
    if evidence in text:
        return True
    core = normalize_requirement(evidence)
    return bool(core and core in text)
