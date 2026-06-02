#!/usr/bin/env python3
"""Build user-answerable output preference evidence from task records."""

from __future__ import annotations

from typing import Any

DEFAULT_PREFERENCES = [
    {"key": "plan_granularity", "text": "希望学习计划细化到每日或每周任务。"},
    {"key": "format_preference", "text": "希望最终方案用表格或清单呈现，便于执行。"},
    {"key": "evaluation_preference", "text": "希望方案包含可检查学习效果的自测或评价标准。"},
]

TASK_TYPE_PREFERENCES = {
    "skill_learning": [
        {"key": "practice_output", "text": "希望方案明确练习产出和阶段性检查方式。"},
    ],
    "exam_preparation": [
        {"key": "exam_tracking", "text": "希望方案包含模考安排、错题复盘和分数目标跟踪。"},
    ],
    "project_based": [
        {"key": "deliverable_preference", "text": "希望先明确项目最终交付物形式和验收标准。"},
    ],
    "diagnosis_remediation": [
        {"key": "remediation_report", "text": "希望方案包含问题诊断结果、补救优先级和复查标准。"},
    ],
}


def normalize_askable_output_preferences(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    preferences: list[dict[str, str]] = []
    for index, item in enumerate(value):
        if isinstance(item, str):
            text = item.strip()
            if text:
                preferences.append({"key": f"preference_{index}", "text": text})
        elif isinstance(item, dict):
            text = str(item.get("text", "")).strip()
            if text:
                key = str(item.get("key") or f"preference_{index}").strip()
                preferences.append({"key": key, "text": text})
    return preferences


def derive_askable_output_preferences(task: dict[str, Any]) -> list[dict[str, str]]:
    explicit = normalize_askable_output_preferences(task.get("askable_output_preferences"))
    if explicit:
        return explicit
    task_type = str(task.get("task_type", "")).strip()
    preferences = [dict(item) for item in DEFAULT_PREFERENCES]
    preferences.extend(dict(item) for item in TASK_TYPE_PREFERENCES.get(task_type, []))
    return preferences
