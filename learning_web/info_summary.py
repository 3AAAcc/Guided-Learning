from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from learning_web.dialogue_state import DialogueState
from learning_web.explainers import normalize_profile_status


@dataclass(frozen=True)
class InfoCategory:
    key: str
    label: str
    missing_aliases: tuple[str, ...]
    patterns: tuple[str, ...]


INFO_CATEGORIES = (
    InfoCategory(
        key="learning_goal",
        label="学习目标",
        missing_aliases=("学习目标", "目标", "目标成果", "目标成果形式"),
        patterns=(
            r"目标是[^，。；\n]*",
            r"希望[^，。；\n]*",
            r"为了[^，。；\n]*",
            r"想学[^，。；\n]*",
            r"[^，。；\n]*(?:想刷|找工作|求职|面试|技术面)[^，。；\n]*",
        ),
    ),
    InfoCategory(
        key="prior_knowledge",
        label="已有基础",
        missing_aliases=("已有基础", "基础", "知识基础", "编程基础"),
        patterns=(r"[^，。；\n]*零基础[^，。；\n]*", r"[^，。；\n]*(?:基础|学过|会一点|了解过|没做过|完全新手|新手)[^，。；\n]*"),
    ),
    InfoCategory(
        key="time_budget",
        label="可投入时间",
        missing_aliases=("可投入时间", "时间", "学习时间", "每周时间"),
        patterns=(r"[^，。；\n]*(?:每周|每天|每日|小时|分钟|周末|晚上|时间)[^，。；\n]*",),
    ),
    InfoCategory(
        key="constraints",
        label="学习限制",
        missing_aliases=("学习限制", "限制", "困难", "约束"),
        patterns=(r"[^，。；\n]*(?:限制|困难|担心|容易|没时间|卡住|薄弱|问题)[^，。；\n]*",),
    ),
    InfoCategory(
        key="learning_preference",
        label="学习偏好",
        missing_aliases=("学习偏好", "偏好", "学习方式", "练习方式"),
        patterns=(r"[^，。；\n]*(?:偏好|喜欢|项目式|视频|练习|实战|阅读|互动)[^，。；\n]*",),
    ),
    InfoCategory(
        key="output_preference",
        label="输出偏好",
        missing_aliases=("输出形式", "方案粒度", "评价/自测标准", "交付物", "目标成果形式"),
        patterns=(r"[^，。；\n]*(?:表格|清单|详细|简洁|分阶段|自测|检查|验收|输出)[^，。；\n]*",),
    ),
)


def _dialogue_text(state: DialogueState) -> str:
    parts = [state.user_input]
    for turn in state.history:
        parts.append(turn.answer)
    return "\n".join(part for part in parts if part)


def _missing_labels(state: DialogueState) -> set[str]:
    readiness = state.readiness if isinstance(state.readiness, dict) else {}
    missing = readiness.get("missing", []) if isinstance(readiness, dict) else []
    if not isinstance(missing, list):
        return set()
    return {str(item).strip() for item in missing if str(item).strip()}


def _matches_missing(category: InfoCategory, missing_labels: Iterable[str]) -> bool:
    for label in missing_labels:
        if label in category.missing_aliases:
            return True
        if any(alias in label or label in alias for alias in category.missing_aliases):
            return True
    return False


def _first_match(text: str, patterns: tuple[str, ...]) -> str:
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(0).strip(" ，。；\n")
    return ""


def _adaptive_field_value(text: str, label: str, description: str = "") -> str:
    hint = f"{label}{description}"
    patterns: list[str] = []
    if any(term in hint for term in ("目的地", "地点", "去哪里")):
        patterns.extend([r"(?:日本|东京|大阪|京都|上海|北京|广州|深圳|杭州|成都|云南|新疆|欧洲|美国|泰国|韩国)[^，。；\n]*"])
    if any(term in hint for term in ("目的", "目标", "达成")):
        patterns.extend([r"[^，。；\n]*(?:想要|希望|为了|目标是|看重)[^，。；\n]*"])
    if any(term in hint for term in ("时间", "日期", "天数", "周期")):
        patterns.extend([r"[^，。；\n]*(?:\d+\s*(?:天|日|周|个月|小时|分钟)|每天|每周|周末|晚上)[^，。；\n]*"])
    if any(term in hint for term in ("预算", "费用", "投入", "资源")):
        patterns.extend([r"[^，。；\n]*(?:预算|一万|\d+\s*(?:元|块|万)|以内|左右)[^，。；\n]*"])
    if any(term in hint for term in ("同行", "人数", "谁")):
        patterns.extend([r"[^，。；\n]*(?:一个人|两个人|朋友|家人|情侣|同事|孩子|父母)[^，。；\n]*"])
    if any(term in hint for term in ("偏好", "喜欢", "风格", "体验")):
        patterns.extend([r"[^，。；\n]*(?:偏好|喜欢|想要|节奏|轻松|深度|实用|体验)[^，。；\n]*"])
    if any(term in hint for term in ("限制", "约束", "避开")):
        patterns.extend([r"[^，。；\n]*(?:限制|不能|不想|避免|担心|必须|只能)[^，。；\n]*"])
    value = _first_match(text, tuple(patterns)) if patterns else ""
    if value:
        return value
    label_pattern = rf"[^，。；\n]*{re.escape(label)}[^，。；\n]*"
    return _first_match(text, (label_pattern,))


def _format_prior_knowledge_value(value: str) -> str:
    value = str(value or "").strip()
    if not value or "基础" in value:
        return value
    compact = value.replace(" ", "")
    for prefix in ("学过一点", "会一点", "了解过", "学过"):
        if compact.startswith(prefix) and len(compact) > len(prefix):
            subject = compact[len(prefix):].strip("，。；、")
            if subject:
                return f"已有{subject}基础"
    return value


def _display_value_for_slot(label: str, value: str) -> str:
    if str(label).strip() == "已有基础":
        return _format_prior_knowledge_value(value)
    return value


def _summarize_planner_slot_states(state: DialogueState) -> list[dict[str, str]]:
    slot_states = getattr(state, "slot_states", {})
    if not isinstance(slot_states, dict) or not slot_states:
        return []
    summary: list[dict[str, str]] = []
    seen_labels: set[str] = set()
    for index, (slot, info) in enumerate(slot_states.items(), start=1):
        if not isinstance(info, dict):
            continue
        label = str(slot).strip()
        if not label:
            continue
        status = normalize_profile_status(str(info.get("status", "collected")).strip() or "collected")
        value = str(info.get("value", "")).strip()
        if not value and status == "inferred":
            value = str(info.get("reason", "")).strip()
        value = _display_value_for_slot(label, value)
        summary.append({"key": f"planner_slot_{index}", "label": label, "status": status, "value": value})
        seen_labels.add(label)
    for label in _missing_labels(state):
        if label not in seen_labels:
            summary.append({"key": f"planner_missing_{label}", "label": label, "status": "missing", "value": ""})
    return summary


def _summarize_adaptive_info(state: DialogueState) -> list[dict[str, str]]:
    text = _dialogue_text(state)
    missing = _missing_labels(state)
    summary: list[dict[str, str]] = []
    seen_labels: set[str] = set()
    for index, field in enumerate(state.info_schema, start=1):
        if not isinstance(field, dict):
            continue
        key = str(field.get("key", "")).strip() or f"field_{index}"
        label = str(field.get("label", "")).strip()
        if not label:
            continue
        description = str(field.get("description", "")).strip()
        seen_labels.add(label)
        value = _adaptive_field_value(text, label, description)
        if value:
            status = "collected"
        elif any(label in item or item in label for item in missing):
            status = "missing"
        else:
            status = "unknown"
        summary.append({"key": key, "label": label, "status": normalize_profile_status(status), "value": value})
    for label in missing:
        if label not in seen_labels:
            summary.append({"key": f"adaptive_missing_{label}", "label": label, "status": "missing", "value": ""})
    return summary


def _with_do_not_ask(state: DialogueState, summary: list[dict[str, str]]) -> list[dict[str, str]]:
    items = [str(item).strip() for item in getattr(state, "do_not_ask", []) if str(item).strip()]
    for index, value in enumerate(items, start=1):
        summary.append({
            "key": f"do_not_ask_{index}",
            "label": "不再追问",
            "status": "do_not_ask",
            "value": value,
        })
    return summary

def summarize_collected_info(state: DialogueState) -> list[dict[str, str]]:
    if getattr(state, "mode", "education_plan") == "blocked":
        return [
            {
                "key": "request_status",
                "label": "请求状态",
                "status": "stopped",
                "value": "已停止：不生成操作性方案",
            }
        ]
    planner_summary = _summarize_planner_slot_states(state)
    if planner_summary:
        return _with_do_not_ask(state, planner_summary)
    if getattr(state, "mode", "education_plan") == "general_adaptive" and state.info_schema:
        return _with_do_not_ask(state, _summarize_adaptive_info(state))
    text = _dialogue_text(state)
    missing = _missing_labels(state)
    summary: list[dict[str, str]] = []
    for category in INFO_CATEGORIES:
        value = _first_match(text, category.patterns)
        if value:
            status = "collected"
        elif _matches_missing(category, missing):
            status = "missing"
        else:
            status = "unknown"
        summary.append({"key": category.key, "label": category.label, "status": normalize_profile_status(status), "value": value})
    return _with_do_not_ask(state, summary)
