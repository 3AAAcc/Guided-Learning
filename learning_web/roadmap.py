from __future__ import annotations

import json
import re
from typing import Any

from learning_web.model_clients import strip_markdown_fence


CHECKPOINT_TERMS = ("检查", "自测", "验收", "达标", "完成", "能否", "能够", "产出", "提交")
RATIONALE_TERMS = ("因为", "基于", "依据", "根据", "考虑", "适合", "由于", "针对", "结合", "画像")
DURATION_PATTERN = re.compile(
    r"(第\s*[0-9一二三四五六七八九十]+(?:\s*[-~至到]\s*[0-9一二三四五六七八九十]+)?\s*[周月天]|"
    r"[0-9一二三四五六七八九十]+\s*(?:周|个月|天)|"
    r"每天\s*[^，。；;、]*|每周\s*[^，。；;、]*)"
)


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _clean_bullet(text: str) -> str:
    cleaned = re.sub(r"^\s*(?:[-*]|\d+[.、])\s*", "", str(text or "")).strip()
    cleaned = re.sub(r"^(?:任务|练习|检查点|验收|依据|原因|个性化依据)[：:]\s*", "", cleaned).strip()
    return cleaned


def _extract_duration(text: str) -> str:
    match = DURATION_PATTERN.search(str(text or ""))
    return match.group(1).strip() if match else ""


def _append_unique(items: list[str], value: str) -> None:
    value = value.strip()
    if value and value not in items:
        items.append(value)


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
            "user_state": _as_str_list(item.get("user_state", item.get("profile_state", []))),
            "tasks": _as_str_list(item.get("tasks", [])),
            "rationale": _as_str_list(item.get("rationale", [])),
            "checkpoints": _as_str_list(item.get("checkpoints", [])),
            "next_condition": str(item.get("next_condition", "")).strip(),
        })
    return normalized


def parse_roadmap_json(text: str) -> list[dict[str, object]]:
    try:
        return normalize_roadmap(json.loads(strip_markdown_fence(text)))
    except Exception:
        return []


def _new_node(stage: str, title: str) -> dict[str, object]:
    return {
        "stage": stage,
        "title": title,
        "duration": _extract_duration(title),
        "user_state": [],
        "tasks": [],
        "rationale": [],
        "checkpoints": [],
        "next_condition": "",
    }


def _classify_bullet(node: dict[str, object], text: str) -> None:
    item = _clean_bullet(text)
    if not item:
        return
    if not str(node.get("duration", "")).strip():
        node["duration"] = _extract_duration(item)
    if any(term in item for term in CHECKPOINT_TERMS):
        _append_unique(node["checkpoints"], item)  # type: ignore[arg-type]
    elif any(term in item for term in RATIONALE_TERMS):
        _append_unique(node["rationale"], item)  # type: ignore[arg-type]
    else:
        _append_unique(node["tasks"], item)  # type: ignore[arg-type]


def fallback_extract_roadmap(markdown: str) -> list[dict[str, object]]:
    lines = str(markdown or "").splitlines()
    nodes: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    heading_pattern = re.compile(r"^\s*#{1,3}\s*(?:阶段\s*([0-9一二三四五六七八九十]+)[：:、.\s]*)?(.+?)\s*$")
    bullet_pattern = re.compile(r"^\s*(?:[-*]|\d+[.、])\s+(.+?)\s*$")
    for line in lines:
        heading = heading_pattern.match(line)
        if heading:
            title = heading.group(2).strip()
            if not title or ("方案" in title and not nodes):
                current = None
                continue
            stage_num = heading.group(1)
            stage = f"阶段 {stage_num}" if stage_num else f"阶段 {len(nodes) + 1}"
            current = _new_node(stage, title)
            nodes.append(current)
            if len(nodes) >= 6:
                current = None
            continue
        bullet = bullet_pattern.match(line)
        if bullet and current is not None:
            _classify_bullet(current, bullet.group(1))
    if nodes:
        return normalize_roadmap(nodes)
    return [{
        "stage": "阶段 1",
        "title": "执行当前个性化方案",
        "duration": "",
        "user_state": [],
        "tasks": [],
        "rationale": [],
        "checkpoints": [],
        "next_condition": "",
    }]


def _profile_state_lines(profile_summary: list[dict[str, object]] | None) -> list[str]:
    lines: list[str] = []
    for item in profile_summary or []:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", "")).strip()
        if status not in {"confirmed", "collected", "inferred"}:
            continue
        label = str(item.get("label") or item.get("key") or "信息").strip()
        value = str(item.get("value", "")).strip()
        if not value:
            value = "已确认" if status in {"confirmed", "collected"} else "已推断"
        _append_unique(lines, f"{label}: {value}")
    return lines


def _default_next_condition(node: dict[str, object], next_node: dict[str, object] | None) -> str:
    checkpoints = _as_str_list(node.get("checkpoints", []))
    if checkpoints:
        return f"完成检查点：{checkpoints[0]}"
    if next_node is not None:
        return f"完成本阶段任务后进入{next_node.get('stage', '下一阶段')}：{next_node.get('title', '下一步')}"
    return "完成本阶段检查点后进入持续复盘和下一轮调整。"


def build_causal_roadmap(
    markdown: str,
    profile_summary: list[dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    nodes = fallback_extract_roadmap(markdown)
    state_lines = _profile_state_lines(profile_summary)
    if not state_lines:
        state_lines = ["基于当前对话中已确认的学习目标和约束安排。"]

    enriched: list[dict[str, object]] = []
    for index, node in enumerate(nodes):
        item = dict(node)
        item_state = _as_str_list(item.get("user_state", [])) or state_lines[:4]
        item["user_state"] = item_state

        rationale = _as_str_list(item.get("rationale", []))
        if not rationale and item_state:
            rationale = [f"围绕{item_state[0]}安排本阶段优先级。"]
        item["rationale"] = rationale

        next_node = nodes[index + 1] if index + 1 < len(nodes) else None
        if not str(item.get("next_condition", "")).strip():
            item["next_condition"] = _default_next_condition(item, next_node)
        enriched.append(item)
    return normalize_roadmap(enriched)


def _graph_node(node_id: str, node_type: str, label: str, detail: str = "", status: str = "") -> dict[str, str]:
    return {
        "id": node_id,
        "type": node_type,
        "label": str(label or "").strip(),
        "detail": str(detail or "").strip(),
        "status": str(status or "").strip(),
    }


def _graph_edge(source: str, target: str, label: str) -> dict[str, str]:
    return {"source": source, "target": target, "label": str(label or "").strip()}


def _node_key(prefix: str, index: int) -> str:
    return f"{prefix}_{index}"


def _profile_detail(item: dict[str, object]) -> str:
    value = str(item.get("value", "")).strip()
    status = str(item.get("status", "")).strip()
    if value:
        return value
    if status == "missing":
        return "待补充"
    if status == "inferred":
        return "已推断"
    if status in {"confirmed", "collected"}:
        return "已确认"
    return ""


def _profile_nodes(profile_summary: list[dict[str, object]] | None) -> list[dict[str, str]]:
    nodes: list[dict[str, str]] = []
    for index, item in enumerate(profile_summary or [], start=1):
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or item.get("key") or "画像信息").strip()
        if not label:
            continue
        status = str(item.get("status", "")).strip() or "unknown"
        nodes.append(_graph_node(_node_key("profile", index), "profile", label, _profile_detail(item), status))
        if len(nodes) >= 8:
            break
    return nodes


def _knowledge_label(task_text: str) -> str:
    item = _clean_bullet(task_text)
    item = re.sub(r"^(?:每天|每周|每日)?\s*(?:做|练习|完成|进行|围绕|开展|学习|看|听)\s*", "", item).strip()
    return item or _clean_bullet(task_text) or "关键知识点"


def build_learning_graph(
    roadmap: list[dict[str, object]],
    profile_summary: list[dict[str, object]] | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Build a deterministic user-profile learning graph for visualization."""
    nodes: list[dict[str, str]] = [_graph_node("user", "user", "用户画像", "当前会话学习者")]
    edges: list[dict[str, str]] = []

    profiles = _profile_nodes(profile_summary)
    nodes.extend(profiles)
    for profile in profiles:
        edges.append(_graph_edge("user", profile["id"], "画像字段"))

    feedback_id = "feedback"
    task_ids: list[str] = []
    node_index = 1
    for road_index, item in enumerate(roadmap[:5], start=1):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip() or f"学习阶段 {road_index}"
        duration = str(item.get("duration", "")).strip()
        task_id = _node_key("task", road_index)
        task_ids.append(task_id)
        nodes.append(_graph_node(task_id, "task", title, duration or str(item.get("stage", "")).strip()))
        edges.append(_graph_edge("user", task_id, "目标驱动" if road_index == 1 else "阶段推进"))
        if road_index > 1:
            edges.append(_graph_edge(task_ids[road_index - 2], task_id, "先修后续"))

        for profile in profiles[:4]:
            if profile.get("status") in {"confirmed", "collected", "inferred", "do_not_ask"}:
                edges.append(_graph_edge(profile["id"], task_id, "画像约束"))

        for task_text in _as_str_list(item.get("tasks", []))[:3]:
            knowledge_id = _node_key("knowledge", node_index)
            node_index += 1
            nodes.append(_graph_node(knowledge_id, "knowledge", _knowledge_label(task_text), task_text))
            edges.append(_graph_edge(task_id, knowledge_id, "对应练习"))

        for checkpoint_text in _as_str_list(item.get("checkpoints", []))[:2]:
            checkpoint_id = _node_key("checkpoint", node_index)
            node_index += 1
            nodes.append(_graph_node(checkpoint_id, "checkpoint", _clean_bullet(checkpoint_text), checkpoint_text))
            edges.append(_graph_edge(task_id, checkpoint_id, "检查达成"))
            edges.append(_graph_edge(checkpoint_id, feedback_id, "反馈更新"))

    nodes.append(_graph_node(feedback_id, "feedback", "反馈与下一轮调整", "根据检查点结果更新画像和后续任务"))
    if task_ids and not any(edge["target"] == feedback_id for edge in edges):
        edges.append(_graph_edge(task_ids[-1], feedback_id, "反馈更新"))

    return {"nodes": nodes, "edges": edges}


PROFILE_DISPLAY_ORDER = (
    "学习者背景/身份",
    "学习背景",
    "已有基础",
    "学习目标",
    "可投入时间",
    "时间",
    "学习偏好",
    "学习限制",
    "不再追问",
    "输出偏好",
)


def _strip_markup(text: str) -> str:
    value = re.sub(r"\*\*([^*]+)\*\*", r"\1", str(text or ""))
    value = re.sub(r"[`#>*_]+", "", value)
    value = re.sub(r"\s+", " ", value).strip(" ，。；;、")
    return value


def _compact_text(text: str, limit: int = 18) -> str:
    value = _strip_markup(text)
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)].rstrip() + "..."


def _display_card(title: str, detail: str = "", node_type: str = "") -> dict[str, str]:
    return {
        "title": _compact_text(title, 18) or "待补充",
        "detail": _compact_text(detail, 36),
        "type": node_type,
    }


def _profile_sort_key(item: dict[str, object]) -> tuple[int, int]:
    label = str(item.get("label") or item.get("key") or "").strip()
    status = str(item.get("status", "")).strip()
    try:
        priority = PROFILE_DISPLAY_ORDER.index(label)
    except ValueError:
        priority = len(PROFILE_DISPLAY_ORDER)
    status_rank = 0 if status in {"confirmed", "collected"} else 1 if status == "inferred" else 2
    return (priority, status_rank)


def _visual_profile_fields(profile_summary: list[dict[str, object]] | None) -> list[dict[str, str]]:
    rows = [item for item in profile_summary or [] if isinstance(item, dict)]
    selected: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in sorted(rows, key=_profile_sort_key):
        label = str(item.get("label") or item.get("key") or "画像信息").strip()
        if not label or label in seen:
            continue
        status = str(item.get("status", "")).strip() or "unknown"
        if status == "missing":
            continue
        value = str(item.get("value", "")).strip()
        if not value:
            value = "已确认" if status in {"confirmed", "collected"} else "已推断" if status == "inferred" else "不再追问"
        selected.append({
            "label": _compact_text(label, 10),
            "value": _compact_text(value, 24),
            "status": status,
        })
        seen.add(label)
        if len(selected) >= 6:
            break
    if selected:
        return selected
    return [{"label": "画像", "value": "根据当前对话生成", "status": "inferred"}]


def _profile_value(profile_summary: list[dict[str, object]] | None, labels: tuple[str, ...]) -> str:
    for item in profile_summary or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or item.get("key") or "").strip()
        if label in labels:
            value = str(item.get("value", "")).strip()
            if value:
                return value
    return ""


def _collect_tasks(roadmap: list[dict[str, object]], limit: int = 2) -> list[dict[str, str]]:
    cards: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in roadmap:
        for task in _as_str_list(item.get("tasks", [])):
            title = _clean_bullet(task)
            if title and title not in seen:
                cards.append(_display_card(title, str(item.get("duration", "")).strip(), "task"))
                seen.add(title)
                if len(cards) >= limit:
                    return cards
        title = str(item.get("title", "")).strip()
        if title and title not in seen:
            cards.append(_display_card(title, str(item.get("duration", "")).strip(), "task"))
            seen.add(title)
            if len(cards) >= limit:
                return cards
    return cards or [_display_card("执行个性化任务", "按当前方案推进", "task")]


def _collect_knowledge(roadmap: list[dict[str, object]], limit: int = 3) -> list[dict[str, str]]:
    cards: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in roadmap:
        for task in _as_str_list(item.get("tasks", [])):
            label = _knowledge_label(task)
            if label and label not in seen:
                cards.append(_display_card(label, task, "knowledge"))
                seen.add(label)
                if len(cards) >= limit:
                    return cards
    for item in roadmap:
        title = str(item.get("title", "")).strip()
        if title and title not in seen:
            cards.append(_display_card(title, str(item.get("stage", "")).strip(), "knowledge"))
            seen.add(title)
            if len(cards) >= limit:
                return cards
    return cards or [_display_card("关键知识点", "从任务中提炼", "knowledge")]


def _prerequisite_chain(roadmap: list[dict[str, object]]) -> list[dict[str, str]]:
    knowledge = _collect_knowledge(roadmap, limit=4)
    if len(knowledge) >= 2:
        return knowledge[:4]
    titles = [_display_card(str(item.get("title", "")).strip(), str(item.get("duration", "")).strip(), "knowledge") for item in roadmap[:4] if isinstance(item, dict)]
    return titles or [_display_card("基础输入", "先建立必要基础", "knowledge"), _display_card("场景练习", "再进入任务练习", "knowledge")]


def _visual_weakness(roadmap: list[dict[str, object]], profile_summary: list[dict[str, object]] | None) -> dict[str, str]:
    for item in profile_summary or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("status", "")).strip() == "missing":
            label = str(item.get("label") or item.get("key") or "待补充信息").strip()
            value = str(item.get("value", "")).strip() or "还需要通过练习验证"
            return _display_card(f"{label}待明确", value, "weakness")
    for item in roadmap:
        checkpoints = _as_str_list(item.get("checkpoints", []))
        if checkpoints:
            return _display_card("当前薄弱点", checkpoints[0], "weakness")
    return _display_card("当前薄弱点", "通过自测继续定位", "weakness")


def _visual_feedback(roadmap: list[dict[str, object]]) -> dict[str, object]:
    checks: list[str] = []
    for item in roadmap:
        for checkpoint in _as_str_list(item.get("checkpoints", [])):
            _append_unique(checks, _compact_text(checkpoint, 24))
            if len(checks) >= 3:
                break
        if len(checks) >= 3:
            break
    detail = " / ".join(checks) if checks else "根据完成情况更新画像和任务"
    return {**_display_card("反馈与下一轮调整", detail, "feedback"), "checks": checks[:3]}


def build_visual_learning_view(
    roadmap: list[dict[str, object]],
    profile_summary: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Build a presentation-oriented semantic route from the full roadmap graph inputs."""
    profile_fields = _visual_profile_fields(profile_summary)
    goal_value = _profile_value(profile_summary, ("学习目标", "目标", "目的"))
    background_value = _profile_value(profile_summary, ("学习者背景/身份", "学习背景"))
    foundation_value = _profile_value(profile_summary, ("已有基础", "基础"))
    first_title = str(roadmap[0].get("title", "")).strip() if roadmap else "个性化学习目标"
    learning_goal = goal_value or first_title or "完成当前学习目标"
    goal_detail = background_value or foundation_value or "根据当前画像安排"
    tasks = _collect_tasks(roadmap, limit=2)
    knowledge = _collect_knowledge(roadmap, limit=3)
    chain = _prerequisite_chain(roadmap)[:4]
    weakness = _visual_weakness(roadmap, profile_summary)
    feedback = _visual_feedback(roadmap)
    return {
        "type": "semantic_learning_route",
        "profile": {"title": "用户画像", "fields": profile_fields},
        "user": {"title": "用户A", "detail": "当前会话学习者"},
        "prerequisite_chain": chain,
        "learning_goal": _display_card(learning_goal, goal_detail, "goal"),
        "recommended_tasks": tasks,
        "related_knowledge": knowledge,
        "weakness": weakness,
        "feedback": feedback,
        "edges": [
            {"source": "profile", "target": "user", "label": "画像汇聚", "style": "solid"},
            {"source": "user", "target": "goal", "label": "目标是", "style": "solid"},
            {"source": "goal", "target": "tasks", "label": "推荐", "style": "solid"},
            {"source": "tasks", "target": "knowledge", "label": "对应", "style": "dashed"},
            {"source": "knowledge", "target": "weakness", "label": "暴露薄弱点", "style": "alert"},
            {"source": "weakness", "target": "feedback", "label": "检查", "style": "alert"},
            {"source": "feedback", "target": "user", "label": "反馈更新", "style": "feedback"},
        ],
    }
