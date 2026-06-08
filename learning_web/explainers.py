from __future__ import annotations

from typing import Any

from learning_web.dialogue_state import DialogueState


STATUS_MAP = {
    "collected": "confirmed",
    "confirmed": "confirmed",
    "inferred": "inferred",
    "missing": "missing",
    "unknown": "missing",
    "do_not_ask": "do_not_ask",
    "stopped": "do_not_ask",
}


def normalize_profile_status(status: str) -> str:
    return STATUS_MAP.get(str(status or "").strip(), "missing")


def _slot_detail_items_by_status(state: DialogueState, target: str) -> list[dict[str, str]]:
    slot_states = getattr(state, "slot_states", {})
    if not isinstance(slot_states, dict):
        return []
    items: list[dict[str, str]] = []
    for slot, info in slot_states.items():
        if not isinstance(info, dict):
            continue
        if normalize_profile_status(str(info.get("status", ""))) != target:
            continue
        label = str(slot).strip()
        if not label:
            continue
        value = str(info.get("value", "")).strip()
        source = str(info.get("source", "")).strip()
        reason = str(info.get("reason", "")).strip()
        text = _format_slot_display(label, value)
        items.append({"label": label, "value": value, "source": source, "reason": reason, "text": text})
    return items


def _slot_names_by_status(state: DialogueState, target: str) -> list[str]:
    return [item["label"] for item in _slot_detail_items_by_status(state, target)]


def _format_slot_display(label: str, value: str = "") -> str:
    label = str(label or "").strip()
    value = str(value or "").strip()
    if label and value:
        return f"{label}：{value}"
    return label or value


def _format_slot_reason(item: dict[str, str]) -> str:
    text = str(item.get("text", "")).strip()
    reason = str(item.get("reason", "")).strip()
    source = str(item.get("source", "")).strip()
    if reason:
        return f"{text}，依据：{reason}"
    if source:
        return f"{text}，来源：{source}"
    return text


def _find_goal_value(details: list[dict[str, str]], fallback: str) -> str:
    for item in details:
        label = str(item.get("label", ""))
        value = str(item.get("value", "")).strip()
        if value and any(term in label for term in ("目标", "用途", "需求", "目的")):
            return value
    return str(fallback or "").strip()


def _build_do_not_ask_details(state: DialogueState, items: list[str], confirmed_details: list[dict[str, str]]) -> list[str]:
    goal_value = _find_goal_value(confirmed_details, getattr(state, "user_input", ""))
    details: list[str] = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        if goal_value and any(term in text for term in ("方向", "成果", "能力", "等级", "目标")):
            details.append(f"不再追问{text}：用户目标已指向{goal_value}，继续追问会重复或增加回答负担。")
        else:
            details.append(f"不再追问{text}：已纳入追问边界，后续避免重复或不适合的问题。")
    return details


def _missing_from_readiness(state: DialogueState) -> list[str]:
    readiness = state.readiness if isinstance(state.readiness, dict) else {}
    missing = readiness.get("missing", []) if isinstance(readiness, dict) else []
    if not isinstance(missing, list):
        return []
    return [str(item).strip() for item in missing if str(item).strip()]


def _last_answer(state: DialogueState) -> str:
    if not state.history:
        return ""
    return state.history[-1].answer.strip()


def _merge_visible_info_summary(
    state: DialogueState,
    confirmed: list[str],
    inferred: list[str],
    missing: list[str],
    do_not_ask: list[str],
) -> None:
    if confirmed or inferred:
        return
    from learning_web.info_summary import summarize_collected_info

    for item in summarize_collected_info(state):
        label = str(item.get("label", "")).strip()
        if not label:
            continue
        status = normalize_profile_status(str(item.get("status", "")))
        if status == "confirmed" and label not in confirmed:
            confirmed.append(label)
        elif status == "inferred" and label not in inferred:
            inferred.append(label)
        elif status == "missing" and label not in missing:
            missing.append(label)
        elif status == "do_not_ask":
            value = str(item.get("value", "")).strip() or label
            if value not in do_not_ask:
                do_not_ask.append(value)


def build_explanation_event(state: DialogueState, event_type: str = "profile_update") -> dict[str, Any]:
    confirmed_details = _slot_detail_items_by_status(state, "confirmed")
    inferred_details = _slot_detail_items_by_status(state, "inferred")
    confirmed = [item["label"] for item in confirmed_details]
    inferred = [item["label"] for item in inferred_details]
    confirmed_display = [item["text"] for item in confirmed_details]
    inferred_display = [item["text"] for item in inferred_details]
    missing = _missing_from_readiness(state)
    for slot in _slot_names_by_status(state, "missing"):
        if slot not in missing:
            missing.append(slot)
    do_not_ask = [str(item).strip() for item in getattr(state, "do_not_ask", []) if str(item).strip()]
    _merge_visible_info_summary(state, confirmed, inferred, missing, do_not_ask)
    if not confirmed_display:
        confirmed_display = confirmed[:]
    if not inferred_display:
        inferred_display = inferred[:]
    do_not_ask_details = _build_do_not_ask_details(state, do_not_ask, confirmed_details)
    reasoning_details = [
        detail
        for detail in [_format_slot_reason(item) for item in confirmed_details + inferred_details]
        if detail
    ]
    reasoning_details.extend(do_not_ask_details)
    next_goal = str(getattr(state, "next_question_goal", "")).strip()

    if event_type == "session_start":
        title = "开始构建学习画像"
        summary = "已识别用户的初始需求，接下来会通过澄清问题补全画像。"
    elif confirmed or inferred:
        title = "更新学习画像"
        pieces = []
        if confirmed_display:
            pieces.append("确认：" + "、".join(confirmed_display[:2]))
        if inferred_display:
            pieces.append("推断：" + "、".join(inferred_display[:2]))
        summary = "；".join(pieces) + "。"
    elif do_not_ask:
        title = "调整追问边界"
        summary = "已记录不适合继续追问的方向，后续会避免重复或过难的问题。"
    else:
        title = "记录本轮回答"
        summary = "已记录用户回答，并继续判断还需要补充哪些信息。"

    return {
        "turn": state.turn_count,
        "event_type": event_type,
        "title": title,
        "summary": summary,
        "confirmed": confirmed,
        "confirmed_display": confirmed_display,
        "confirmed_details": confirmed_display,
        "inferred": inferred,
        "inferred_display": inferred_display,
        "inferred_details": inferred_display,
        "missing": missing,
        "missing_details": missing,
        "do_not_ask": do_not_ask,
        "do_not_ask_details": do_not_ask_details or do_not_ask,
        "reasoning_details": reasoning_details,
        "next_question_goal": next_goal,
        "evidence_quotes": [_last_answer(state)] if _last_answer(state) else [],
    }


def build_assistant_explanation(event: dict[str, Any], status: str = "asking") -> str:
    summary = str(event.get("summary", "")).strip() or "已更新当前画像。"
    raw_missing = event.get("missing", [])
    missing = [str(item).strip() for item in raw_missing if str(item).strip()] if isinstance(raw_missing, list) else []
    raw_details = event.get("reasoning_details", [])
    details = [str(item).strip() for item in raw_details if str(item).strip()] if isinstance(raw_details, list) else []
    detail_text = " ".join(details[:2])
    prefix = f"{summary} {detail_text}".strip()
    next_goal = str(event.get("next_question_goal", "")).strip()
    if status == "ready":
        return f"{prefix} 信息已经足够，我会基于当前画像生成方案。"
    if next_goal:
        return f"{prefix} 下一步我会先{next_goal}。"
    if missing:
        missing_text = "、".join(missing[:3])
        return f"{prefix} 目前还缺少：{missing_text}。"
    return prefix
