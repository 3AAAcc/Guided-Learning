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


def _slot_names_by_status(state: DialogueState, target: str) -> list[str]:
    slot_states = getattr(state, "slot_states", {})
    if not isinstance(slot_states, dict):
        return []
    names: list[str] = []
    for slot, info in slot_states.items():
        if not isinstance(info, dict):
            continue
        if normalize_profile_status(str(info.get("status", ""))) == target:
            label = str(slot).strip()
            if label:
                names.append(label)
    return names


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
    confirmed = _slot_names_by_status(state, "confirmed")
    inferred = _slot_names_by_status(state, "inferred")
    missing = _missing_from_readiness(state)
    for slot in _slot_names_by_status(state, "missing"):
        if slot not in missing:
            missing.append(slot)
    do_not_ask = [str(item).strip() for item in getattr(state, "do_not_ask", []) if str(item).strip()]
    _merge_visible_info_summary(state, confirmed, inferred, missing, do_not_ask)
    next_goal = str(getattr(state, "next_question_goal", "")).strip()

    if event_type == "session_start":
        title = "开始构建学习画像"
        summary = "已识别用户的初始需求，接下来会通过澄清问题补全画像。"
    elif confirmed or inferred:
        title = "更新学习画像"
        pieces = []
        if confirmed:
            pieces.append("确认：" + "、".join(confirmed[:3]))
        if inferred:
            pieces.append("推断：" + "、".join(inferred[:3]))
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
        "inferred": inferred,
        "missing": missing,
        "do_not_ask": do_not_ask,
        "next_question_goal": next_goal,
        "evidence_quotes": [_last_answer(state)] if _last_answer(state) else [],
    }


def build_assistant_explanation(event: dict[str, Any], status: str = "asking") -> str:
    summary = str(event.get("summary", "")).strip() or "已更新当前画像。"
    raw_missing = event.get("missing", [])
    missing = [str(item).strip() for item in raw_missing if str(item).strip()] if isinstance(raw_missing, list) else []
    next_goal = str(event.get("next_question_goal", "")).strip()
    if status == "ready":
        return f"{summary} 信息已经足够，我会基于当前画像生成方案。"
    if next_goal:
        return f"{summary} 下一步我会先{next_goal}。"
    if missing:
        missing_text = "、".join(missing[:3])
        return f"{summary} 目前还缺少：{missing_text}。"
    return summary
