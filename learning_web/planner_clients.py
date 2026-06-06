from __future__ import annotations

import json
from typing import Any, Callable, Protocol

from learning_web.dialogue_state import DialogueState
from learning_web.model_clients import strip_markdown_fence
from learning_web.prompts import build_planner_prompt


class PlannerClient(Protocol):
    def plan(self, state: DialogueState, min_turns: int = 1, max_turns: int = 10) -> dict[str, Any]:
        ...


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _normalize_slot_update(item: Any) -> dict[str, str] | None:
    if not isinstance(item, dict):
        return None
    slot = str(item.get("slot", item.get("key", ""))).strip()
    if not slot:
        return None
    status = str(item.get("status", "collected")).strip() or "collected"
    value = str(item.get("value", "")).strip()
    source = str(item.get("source", "")).strip()
    reason = str(item.get("reason", "")).strip()
    return {"slot": slot, "status": status, "value": value, "source": source, "reason": reason}


def normalize_planner_decision(parsed: Any) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        parsed = {}
    action = str(parsed.get("next_action", "ask")).strip().lower()
    if action not in {"ask", "ready", "stop"}:
        action = "ask"
    slot_updates = [item for item in (_normalize_slot_update(raw) for raw in _as_list(parsed.get("slot_updates"))) if item]
    inferred_updates = [
        item for item in (_normalize_slot_update(raw) for raw in _as_list(parsed.get("inferred_updates"))) if item
    ]
    return {
        "route": str(parsed.get("route", "")).strip(),
        "next_action": action,
        "next_question_goal": str(parsed.get("next_question_goal", "")).strip(),
        "question_style": str(parsed.get("question_style", "自然、简短、用户能直接回答")).strip(),
        "ready_reason": str(parsed.get("ready_reason", parsed.get("reason", ""))).strip(),
        "stop_reason": str(parsed.get("stop_reason", "")).strip(),
        "message": str(parsed.get("message", "")).strip(),
        "final_plan_mode": str(parsed.get("final_plan_mode", "normal")).strip() or "normal",
        "slot_updates": slot_updates,
        "inferred_updates": inferred_updates,
        "do_not_ask": [str(item).strip() for item in _as_list(parsed.get("do_not_ask")) if str(item).strip()],
        "missing": [str(item).strip() for item in _as_list(parsed.get("missing")) if str(item).strip()],
    }


def parse_planner_decision_json(text: str) -> dict[str, Any]:
    try:
        return normalize_planner_decision(json.loads(strip_markdown_fence(text)))
    except Exception as exc:
        return normalize_planner_decision({"next_action": "ask", "ready_reason": f"无法解析 planner JSON: {exc}"})


class MockPlannerClient:
    def __init__(self, decisions: list[dict[str, Any]] | None = None) -> None:
        self.decisions = list(decisions or [])
        self.index = 0

    def plan(self, state: DialogueState, min_turns: int = 1, max_turns: int = 10) -> dict[str, Any]:
        if self.index < len(self.decisions):
            decision = self.decisions[self.index]
            self.index += 1
            return normalize_planner_decision(decision)
        if state.turn_count >= max_turns:
            return normalize_planner_decision({"next_action": "ready", "ready_reason": "达到最大澄清轮数。"})
        return normalize_planner_decision(
            {
                "next_action": "ask",
                "next_question_goal": "确认一个用户能直接回答的现实约束",
                "do_not_ask": [],
            }
        )


class TextGeneratorPlannerClient:
    def __init__(self, generate_text: Callable[[str], str]) -> None:
        self.generate_text = generate_text

    def plan(self, state: DialogueState, min_turns: int = 1, max_turns: int = 10) -> dict[str, Any]:
        prompt = build_planner_prompt(state, min_turns=min_turns, max_turns=max_turns)
        return parse_planner_decision_json(self.generate_text(prompt))
