from __future__ import annotations

import logging
from time import perf_counter

from learning_web.dialogue_state import DialogueState
from learning_web.explainers import build_assistant_explanation, build_explanation_event
from learning_web.info_summary import summarize_collected_info
from learning_web.model_clients import LearningModels
from learning_web.planner_clients import PlannerClient
from learning_web.roadmap import build_causal_roadmap, build_learning_graph, build_visual_learning_view
from learning_web.scope_guard import assess_followup_answer, assess_initial_request


FALLBACK_QUESTION = "为了让方案更适合你，你每周大概能投入多少学习时间，以及希望达到什么具体目标？"

UNCERTAIN_ANSWER_TERMS = (
    "不知道",
    "不清楚",
    "不了解",
    "不懂",
    "看不懂",
    "没概念",
    "不确定",
    "说了不知道",
)

NOVICE_TERMS = ("新手", "零基础", "完全不会", "刚开始", "小白", "没基础")

logger = logging.getLogger(__name__)


def _is_uncertain_answer(text: str) -> bool:
    normalized = "".join(str(text or "").split())
    return any(term in normalized for term in UNCERTAIN_ANSWER_TERMS)


def _has_novice_signal(text: str) -> bool:
    normalized = "".join(str(text or "").split())
    return any(term in normalized for term in NOVICE_TERMS)


class LearningDemoService:
    def __init__(
        self,
        models: LearningModels,
        min_turns: int = 1,
        max_turns: int = 5,
        planner: PlannerClient | None = None,
    ) -> None:
        self.models = models
        self.planner = planner
        self.min_turns = min_turns
        self.max_turns = max_turns
        self.state: DialogueState | None = None

    def health(self) -> dict[str, object]:
        return {"ok": self.models is not None, "session_active": self.state is not None}

    def reset(self) -> dict[str, object]:
        self.state = None
        return {"status": "idle", "session_id": "default"}

    def start(self, user_input: str) -> dict[str, object]:
        user_input = user_input.strip()
        if not user_input:
            raise ValueError("user_input must be non-empty")
        scope = assess_initial_request(user_input)
        self.state = DialogueState(
            user_input=user_input,
            mode=scope.mode,
            task_label=scope.task_label,
            final_output_label=scope.final_output_label,
        )
        if not scope.allowed:
            self.state.mark_stopped()
            return self._stopped_response(scope.message, scope.reason)
        self._configure_adaptive_schema_if_needed()
        question = self._next_question()
        self.state.add_question(question)
        event = self._append_timeline_event("session_start")
        return self._asking_response(question, event)

    def answer(self, answer: str) -> dict[str, object]:
        state = self._require_state()
        state.add_answer(answer)
        scope = assess_followup_answer(answer)
        if not scope.allowed:
            state.mark_stopped()
            return self._stopped_response(scope.message, scope.reason)
        if scope.mode == "education_plan" and state.mode != "education_plan":
            state.restart(answer, scope.mode, scope.task_label, scope.final_output_label)
            question = self._next_question()
            state.add_question(question)
            event = self._append_timeline_event("session_start")
            return self._asking_response(question, event)
        if scope.mode == "general_adaptive":
            state.restart(answer, scope.mode, scope.task_label, scope.final_output_label)
            self._configure_adaptive_schema_if_needed()
            question = self._next_question()
            state.add_question(question)
            event = self._append_timeline_event("session_start")
            return self._asking_response(question, event)
        forced_readiness = self._forced_readiness_after_no_progress()
        if forced_readiness is not None:
            state.mark_ready(forced_readiness)
            return self._ready_response(forced_readiness)
        planner_response = self._apply_planner_if_available()
        if planner_response is not None:
            return planner_response
        started = perf_counter()
        readiness = self.models.judge_readiness(state, min_turns=self.min_turns, max_turns=self.max_turns)
        logger.info("learning_web readiness duration_ms=%.1f turn_count=%s", (perf_counter() - started) * 1000, state.turn_count)
        state.readiness = readiness
        ready = bool(readiness.get("ready")) and state.turn_count >= self.min_turns
        if state.turn_count >= self.max_turns or ready:
            state.mark_ready(readiness)
            return self._ready_response(readiness)
        question = self._next_question()
        state.add_question(question)
        event = self._append_timeline_event("profile_update")
        return self._asking_response(question, event)

    def finalize(self) -> dict[str, object]:
        state = self._require_state()
        if state.status == "stopped":
            raise ValueError("session has been stopped")
        started = perf_counter()
        final_answer = self.models.generate_final_answer(state)
        logger.info("learning_web final_answer duration_ms=%.1f turn_count=%s", (perf_counter() - started) * 1000, state.turn_count)
        state.mark_final(final_answer)
        info_summary = summarize_collected_info(state)
        roadmap = build_causal_roadmap(final_answer, info_summary)
        learning_graph = build_learning_graph(roadmap, info_summary)
        visual_view = build_visual_learning_view(roadmap, info_summary)
        return {
            "session_id": state.session_id,
            "status": "final",
            "mode": state.mode,
            "task_label": state.task_label,
            "final_output_label": state.final_output_label,
            "final_answer": final_answer,
            "roadmap": roadmap,
            "learning_graph": learning_graph,
            "visual_view": visual_view,
            "turn_count": state.turn_count,
            "info_summary": info_summary,
            "timeline_event": state.latest_timeline_event(),
            "timeline": state.timeline,
        }

    def public_state(self) -> dict[str, object]:
        return self._require_state().to_public_dict()

    def _apply_planner_if_available(self) -> dict[str, object] | None:
        if self.planner is None:
            return None
        state = self._require_state()
        started = perf_counter()
        decision = self.planner.plan(state, min_turns=self.min_turns, max_turns=self.max_turns)
        logger.info("learning_web planner duration_ms=%.1f turn_count=%s", (perf_counter() - started) * 1000, state.turn_count)
        state.apply_planner_decision(decision)
        action = str(decision.get("next_action", "ask")).strip().lower()
        if action == "stop":
            state.mark_stopped()
            message = str(decision.get("message", "")).strip() or "这个方向我不能继续协助。"
            reason = str(decision.get("stop_reason", "")).strip() or "planner_stop"
            return self._stopped_response(message, reason)
        if action == "ready" or state.turn_count >= self.max_turns:
            readiness = {
                "ready": True,
                "reason": str(decision.get("ready_reason", "")).strip() or "Planner 判断信息已经足够。",
                "missing": decision.get("missing", []) if isinstance(decision.get("missing", []), list) else [],
            }
            state.mark_ready(readiness)
            return self._ready_response(readiness)
        readiness = {
            "ready": False,
            "reason": str(decision.get("ready_reason", "")).strip() or "Planner 判断还需要一个澄清问题。",
            "missing": decision.get("missing", []) if isinstance(decision.get("missing", []), list) else [],
        }
        state.readiness = readiness
        question = self._next_question()
        state.add_question(question)
        event = self._append_timeline_event("profile_update")
        return self._asking_response(question, event)

    def _append_timeline_event(self, event_type: str = "profile_update") -> dict[str, object]:
        state = self._require_state()
        event = build_explanation_event(state, event_type=event_type)
        state.add_timeline_event(event)
        return event

    def _timeline_payload(self, event: dict[str, object] | None = None) -> dict[str, object]:
        state = self._require_state()
        current = event if event is not None else state.latest_timeline_event()
        return {"timeline_event": current, "timeline": state.timeline}

    def _ready_response(self, readiness: dict[str, object]) -> dict[str, object]:
        state = self._require_state()
        event = self._append_timeline_event("ready")
        timeline_payload = self._timeline_payload(event)
        return {
            "session_id": state.session_id,
            "assistant_message": self._ready_message(),
            "assistant_explanation": build_assistant_explanation(event, status="ready"),
            "status": "ready",
            "mode": state.mode,
            "task_label": state.task_label,
            "final_output_label": state.final_output_label,
            "turn_count": state.turn_count,
            "readiness": readiness,
            "info_summary": summarize_collected_info(state),
            **timeline_payload,
        }

    def _forced_readiness_after_no_progress(self) -> dict[str, object] | None:
        state = self._require_state()
        if state.mode != "education_plan" or state.turn_count < max(3, self.min_turns):
            return None
        answers = [turn.answer for turn in state.history]
        dialogue_text = "\n".join([state.user_input, *answers])
        uncertain_count = sum(1 for item in answers if _is_uncertain_answer(item))
        has_novice_context = _has_novice_signal(dialogue_text) or any(
            term in dialogue_text for term in ("没有", "完全没听过", "听不懂", "没听过", "没试过")
        )
        has_time_context = any(term in dialogue_text for term in ("小时", "分钟", "每天", "每周", "周末", "1h", "2h", "3h", "4h", "h左右", "H"))
        has_interest_context = any(term in dialogue_text for term in ("感兴趣", "厉害", "好奇", "应该还好", "可以"))
        has_device_context = any(term in dialogue_text for term in ("有电脑", "可以安装", "能安装", "电脑"))
        has_career_or_progress_context = any(
            term in dialogue_text for term in ("从事相关工作", "相关工作", "职业", "就业", "工作", "一个月", "进展")
        )

        if state.turn_count >= 4 and has_time_context and has_career_or_progress_context and (
            has_novice_context or uncertain_count >= 1
        ):
            reason = "已收集到职业/进展目标、可投入时间和新手不了解领域的画像；应停止追问并生成新手入门方案。"
        elif uncertain_count >= 2 and (has_novice_context or state.turn_count >= 5):
            reason = "用户多次表示不知道或不了解，继续追问会重复；应按新手入门探索型方案处理。"
        elif state.turn_count >= 5 and has_novice_context and has_time_context:
            reason = "已收集到新手基础和可投入时间；继续追问专业方向价值不高，应生成新手入门方案。"
        elif state.turn_count >= 6 and has_novice_context and has_time_context:
            reason = "已收集到新手基础、可投入时间和大致兴趣；继续追问专业方向价值不高，应生成新手入门方案。"
        elif state.turn_count >= 7 and has_time_context and (has_interest_context or has_device_context):
            reason = "澄清轮次已经足够，已有时间、兴趣或设备信息；应停止追问并生成可执行方案。"
        else:
            return None
        return {"ready": True, "reason": reason, "missing": []}

    def _ready_message(self) -> str:
        state = self._require_state()
        return f"我了解得差不多了，下面给你生成一份{state.final_output_label}。"

    def _stopped_response(self, message: str, reason: str) -> dict[str, object]:
        state = self._require_state()
        event = self._append_timeline_event("stopped")
        timeline_payload = self._timeline_payload(event)
        return {
            "session_id": state.session_id,
            "assistant_message": message,
            "assistant_explanation": build_assistant_explanation(event, status="stopped"),
            "status": "stopped",
            "mode": state.mode,
            "task_label": state.task_label,
            "final_output_label": state.final_output_label,
            "turn_count": state.turn_count,
            "readiness": {"ready": False, "reason": reason, "missing": []},
            "info_summary": summarize_collected_info(state),
            **timeline_payload,
        }

    def _configure_adaptive_schema_if_needed(self) -> None:
        state = self._require_state()
        if state.mode != "general_adaptive" or state.info_schema:
            return
        schema = self.models.build_info_schema(state.user_input, state.task_label, state.final_output_label)
        state.task_label = str(schema.get("task_label", state.task_label)).strip() or state.task_label
        state.final_output_label = str(schema.get("final_output_label", state.final_output_label)).strip() or state.final_output_label
        fields = schema.get("fields", [])
        state.info_schema = fields if isinstance(fields, list) else []

    def _next_question(self) -> str:
        state = self._require_state()
        started = perf_counter()
        question = self.models.generate_question(state, max_turns=self.max_turns).strip()
        logger.info("learning_web question duration_ms=%.1f turn_count=%s", (perf_counter() - started) * 1000, state.turn_count)
        return question or FALLBACK_QUESTION

    def _asking_response(self, question: str, event: dict[str, object] | None = None) -> dict[str, object]:
        state = self._require_state()
        if event is None:
            event = self._append_timeline_event("profile_update")
        timeline_payload = self._timeline_payload(event)
        return {
            "session_id": state.session_id,
            "assistant_message": question,
            "assistant_explanation": build_assistant_explanation(event, status="asking"),
            "status": "asking",
            "mode": state.mode,
            "task_label": state.task_label,
            "final_output_label": state.final_output_label,
            "turn_count": state.turn_count,
            "readiness": state.readiness,
            "info_summary": summarize_collected_info(state),
            **timeline_payload,
        }

    def _require_state(self) -> DialogueState:
        if self.state is None:
            raise ValueError("session has not started")
        return self.state
