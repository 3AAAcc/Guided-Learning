from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(eq=True)
class DialogueTurn:
    question: str
    answer: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"question": self.question, "answer": self.answer}


@dataclass
class DialogueState:
    user_input: str
    session_id: str = "default"
    history: list[DialogueTurn] = field(default_factory=list)
    status: str = "idle"
    readiness: dict[str, object] | None = None
    final_answer: str | None = None
    pending_question: str | None = None
    mode: str = "education_plan"
    task_label: str = "学习规划"
    final_output_label: str = "个性化学习方案"
    info_schema: list[dict[str, str]] = field(default_factory=list)
    slot_states: dict[str, dict[str, str]] = field(default_factory=dict)
    do_not_ask: list[str] = field(default_factory=list)
    next_question_goal: str = ""
    question_style: str = ""
    final_plan_mode: str = "normal"
    planner_decision: dict[str, object] | None = None
    timeline: list[dict[str, object]] = field(default_factory=list)

    @property
    def turn_count(self) -> int:
        return len(self.history)

    def add_question(self, question: str) -> None:
        question = question.strip()
        if not question:
            raise ValueError("question must be non-empty")
        if self.pending_question:
            raise ValueError("pending question must be answered first")
        self.pending_question = question
        self.status = "asking"

    def add_answer(self, answer: str) -> None:
        answer = answer.strip()
        if not self.pending_question:
            raise ValueError("no pending question to answer")
        if not answer:
            raise ValueError("answer must be non-empty")
        self.history.append(DialogueTurn(question=self.pending_question, answer=answer))
        self.pending_question = None
        self.status = "asking"

    def mark_ready(self, readiness: dict[str, object]) -> None:
        if self.pending_question:
            raise ValueError("pending question must be answered first")
        self.readiness = readiness
        self.status = "ready"

    def mark_final(self, final_answer: str) -> None:
        final_answer = final_answer.strip()
        if not final_answer:
            raise ValueError("final answer must be non-empty")
        self.final_answer = final_answer
        self.status = "final"
        self.pending_question = None

    def add_timeline_event(self, event: dict[str, object]) -> None:
        if not isinstance(event, dict):
            return
        normalized = dict(event)
        normalized.setdefault("turn", self.turn_count)
        normalized.setdefault("event_type", "profile_update")
        self.timeline.append(normalized)

    def latest_timeline_event(self) -> dict[str, object] | None:
        return self.timeline[-1] if self.timeline else None

    def mark_stopped(self) -> None:
        self.status = "stopped"
        self.mode = "blocked"
        self.pending_question = None

    def restart(self, user_input: str, mode: str, task_label: str, final_output_label: str) -> None:
        self.user_input = user_input.strip()
        self.history = []
        self.status = "idle"
        self.readiness = None
        self.final_answer = None
        self.pending_question = None
        self.mode = mode
        self.task_label = task_label
        self.final_output_label = final_output_label
        self.info_schema = []
        self.slot_states = {}
        self.do_not_ask = []
        self.next_question_goal = ""
        self.question_style = ""
        self.final_plan_mode = "normal"
        self.planner_decision = None
        self.timeline = []

    def apply_planner_decision(self, decision: dict[str, object]) -> None:
        self.planner_decision = decision
        self.next_question_goal = str(decision.get("next_question_goal", "")).strip()
        self.question_style = str(decision.get("question_style", "")).strip()
        self.final_plan_mode = str(decision.get("final_plan_mode", self.final_plan_mode)).strip() or self.final_plan_mode
        raw_do_not_ask = decision.get("do_not_ask", [])
        self.do_not_ask = [str(item).strip() for item in raw_do_not_ask if str(item).strip()] if isinstance(raw_do_not_ask, list) else []
        for update in list(decision.get("slot_updates", [])) + list(decision.get("inferred_updates", [])):
            if not isinstance(update, dict):
                continue
            slot = str(update.get("slot", "")).strip()
            if not slot:
                continue
            self.slot_states[slot] = {
                "status": str(update.get("status", "collected")).strip() or "collected",
                "value": str(update.get("value", "")).strip(),
                "source": str(update.get("source", "")).strip(),
                "reason": str(update.get("reason", "")).strip(),
            }

    def to_public_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "user_input": self.user_input,
            "history": [turn.to_dict() for turn in self.history],
            "turn_count": self.turn_count,
            "status": self.status,
            "readiness": self.readiness,
            "final_answer": self.final_answer,
            "pending_question": self.pending_question,
            "mode": self.mode,
            "task_label": self.task_label,
            "final_output_label": self.final_output_label,
            "info_schema": self.info_schema,
            "slot_states": self.slot_states,
            "do_not_ask": self.do_not_ask,
            "next_question_goal": self.next_question_goal,
            "question_style": self.question_style,
            "final_plan_mode": self.final_plan_mode,
            "planner_decision": self.planner_decision,
            "timeline": self.timeline,
        }
