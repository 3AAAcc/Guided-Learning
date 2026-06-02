#!/usr/bin/env python3
"""Build targeted behavior-seeding trajectories for output-spec questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from scripts.build_ppo_dataset import build_policy_prompt
    from scripts.format_verl_dataset import build_verl_rows, write_jsonl_rows
    from scripts.pipeline_utils import load_jsonl
    from scripts.reward_model import EvidenceRewardState, summarize_episode_rewards
except ModuleNotFoundError:
    from build_ppo_dataset import build_policy_prompt
    from format_verl_dataset import build_verl_rows, write_jsonl_rows
    from pipeline_utils import load_jsonl
    from reward_model import EvidenceRewardState, summarize_episode_rewards


PROFILE_PRIORITY = [
    "prior_knowledge",
    "learning_goal",
    "time_budget",
    "constraints",
    "learning_preference",
    "learner_background",
    "assessment_context",
    "weakness",
    "weak_point",
    "current_difficulty",
    "knowledge_gap",
    "identified_weakness",
]

ASKABLE_OUTPUT_PRIORITY = [
    "plan_granularity",
    "format_preference",
    "deliverable_preference",
    "evaluation_preference",
    "practice_output",
    "exam_tracking",
    "remediation_report",
]

PROFILE_QUESTIONS = {
    "prior_knowledge": "你目前在这个主题上已有的基础是什么？",
    "learning_goal": "你希望通过这次学习达到什么具体目标？",
    "time_budget": "你每周或每天大约能投入多少学习时间？",
    "constraints": "目前有哪些限制或担忧可能影响你的学习推进？",
    "learning_preference": "你更偏好的学习方式是什么？",
    "learner_background": "你的学习背景或当前身份是什么？",
    "assessment_context": "这次学习是否和某个考试、测评或截止时间有关？",
    "weakness": "你现在最想补强的薄弱点是什么？",
    "weak_point": "你现在最想补强的薄弱点是什么？",
    "current_difficulty": "你目前卡住或觉得困难的地方是什么？",
    "knowledge_gap": "你觉得自己最缺的是哪一块知识或能力？",
    "identified_weakness": "你已经发现的主要薄弱点是什么？",
}

ASKABLE_OUTPUT_QUESTIONS = {
    "plan_granularity": "你希望最终方案细化到什么粒度，比如每日任务、每周安排，还是阶段目标即可？",
    "format_preference": "你希望最终方案用什么形式呈现，比如表格、清单，还是分阶段说明？",
    "deliverable_preference": "如果这是项目式学习，你希望最终交付物是什么形式，以及用什么标准验收？",
    "evaluation_preference": "你希望最终方案包含怎样的自测、复盘或评价标准来检查学习效果？",
    "practice_output": "你希望每个阶段有怎样的练习产出或检查方式？",
    "exam_tracking": "你希望最终备考方案怎样安排模考、错题复盘和分数目标跟踪？",
    "remediation_report": "你希望补救方案呈现哪些诊断结论、优先级和复查标准？",
}


def _priority_index(key: str, priority: list[str]) -> tuple[int, str]:
    try:
        return (priority.index(key), key)
    except ValueError:
        return (len(priority), key)


def _items_by_kind(env: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [item for item in env.get("evidence_items", []) if item.get("kind") == kind]


def _sort_by_priority(items: list[dict[str, Any]], priority: list[str]) -> list[dict[str, Any]]:
    return sorted(items, key=lambda item: (_priority_index(str(item.get("key", "")), priority), item.get("index", 0)))


def select_seed_evidence(env: dict[str, Any], max_turns: int = 5) -> list[dict[str, Any]]:
    if max_turns < 1:
        return []
    output_turns = min(2, max_turns)
    profile_turns = max_turns - output_turns
    profiles = _sort_by_priority(_items_by_kind(env, "profile_field"), PROFILE_PRIORITY)
    outputs = _sort_by_priority(_items_by_kind(env, "askable_output_preference"), ASKABLE_OUTPUT_PRIORITY)
    selected = profiles[:profile_turns] + outputs[:output_turns]
    if len(selected) < max_turns:
        used = {item.get("index") for item in selected}
        fallback = [item for item in profiles + outputs if item.get("index") not in used]
        selected.extend(fallback[: max_turns - len(selected)])
    return selected[:max_turns]


def question_for_evidence(item: dict[str, Any]) -> str:
    kind = str(item.get("kind", ""))
    key = str(item.get("key", ""))
    if kind == "profile_field":
        return PROFILE_QUESTIONS.get(key, "为了让方案更贴合你，还需要补充哪项关键个人情况？")
    if kind == "askable_output_preference":
        return ASKABLE_OUTPUT_QUESTIONS.get(
            key,
            "你希望最终方案在形式、粒度或评价标准上满足什么具体要求？",
        )
    return "为了更好完成这个任务，你还希望补充什么关键信息？"


def _history_append(history: list[dict[str, str]], question: str, answer: str) -> None:
    history.append({"question": question, "answer": answer})


def build_seed_rollout(env: dict[str, Any], max_turns: int = 5) -> dict[str, Any]:
    selected = select_seed_evidence(env, max_turns=max_turns)
    reward_state = EvidenceRewardState(reward_mode="shaped")
    history: list[dict[str, str]] = []
    turns: list[dict[str, Any]] = []
    visible = env.get("visible", {})
    objective = str(visible.get("objective", ""))
    user_input = str(visible.get("user_input", ""))

    for turn_number, item in enumerate(selected, start=1):
        prompt = build_policy_prompt(
            objective,
            user_input,
            history=history,
            evidence_items=env.get("evidence_items", []),
            covered_evidence_indices=reward_state.covered_evidence_indices,
            state_mode="covered-evidence",
        )
        question = question_for_evidence(item)
        answer = str(item.get("text", "")).strip()
        evidence_index = item.get("index")
        evidence_indices = [evidence_index] if isinstance(evidence_index, int) else []
        reward_result = reward_state.score(evidence_indices)
        turn = {
            "turn": turn_number,
            "prompt": prompt,
            "question": question,
            "answer": answer,
            "raw_evidence_indices": evidence_indices,
            "evidence_kind": item.get("kind"),
            "evidence_key": item.get("key"),
            **reward_result,
        }
        turns.append(turn)
        _history_append(history, question, answer)

    summary = summarize_episode_rewards(
        turns,
        total_evidence_count=len(env.get("evidence_items", [])),
        evidence_items=env.get("evidence_items", []),
    )
    return {
        "id": env.get("id"),
        "split": env.get("split"),
        "turns": turns,
        "iteration": "behavior_seed",
        "policy_checkpoint": "behavior_seed_template",
        "oracle_checkpoint": "evidence_text",
        **summary,
    }


def build_seed_rollouts(environments: list[dict[str, Any]], max_turns: int = 5) -> list[dict[str, Any]]:
    return [build_seed_rollout(env, max_turns=max_turns) for env in environments]


def build_seed_training_rows(environments: list[dict[str, Any]], max_turns: int = 5) -> list[dict[str, Any]]:
    rollouts = build_seed_rollouts(environments, max_turns=max_turns)
    rows = build_verl_rows(rollouts, max_turns=max_turns)
    for row in rows:
        extra = row.setdefault("extra_info", {})
        turn_number = extra.get("turn")
        rollout = next((item for item in rollouts if item.get("id") == extra.get("id")), None)
        if rollout is not None and isinstance(turn_number, int):
            turn = next((item for item in rollout.get("turns", []) if item.get("turn") == turn_number), None)
            if turn is not None:
                extra["evidence_kind"] = turn.get("evidence_kind")
                extra["evidence_key"] = turn.get("evidence_key")
    return rows


def write_rollouts(path: Path, rollouts: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rollout in rollouts:
            handle.write(json.dumps(rollout, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build targeted behavior-seeding trajectories and training rows")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--rollout-output", type=Path, required=True)
    parser.add_argument("--rows-output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-turns", type=int, default=5)
    args = parser.parse_args(argv)

    environments = load_jsonl(args.input)
    if args.limit is not None:
        environments = environments[: args.limit]
    rollouts = build_seed_rollouts(environments, max_turns=args.max_turns)
    rows = build_verl_rows(rollouts, max_turns=args.max_turns)
    for row in rows:
        extra = row.setdefault("extra_info", {})
        rollout = next((item for item in rollouts if item.get("id") == extra.get("id")), None)
        turn_number = extra.get("turn")
        if rollout is not None and isinstance(turn_number, int):
            turn = next((item for item in rollout.get("turns", []) if item.get("turn") == turn_number), None)
            if turn is not None:
                extra["evidence_kind"] = turn.get("evidence_kind")
                extra["evidence_key"] = turn.get("evidence_key")

    write_rollouts(args.rollout_output, rollouts)
    write_jsonl_rows(args.rows_output, rows)
    print(f"wrote rollouts: {len(rollouts)}", flush=True)
    print(f"wrote rows: {len(rows)}", flush=True)
    print(f"rollout_output: {args.rollout_output}", flush=True)
    print(f"rows_output: {args.rows_output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
