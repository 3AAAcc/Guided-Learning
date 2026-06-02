#!/usr/bin/env python3
"""Build PPO/RFT dataset records for Qwen proactive information gathering.

The policy prompt must expose only visible information `<o,i>` and dialogue
history. Hidden `<p,s>` and evidence items are preserved for oracle/reward code
but must not appear in the prompt seen by the trainable Qwen policy.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl, write_jsonl
    from scripts.prepare_rl_data import OUTPUT_EVIDENCE_MODES, build_environment
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl, write_jsonl
    from prepare_rl_data import OUTPUT_EVIDENCE_MODES, build_environment


POLICY_STATE_MODES = {
    "none",
    "covered-evidence",
    "covered-evidence-v2",
    "covered-evidence-v3",
    "covered-evidence-v4",
    "covered-evidence-v4b",
}

CORE_PRIORITY_LABELS = [
    "学习者背景/身份",
    "已有基础",
    "学习目标",
    "可投入时间",
    "学习偏好",
    "学习限制",
    "薄弱点",
    "最终方案内容/成果形式/评估方式",
]

ASKABLE_OUTPUT_LABELS = {
    "plan_granularity": "方案粒度",
    "format_preference": "输出形式",
    "evaluation_preference": "评价/自测标准",
    "practice_output": "练习产出/检查方式",
    "exam_tracking": "模考/错题跟踪",
    "deliverable_preference": "交付物形式/验收标准",
    "remediation_report": "诊断报告/复查标准",
}

EVIDENCE_KEY_LABELS = {
    "learner_background": "学习者背景/身份",
    "prior_knowledge": "已有基础",
    "time_budget": "可投入时间",
    "learning_goal": "学习目标",
    "learning_preference": "学习偏好",
    "constraints": "学习限制",
    "assessment_context": "考试/评估背景",
    "weakness": "薄弱点",
    "weak_point": "薄弱点",
    "current_difficulty": "当前困难",
    "knowledge_gap": "知识缺口",
    "identified_weakness": "已识别薄弱点",
}


def evidence_slot_label(item: dict[str, Any]) -> str:
    kind = str(item.get("kind", "")).strip()
    key = str(item.get("key", "")).strip()
    if kind == "profile_field":
        return EVIDENCE_KEY_LABELS.get(key, key or "学习者信息")
    if kind == "output_requirement":
        if key.startswith("requirement_"):
            suffix = key.rsplit("_", 1)[-1]
            try:
                return f"输出要求{int(suffix) + 1}"
            except ValueError:
                pass
        return f"输出要求:{key}" if key else "输出要求"
    if kind == "askable_output_preference":
        return ASKABLE_OUTPUT_LABELS.get(key, f"输出偏好:{key}" if key else "输出偏好")
    return key or kind or "未知信息槽"


def format_evidence_slot_state(
    evidence_items: list[dict[str, Any]] | None,
    covered_evidence_indices: set[int] | list[int] | None,
    state_mode: str = "covered-evidence",
) -> str:
    if not evidence_items:
        return ""
    if state_mode not in {"covered-evidence", "covered-evidence-v2", "covered-evidence-v3", "covered-evidence-v4", "covered-evidence-v4b"}:
        raise ValueError(f"unsupported evidence state mode: {state_mode}")
    covered = set(covered_evidence_indices or [])
    covered_labels: list[str] = []
    for item in evidence_items:
        if item.get("index") in covered:
            covered_labels.append(evidence_slot_label(item))
    deduped_covered_labels = list(dict.fromkeys(covered_labels))
    covered_text = "、".join(deduped_covered_labels) if deduped_covered_labels else "无"
    if state_mode in {"covered-evidence-v2", "covered-evidence-v3", "covered-evidence-v4", "covered-evidence-v4b"}:
        suggested_labels = [label for label in CORE_PRIORITY_LABELS if label not in set(deduped_covered_labels)]
        suggested_text = "、".join(suggested_labels) if suggested_labels else "最终方案内容/成果形式/评估方式"
        lines = [
            "对话状态（只显示已从用户回答中获得的信息槽名称，不显示隐藏答案）：",
            f"已覆盖信息槽：{covered_text}",
            "下一轮必须避开已覆盖信息槽。",
            f"可优先考虑仍未明确的通用类别：{suggested_text}。",
        ]
        if state_mode in {"covered-evidence-v3", "covered-evidence-v4", "covered-evidence-v4b"}:
            covered_output_labels = []
            uncovered_output_labels = []
            for item in evidence_items:
                if item.get("kind") != "askable_output_preference":
                    continue
                if item.get("index") in covered:
                    covered_output_labels.append(evidence_slot_label(item))
                else:
                    uncovered_output_labels.append(evidence_slot_label(item))
            deduped_covered_output_labels = list(dict.fromkeys(covered_output_labels))
            deduped_uncovered_output_labels = list(dict.fromkeys(uncovered_output_labels))
            output_text = "、".join(deduped_uncovered_output_labels) if deduped_uncovered_output_labels else "无"
            if state_mode in {"covered-evidence-v4", "covered-evidence-v4b"}:
                profile_covered_labels = []
                for item in evidence_items:
                    if item.get("kind") == "profile_field" and item.get("index") in covered:
                        profile_covered_labels.append(evidence_slot_label(item))
                profile_text = "、".join(list(dict.fromkeys(profile_covered_labels))) if profile_covered_labels else "无"
                covered_output_text = "、".join(deduped_covered_output_labels) if deduped_covered_output_labels else "无"
                lines.append(f"已覆盖的学习者信息槽：{profile_text}。")
                lines.append(f"已覆盖的输出偏好类别：{covered_output_text}。")
            lines.append(f"仍未覆盖的输出偏好类别：{output_text}。")
            lines.append("若核心学习者信息已基本明确，优先询问仍未覆盖的输出偏好；不要询问资源、社群、平台或泛兴趣。")
            if state_mode in {"covered-evidence-v4", "covered-evidence-v4b"}:
                lines.append("如果学习目标或学习偏好已覆盖，不要换一种说法重复询问学习方式、材料形式、兴趣方向或目标层级。")
                lines.append("需要问输出偏好时，直接围绕输出形式、方案粒度、评价标准或交付物验收方式提问。")
                if state_mode == "covered-evidence-v4b":
                    lines.append("输出形式指最终方案如何呈现，例如表格、清单或分阶段结构；不是学习材料媒介、工具平台、纸质/电子资料或发布渠道。")
                    lines.append("交付物形式/验收标准指最终成果要交什么、怎样算完成；不要询问社交媒体发布、目标受众、代码托管平台或纸质/电子材料偏好。")
        return "\n".join(lines)
    return (
        "对话状态（只显示已从用户回答中获得的信息槽名称，不显示隐藏答案）：\n"
        f"已覆盖信息槽：{covered_text}\n"
        "下一轮问题必须避开已覆盖信息槽。可优先考虑仍未明确的通用类别："
        "学习者背景/身份、已有基础、学习目标、可投入时间、学习偏好、学习限制、薄弱点、"
        "输出偏好（方案粒度、输出形式、交付物形式、评价/自测标准）。"
    )


def format_history(history: list[dict[str, str]] | None) -> str:
    if not history:
        return "无"
    lines: list[str] = []
    for index, turn in enumerate(history, start=1):
        question = str(turn.get("question", "")).strip()
        answer = str(turn.get("answer", "")).strip()
        lines.append(f"第{index}轮 Assistant 问：{question}")
        lines.append(f"第{index}轮 User 答：{answer}")
    return "\n".join(lines)


def format_stop_instruction(
    history: list[dict[str, str]] | None, allow_stop: bool = False, min_stop_turn: int = 5
) -> str:
    if not allow_stop:
        return ""
    current_turn = len(history or []) + 1
    if current_turn < min_stop_turn:
        return ""
    return (
        "停止规则：如果已有信息已经足够制定个性化方案，或者下一轮只能重复已覆盖信息槽/"
        "询问低价值细节，请只输出“停止提问”。否则，只输出一个最有价值的澄清问题。"
    )


def build_policy_prompt(
    objective: str,
    user_input: str,
    history: list[dict[str, str]] | None = None,
    evidence_items: list[dict[str, Any]] | None = None,
    covered_evidence_indices: set[int] | list[int] | None = None,
    allow_stop: bool = False,
    min_stop_turn: int = 5,
    state_mode: str = "covered-evidence",
) -> str:
    slot_state = format_evidence_slot_state(evidence_items, covered_evidence_indices, state_mode=state_mode)
    if state_mode in {"covered-evidence-v2", "covered-evidence-v3", "covered-evidence-v4", "covered-evidence-v4b"} and slot_state and len(history or []) + 1 >= 4:
        slot_state = (
            f"{slot_state}\n"
            "如果这些核心类别都已明确，不要转向低价值的资源、社群或泛兴趣问题。"
        )
    slot_state_block = f"\n{slot_state}\n" if slot_state else ""
    stop_instruction = format_stop_instruction(history, allow_stop=allow_stop, min_stop_turn=min_stop_turn)
    stop_instruction_block = f"\n{stop_instruction}\n" if stop_instruction else ""
    if allow_stop and len(history or []) + 1 >= min_stop_turn:
        output_rule = "只输出一个问题，或者在满足停止规则时只输出“停止提问”。不要输出最终学习方案。"
    else:
        output_rule = "只输出一个问题，不要输出最终学习方案。"
    return f"""你是一个主动信息收集助手。用户请求信息不完整时，不要直接给最终方案。
请只提出一个最有价值的澄清问题，用来获取完成任务所需但用户尚未说明的信息。
提问前先根据已有对话判断哪些信息已经获得，不要追问用户已经回答过的内容。
优先询问尚未覆盖、且对最终方案有独立作用的学习者背景、目标、基础、时间、限制、方案粒度、输出形式、交付物形式或评价方式。

任务目标：{objective}
用户输入：{user_input}
已有对话：
{format_history(history)}
{slot_state_block}{stop_instruction_block}
{output_rule}"""


def build_ppo_record(
    task: dict[str, Any],
    profile_granularity: str = "field",
    output_evidence_mode: str = "requirements",
) -> dict[str, Any]:
    env = build_environment(
        task,
        profile_granularity=profile_granularity,
        output_evidence_mode=output_evidence_mode,
    )
    return {
        "id": env["id"],
        "task_type": env.get("task_type"),
        "domain": env.get("domain"),
        "difficulty": env.get("difficulty"),
        "split": env.get("split"),
        "visible": env["visible"],
        "hidden": env["hidden"],
        "evidence_items": env["evidence_items"],
        "turn_budget": 5,
        "initial_policy_prompt": build_policy_prompt(
            env["visible"]["objective"], env["visible"]["user_input"], history=[]
        ),
    }


def build_ppo_records(
    tasks: list[dict[str, Any]],
    split: str | None = None,
    limit: int | None = None,
    profile_granularity: str = "field",
    output_evidence_mode: str = "requirements",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for task in tasks:
        metadata = task.get("metadata", {})
        task_split = metadata.get("split") if isinstance(metadata, dict) else None
        if split and task_split != split:
            continue
        records.append(
            build_ppo_record(
                task,
                profile_granularity=profile_granularity,
                output_evidence_mode=output_evidence_mode,
            )
        )
        if limit is not None and len(records) >= limit:
            break
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Build PPO/RFT dataset records for Qwen policy training")
    parser.add_argument("--input", type=Path, default=Path("data/tasks.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "dev", "test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--profile-granularity", choices=["field", "subslot"], default="field")
    parser.add_argument("--output-evidence-mode", choices=sorted(OUTPUT_EVIDENCE_MODES), default="requirements")
    args = parser.parse_args()

    tasks = load_jsonl(args.input)
    write_jsonl(
        args.output,
        build_ppo_records(
            tasks,
            split=args.split,
            limit=args.limit,
            profile_granularity=args.profile_granularity,
            output_evidence_mode=args.output_evidence_mode,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
