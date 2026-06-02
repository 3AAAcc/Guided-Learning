#!/usr/bin/env python3
"""Compare two rollout files and explain turn-level regressions.

This script is intentionally CPU-only. It aligns rollout records by id and turn,
then reports where a formerly positive turn became repeat-only or no-evidence.
It can also inspect the per-turn training rows that produced a checkpoint and
show which repeated slots were still reinforced as positive mixed rows.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl


PROFILE_LABELS = {
    "learner_background": "学习者背景/身份",
    "prior_knowledge": "已有基础",
    "learning_goal": "学习目标",
    "time_budget": "可投入时间",
    "constraints": "学习限制",
    "learning_preference": "学习偏好",
    "assessment_context": "考试/评估背景",
}
POSITIVE_CATEGORIES = {"clean", "mixed"}
NEGATIVE_CATEGORIES = {"repeat_only", "no_evidence"}


def _as_int_list(value: Any) -> list[int]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        return []
    return sorted({item for item in value if isinstance(item, int) and item >= 0})


def _counter_to_dict(counter: Counter) -> dict[Any, int]:
    return dict(sorted(counter.items(), key=lambda item: (-item[1], str(item[0]))))


def _string_counter_to_dict(counter: Counter) -> dict[str, int]:
    return {str(key): value for key, value in _counter_to_dict(counter).items()}


def turn_category(turn: dict[str, Any]) -> str:
    new_evidence = _as_int_list(turn.get("new_evidence_indices"))
    repeated_evidence = _as_int_list(turn.get("repeated_evidence_indices"))
    evidence = _as_int_list(turn.get("evidence_indices"))
    if new_evidence and repeated_evidence:
        return "mixed"
    if new_evidence:
        return "clean"
    if repeated_evidence:
        return "repeat_only"
    if not evidence:
        return "no_evidence"
    return "other"


def evidence_label(item: dict[str, Any]) -> str:
    kind = item.get("kind")
    if kind == "profile_field":
        key = str(item.get("key", ""))
        return PROFILE_LABELS.get(key, key or "profile_field")
    if kind == "askable_output_preference":
        return str(item.get("slot_label") or item.get("key") or "askable_output_preference")
    return str(item.get("text") or item.get("key") or kind or "evidence")


def _environment_maps(environments: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[int, str]], dict[str, dict[int, str]]]:
    env_by_id: dict[str, dict[str, Any]] = {}
    labels_by_id: dict[str, dict[int, str]] = {}
    kinds_by_id: dict[str, dict[int, str]] = {}
    for env in environments:
        record_id = env.get("id")
        if not isinstance(record_id, str):
            continue
        env_by_id[record_id] = env
        labels_by_id[record_id] = {}
        kinds_by_id[record_id] = {}
        for item in env.get("evidence_items", []):
            index = item.get("index")
            if not isinstance(index, int):
                continue
            labels_by_id[record_id][index] = evidence_label(item)
            kinds_by_id[record_id][index] = str(item.get("kind") or "unknown")
    return env_by_id, labels_by_id, kinds_by_id


def _turns_by_number(record: dict[str, Any]) -> dict[int, dict[str, Any]]:
    result = {}
    for turn in record.get("turns", []):
        turn_number = turn.get("turn")
        if isinstance(turn_number, int):
            result[turn_number] = turn
    return result


def compare_rollout_records(
    before_records: list[dict[str, Any]],
    after_records: list[dict[str, Any]],
    environments: list[dict[str, Any]],
    max_examples: int = 20,
    max_reward_drops: int = 20,
) -> dict[str, Any]:
    before_by_id = {record["id"]: record for record in before_records if isinstance(record.get("id"), str)}
    after_by_id = {record["id"]: record for record in after_records if isinstance(record.get("id"), str)}
    env_by_id, labels_by_id, kinds_by_id = _environment_maps(environments)

    transition_counts: Counter[tuple[str, str]] = Counter()
    worsened_by_turn: Counter[int] = Counter()
    improved_by_turn: Counter[int] = Counter()
    worsened_task_types: Counter[str] = Counter()
    worsened_difficulties: Counter[str] = Counter()
    worsened_repeated_labels: Counter[str] = Counter()
    worsened_repeated_kinds: Counter[str] = Counter()
    improved_neg_to_pos = 0
    worsened_examples: list[dict[str, Any]] = []
    reward_drops: list[dict[str, Any]] = []
    same_negative = 0

    for record_id in sorted(set(before_by_id) & set(after_by_id)):
        before = before_by_id[record_id]
        after = after_by_id[record_id]
        before_reward = float(before.get("reward_sum", 0.0))
        after_reward = float(after.get("reward_sum", 0.0))
        reward_drops.append(
            {
                "id": record_id,
                "task_type": env_by_id.get(record_id, {}).get("task_type"),
                "difficulty": env_by_id.get(record_id, {}).get("difficulty"),
                "before_reward_sum": before_reward,
                "after_reward_sum": after_reward,
                "delta": after_reward - before_reward,
            }
        )
        before_turns = _turns_by_number(before)
        after_turns = _turns_by_number(after)
        for turn_number in sorted(set(before_turns) & set(after_turns)):
            before_turn = before_turns[turn_number]
            after_turn = after_turns[turn_number]
            before_category = turn_category(before_turn)
            after_category = turn_category(after_turn)
            transition_counts[(before_category, after_category)] += 1
            if before_category in POSITIVE_CATEGORIES and after_category in NEGATIVE_CATEGORIES:
                repeated_indices = _as_int_list(after_turn.get("repeated_evidence_indices"))
                if repeated_indices:
                    for index in repeated_indices:
                        label = labels_by_id.get(record_id, {}).get(index, f"evidence_{index}")
                        kind = kinds_by_id.get(record_id, {}).get(index, "unknown")
                        worsened_repeated_labels[label] += 1
                        worsened_repeated_kinds[kind] += 1
                else:
                    worsened_repeated_labels["no_evidence"] += 1
                    worsened_repeated_kinds["no_evidence"] += 1
                worsened_by_turn[turn_number] += 1
                env = env_by_id.get(record_id, {})
                worsened_task_types[str(env.get("task_type") or "unknown")] += 1
                worsened_difficulties[str(env.get("difficulty") or "unknown")] += 1
                if len(worsened_examples) < max_examples:
                    worsened_examples.append(
                        {
                            "id": record_id,
                            "turn": turn_number,
                            "task_type": env.get("task_type"),
                            "difficulty": env.get("difficulty"),
                            "before_category": before_category,
                            "after_category": after_category,
                            "repeated_labels": [
                                labels_by_id.get(record_id, {}).get(index, f"evidence_{index}")
                                for index in repeated_indices
                            ]
                            or ["no_evidence"],
                            "before_question": before_turn.get("question"),
                            "after_question": after_turn.get("question"),
                        }
                    )
            elif before_category in NEGATIVE_CATEGORIES and after_category in POSITIVE_CATEGORIES:
                improved_neg_to_pos += 1
                improved_by_turn[turn_number] += 1
            elif before_category in NEGATIVE_CATEGORIES and after_category in NEGATIVE_CATEGORIES:
                same_negative += 1

    largest_reward_drops = sorted(reward_drops, key=lambda item: (item["delta"], item["id"]))[:max_reward_drops]
    return {
        "aligned_records": len(set(before_by_id) & set(after_by_id)),
        "transition_counts": {
            f"{before}->{after}": count for (before, after), count in sorted(transition_counts.items())
        },
        "worsened_pos_to_neg": sum(worsened_by_turn.values()),
        "improved_neg_to_pos": improved_neg_to_pos,
        "same_negative": same_negative,
        "worsened_by_turn": dict(sorted(worsened_by_turn.items())),
        "improved_by_turn": dict(sorted(improved_by_turn.items())),
        "worsened_task_types": _string_counter_to_dict(worsened_task_types),
        "worsened_difficulties": _string_counter_to_dict(worsened_difficulties),
        "worsened_repeated_labels": _string_counter_to_dict(worsened_repeated_labels),
        "worsened_repeated_kinds": _string_counter_to_dict(worsened_repeated_kinds),
        "largest_reward_drops": largest_reward_drops,
        "worsened_examples": worsened_examples,
    }


def analyze_training_rows(rows: list[dict[str, Any]], environments: list[dict[str, Any]]) -> dict[str, Any]:
    _, labels_by_id, _ = _environment_maps(environments)
    reward_counts: Counter[str] = Counter()
    turn_reward_counts: dict[int, Counter[str]] = {}
    mixed_positive_repeated_labels: Counter[str] = Counter()
    mixed_positive_new_labels: Counter[str] = Counter()
    repeat_only_labels: Counter[str] = Counter()

    for row in rows:
        reward = float(row.get("reward_score", 0.0))
        reward_key = f"{reward:.1f}"
        reward_counts[reward_key] += 1
        extra = row.get("extra_info", {})
        extra = extra if isinstance(extra, dict) else {}
        turn_number = extra.get("turn")
        if isinstance(turn_number, int):
            turn_reward_counts.setdefault(turn_number, Counter())[reward_key] += 1
        record_id = extra.get("id")
        if not isinstance(record_id, str):
            continue
        new_indices = _as_int_list(extra.get("new_evidence_indices"))
        repeated_indices = _as_int_list(extra.get("repeated_evidence_indices"))
        if reward > 0 and new_indices and repeated_indices:
            for index in repeated_indices:
                mixed_positive_repeated_labels[labels_by_id.get(record_id, {}).get(index, f"evidence_{index}")] += 1
            for index in new_indices:
                mixed_positive_new_labels[labels_by_id.get(record_id, {}).get(index, f"evidence_{index}")] += 1
        elif reward < 0 and repeated_indices:
            for index in repeated_indices:
                repeat_only_labels[labels_by_id.get(record_id, {}).get(index, f"evidence_{index}")] += 1

    return {
        "rows": len(rows),
        "reward_counts": _string_counter_to_dict(reward_counts),
        "turn_reward_counts": {
            turn: _string_counter_to_dict(counter) for turn, counter in sorted(turn_reward_counts.items())
        },
        "mixed_positive_repeated_labels": _string_counter_to_dict(mixed_positive_repeated_labels),
        "mixed_positive_new_labels": _string_counter_to_dict(mixed_positive_new_labels),
        "repeat_only_labels": _string_counter_to_dict(repeat_only_labels),
    }



def resolve_training_environments(
    eval_environments: list[dict[str, Any]],
    training_environments: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    return training_environments if training_environments is not None else eval_environments

def print_report(report: dict[str, Any]) -> None:
    print("rollout regression comparison")
    print(f"aligned_records: {report['aligned_records']}")
    print(f"worsened_pos_to_neg: {report['worsened_pos_to_neg']}")
    print(f"improved_neg_to_pos: {report['improved_neg_to_pos']}")
    print(f"same_negative: {report['same_negative']}")
    print(f"worsened_by_turn: {report['worsened_by_turn']}")
    print(f"improved_by_turn: {report['improved_by_turn']}")
    print("worsened_repeated_labels:")
    for label, count in list(report["worsened_repeated_labels"].items())[:20]:
        print(f"  {label}: {count}")
    print("worsened_repeated_kinds:")
    for kind, count in report["worsened_repeated_kinds"].items():
        print(f"  {kind}: {count}")
    print("largest_reward_drops:")
    for item in report["largest_reward_drops"][:10]:
        print(
            f"  {item['id']} {item['task_type']} {item['difficulty']} "
            f"delta={item['delta']:.4f} {item['before_reward_sum']:.4f}->{item['after_reward_sum']:.4f}"
        )
    print("worsened_examples:")
    for item in report["worsened_examples"][:10]:
        print(
            f"  {item['id']} turn{item['turn']} {item['before_category']}->{item['after_category']} "
            f"labels={item['repeated_labels']}"
        )
        print(f"    before: {item['before_question']}")
        print(f"    after: {item['after_question']}")


def print_training_report(report: dict[str, Any]) -> None:
    print("training row reinforcement audit")
    print(f"rows: {report['rows']}")
    print(f"reward_counts: {report['reward_counts']}")
    print(f"turn_reward_counts: {report['turn_reward_counts']}")
    print("mixed_positive_repeated_labels:")
    for label, count in list(report["mixed_positive_repeated_labels"].items())[:20]:
        print(f"  {label}: {count}")
    print("mixed_positive_new_labels:")
    for label, count in list(report["mixed_positive_new_labels"].items())[:20]:
        print(f"  {label}: {count}")
    print("repeat_only_labels:")
    for label, count in list(report["repeat_only_labels"].items())[:20]:
        print(f"  {label}: {count}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare rollout regressions between two checkpoints")
    parser.add_argument("--before", type=Path, required=True, help="Baseline rollout JSONL")
    parser.add_argument("--after", type=Path, required=True, help="Candidate rollout JSONL")
    parser.add_argument("--env", type=Path, required=True, help="Matching PPO environment JSONL")
    parser.add_argument("--training-rows", type=Path, help="Optional per-turn training rows JSONL to audit")
    parser.add_argument("--training-env", type=Path, help="Environment JSONL matching --training-rows; defaults to --env")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    parser.add_argument("--examples", type=int, default=20)
    args = parser.parse_args()

    environments = load_jsonl(args.env)
    report = {
        "comparison": compare_rollout_records(
            load_jsonl(args.before),
            load_jsonl(args.after),
            environments,
            max_examples=args.examples,
        )
    }
    if args.training_rows:
        training_environments = resolve_training_environments(
            environments,
            load_jsonl(args.training_env) if args.training_env else None,
        )
        report["training_rows"] = analyze_training_rows(load_jsonl(args.training_rows), training_environments)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_report(report["comparison"])
        if "training_rows" in report:
            print()
            print_training_report(report["training_rows"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
