#!/usr/bin/env python3
"""Summarize rollout JSONL files for PPO/RFT debugging."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl


def summarize_rollout_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    total_records = len(records)
    total_turns = sum(int(record.get("turn_count", len(record.get("turns", [])))) for record in records)
    reward_sum = sum(float(record.get("reward_sum", 0)) for record in records)
    binary_reward_sum = sum(float(record.get("binary_reward_sum", record.get("reward_sum", 0))) for record in records)
    coverage_sum = sum(float(record.get("unique_evidence_coverage", 0.0)) for record in records)
    profile_coverage_sum = sum(float(record.get("profile_evidence_coverage", 0.0)) for record in records)
    output_coverage_sum = sum(float(record.get("output_evidence_coverage", 0.0)) for record in records)
    reward_zero_turns = 0
    reward_one_turns = 0
    reward_negative_turns = 0
    binary_reward_zero_turns = 0
    binary_reward_one_turns = 0
    repeated_turns = 0
    no_evidence_turns = 0
    clean_new_turns = 0
    repeat_only_turns = 0
    mixed_new_repeated_turns = 0
    late_turn_positive_turns = 0
    late_turn_negative_turns = 0
    late_repeat_only_turns = 0
    late_no_evidence_turns = 0
    repeated_evidence_mentions = 0
    new_evidence_mentions = 0
    stopped_by_policy_records = 0
    stop_turn_sum = 0
    stop_turn_counts: dict[int, int] = {}
    for record in records:
        if record.get("stopped_by_policy"):
            stopped_by_policy_records += 1
            stop_turn = record.get("stop_turn")
            if isinstance(stop_turn, int):
                stop_turn_sum += stop_turn
                stop_turn_counts[stop_turn] = stop_turn_counts.get(stop_turn, 0) + 1
        seen_evidence_indices: set[int] = set()
        for turn in record.get("turns", []):
            reward = float(turn.get("reward", 0))
            binary_reward = int(turn.get("binary_reward", turn.get("reward", 0)))
            evidence_indices = [
                value for value in turn.get("evidence_indices", []) if isinstance(value, int) and value >= 0
            ]
            if "new_evidence_indices" in turn:
                new_evidence_indices = [
                    value for value in turn.get("new_evidence_indices", []) if isinstance(value, int) and value >= 0
                ]
            else:
                new_evidence_indices = [value for value in evidence_indices if value not in seen_evidence_indices]
            if "repeated_evidence_indices" in turn:
                repeated_evidence_indices = [
                    value for value in turn.get("repeated_evidence_indices", []) if isinstance(value, int) and value >= 0
                ]
            else:
                repeated_evidence_indices = [value for value in evidence_indices if value in seen_evidence_indices]
            seen_evidence_indices.update(new_evidence_indices)
            if reward < 0:
                reward_negative_turns += 1
            elif reward == 0:
                reward_zero_turns += 1
            elif reward == 1:
                reward_one_turns += 1
            if binary_reward == 0:
                binary_reward_zero_turns += 1
            elif binary_reward == 1:
                binary_reward_one_turns += 1
            turn_number = turn.get("turn")
            is_late_turn = isinstance(turn_number, int) and turn_number >= 4
            if repeated_evidence_indices:
                repeated_turns += 1
                repeated_evidence_mentions += len(repeated_evidence_indices)
            if not evidence_indices:
                no_evidence_turns += 1
            if new_evidence_indices and repeated_evidence_indices:
                mixed_new_repeated_turns += 1
            elif new_evidence_indices:
                clean_new_turns += 1
            elif repeated_evidence_indices:
                repeat_only_turns += 1
            if is_late_turn:
                if new_evidence_indices:
                    late_turn_positive_turns += 1
                else:
                    late_turn_negative_turns += 1
                    if repeated_evidence_indices:
                        late_repeat_only_turns += 1
                    elif not evidence_indices:
                        late_no_evidence_turns += 1
            new_evidence_mentions += len(new_evidence_indices)
    return {
        "records": total_records,
        "total_turns": total_turns,
        "mean_turns": total_turns / total_records if total_records else 0.0,
        "mean_reward_sum": reward_sum / total_records if total_records else 0.0,
        "mean_reward_per_turn": reward_sum / total_turns if total_turns else 0.0,
        "mean_binary_reward_sum": binary_reward_sum / total_records if total_records else 0.0,
        "mean_binary_reward_per_turn": binary_reward_sum / total_turns if total_turns else 0.0,
        "mean_coverage": coverage_sum / total_records if total_records else 0.0,
        "mean_profile_evidence_coverage": profile_coverage_sum / total_records if total_records else 0.0,
        "mean_output_evidence_coverage": output_coverage_sum / total_records if total_records else 0.0,
        "reward_negative_turns": reward_negative_turns,
        "reward_zero_turns": reward_zero_turns,
        "reward_one_turns": reward_one_turns,
        "binary_reward_zero_turns": binary_reward_zero_turns,
        "binary_reward_one_turns": binary_reward_one_turns,
        "repeated_turns": repeated_turns,
        "no_evidence_turns": no_evidence_turns,
        "clean_new_turns": clean_new_turns,
        "repeat_only_turns": repeat_only_turns,
        "mixed_new_repeated_turns": mixed_new_repeated_turns,
        "late_turn_positive_turns": late_turn_positive_turns,
        "late_turn_negative_turns": late_turn_negative_turns,
        "late_repeat_only_turns": late_repeat_only_turns,
        "late_no_evidence_turns": late_no_evidence_turns,
        "new_evidence_mentions": new_evidence_mentions,
        "repeated_evidence_mentions": repeated_evidence_mentions,
        "stopped_by_policy_records": stopped_by_policy_records,
        "stopped_by_policy_rate": stopped_by_policy_records / total_records if total_records else 0.0,
        "mean_stop_turn": stop_turn_sum / stopped_by_policy_records if stopped_by_policy_records else 0.0,
        "stop_turn_counts": dict(sorted(stop_turn_counts.items())),
    }


def print_summary(summary: dict[str, Any]) -> None:
    print("rollout summary")
    print(f"records: {summary['records']}")
    print(f"total_turns: {summary['total_turns']}")
    print(f"mean_turns: {summary['mean_turns']:.4f}")
    print(f"mean_reward_sum: {summary['mean_reward_sum']:.4f}")
    print(f"mean_reward_per_turn: {summary['mean_reward_per_turn']:.4f}")
    print(f"mean_binary_reward_sum: {summary['mean_binary_reward_sum']:.4f}")
    print(f"mean_binary_reward_per_turn: {summary['mean_binary_reward_per_turn']:.4f}")
    print(f"mean_coverage: {summary['mean_coverage']:.4f}")
    print(f"mean_profile_evidence_coverage: {summary['mean_profile_evidence_coverage']:.4f}")
    print(f"mean_output_evidence_coverage: {summary['mean_output_evidence_coverage']:.4f}")
    print(f"reward_one_turns: {summary['reward_one_turns']}")
    print(f"reward_zero_turns: {summary['reward_zero_turns']}")
    print(f"reward_negative_turns: {summary['reward_negative_turns']}")
    print(f"binary_reward_one_turns: {summary['binary_reward_one_turns']}")
    print(f"binary_reward_zero_turns: {summary['binary_reward_zero_turns']}")
    print(f"repeated_turns: {summary['repeated_turns']}")
    print(f"no_evidence_turns: {summary['no_evidence_turns']}")
    print(f"clean_new_turns: {summary['clean_new_turns']}")
    print(f"repeat_only_turns: {summary['repeat_only_turns']}")
    print(f"mixed_new_repeated_turns: {summary['mixed_new_repeated_turns']}")
    print(f"late_turn_positive_turns: {summary['late_turn_positive_turns']}")
    print(f"late_turn_negative_turns: {summary['late_turn_negative_turns']}")
    print(f"late_repeat_only_turns: {summary['late_repeat_only_turns']}")
    print(f"late_no_evidence_turns: {summary['late_no_evidence_turns']}")
    print(f"new_evidence_mentions: {summary['new_evidence_mentions']}")
    print(f"repeated_evidence_mentions: {summary['repeated_evidence_mentions']}")
    print(f"stopped_by_policy_records: {summary['stopped_by_policy_records']}")
    print(f"stopped_by_policy_rate: {summary['stopped_by_policy_rate']:.4f}")
    print(f"mean_stop_turn: {summary['mean_stop_turn']:.4f}")
    print(f"stop_turn_counts: {summary['stop_turn_counts']}")


def print_examples(records: list[dict[str, Any]], max_examples: int) -> None:
    for record in records[:max_examples]:
        print("=" * 80)
        print(
            f"id: {record.get('id')} reward_sum: {record.get('reward_sum')} "
            f"coverage: {record.get('unique_evidence_coverage')}"
        )
        for turn in record.get("turns", []):
            print(
                f"turn {turn.get('turn')} reward={turn.get('reward')} "
                f"evidence={turn.get('evidence_indices')}"
            )
            print(f"Q: {turn.get('question')}")
            print(f"A: {turn.get('answer')}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize rollout JSONL metrics")
    parser.add_argument("path", type=Path)
    parser.add_argument("--examples", type=int, default=0, help="Print the first N rollout examples")
    args = parser.parse_args()

    print(f"loading rollout file: {args.path}", flush=True)
    records = load_jsonl(args.path)
    print(f"loaded {len(records)} rollout records", flush=True)
    print_summary(summarize_rollout_records(records))
    if args.examples:
        print_examples(records, max_examples=args.examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
