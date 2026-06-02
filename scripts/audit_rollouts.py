#!/usr/bin/env python3
"""Audit rollout trajectories against their PPO environment records.

This script complements summarize_rollouts.py by joining rollout records back
to the environment evidence schema. It reports metrics that cannot be computed
reliably from older rollout files alone, such as profile/output coverage and
prompt-state contradictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from scripts.build_ppo_dataset import evidence_slot_label
    from scripts.pipeline_utils import load_jsonl
except ModuleNotFoundError:
    from build_ppo_dataset import evidence_slot_label
    from pipeline_utils import load_jsonl


TURN_CATEGORIES = ("clean_new", "mixed_new_repeated", "repeat_only", "no_evidence")


def _as_int_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    return sorted({item for item in value if isinstance(item, int) and item >= 0})


def _extract_covered_labels(prompt: str) -> list[str]:
    covered_line = next((line for line in prompt.splitlines() if line.startswith("已覆盖信息槽：")), "")
    if not covered_line:
        return []
    value = covered_line.replace("已覆盖信息槽：", "", 1).strip()
    if not value or value == "无":
        return []
    return [part.strip() for part in value.split("、") if part.strip() and part.strip() != "无"]


def _extract_suggestion_text(prompt: str) -> str:
    suggestion_lines = []
    for line in prompt.splitlines():
        if "可优先考虑仍未明确的通用类别：" in line:
            suggestion_lines.append(line.strip())
    return "\n".join(suggestion_lines)


def prompt_has_covered_suggestion_overlap(prompt: str) -> bool:
    suggestion_text = _extract_suggestion_text(prompt)
    if not suggestion_text:
        return False
    return any(label in suggestion_text for label in _extract_covered_labels(prompt))


def categorize_turn(turn: dict[str, Any]) -> str:
    evidence_indices = _as_int_list(turn.get("evidence_indices", []))
    new_evidence_indices = _as_int_list(turn.get("new_evidence_indices", []))
    repeated_evidence_indices = _as_int_list(turn.get("repeated_evidence_indices", []))
    if new_evidence_indices and repeated_evidence_indices:
        return "mixed_new_repeated"
    if new_evidence_indices:
        return "clean_new"
    if repeated_evidence_indices:
        return "repeat_only"
    if not evidence_indices:
        return "no_evidence"
    return "other"


def _empty_turn_category_counts() -> dict[int, dict[str, int]]:
    return {turn: {category: 0 for category in TURN_CATEGORIES} for turn in range(1, 6)}


def _environment_index(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {record["id"]: record for record in records if isinstance(record.get("id"), str)}


def _evidence_sets(env: dict[str, Any]) -> tuple[set[int], set[int], set[int], set[int], dict[int, str]]:
    profile_indices: set[int] = set()
    output_indices: set[int] = set()
    legacy_output_indices: set[int] = set()
    askable_output_indices: set[int] = set()
    labels_by_index: dict[int, str] = {}
    for item in env.get("evidence_items", []):
        index = item.get("index")
        if not isinstance(index, int):
            continue
        labels_by_index[index] = evidence_slot_label(item)
        if item.get("kind") == "profile_field":
            profile_indices.add(index)
        elif item.get("kind") == "output_requirement":
            output_indices.add(index)
            legacy_output_indices.add(index)
        elif item.get("kind") == "askable_output_preference":
            output_indices.add(index)
            askable_output_indices.add(index)
    return profile_indices, output_indices, legacy_output_indices, askable_output_indices, labels_by_index


def audit_rollout_records(records: list[dict[str, Any]], environments: list[dict[str, Any]]) -> dict[str, Any]:
    env_by_id = _environment_index(environments)
    turn_category_counts = _empty_turn_category_counts()
    missing_environment_ids: list[str] = []
    repeated_slot_counts: dict[str, int] = {}

    total_turns = 0
    oracle_fallback_turns = 0
    prompt_state_turns = 0
    prompt_overlap_turns = 0
    late_turn_positive_turns = 0
    late_turn_negative_turns = 0
    late_repeat_only_turns = 0
    late_no_evidence_turns = 0

    profile_hits = 0
    profile_total = 0
    output_hits = 0
    output_total = 0
    legacy_output_hits = 0
    legacy_output_total = 0
    askable_output_preference_hits = 0
    askable_output_preference_total = 0

    for record in records:
        record_id = record.get("id")
        env = env_by_id.get(record_id)
        if env is None:
            if isinstance(record_id, str):
                missing_environment_ids.append(record_id)
            continue
        (
            profile_indices,
            output_indices,
            legacy_output_indices,
            askable_output_indices,
            labels_by_index,
        ) = _evidence_sets(env)
        raw_hits: set[int] = set()
        for turn in record.get("turns", []):
            total_turns += 1
            category = categorize_turn(turn)
            turn_number = turn.get("turn")
            if isinstance(turn_number, int):
                turn_category_counts.setdefault(turn_number, {item: 0 for item in TURN_CATEGORIES})
                if category in turn_category_counts[turn_number]:
                    turn_category_counts[turn_number][category] += 1
            if turn.get("oracle_fallback"):
                oracle_fallback_turns += 1
            prompt = str(turn.get("prompt", ""))
            if "已覆盖信息槽：" in prompt and "可优先考虑仍未明确的通用类别：" in prompt:
                prompt_state_turns += 1
                if prompt_has_covered_suggestion_overlap(prompt):
                    prompt_overlap_turns += 1
            for value in _as_int_list(turn.get("raw_evidence_indices", turn.get("evidence_indices", []))):
                raw_hits.add(value)
            for value in _as_int_list(turn.get("repeated_evidence_indices", [])):
                label = labels_by_index.get(value, f"evidence_{value}")
                repeated_slot_counts[label] = repeated_slot_counts.get(label, 0) + 1
            if isinstance(turn_number, int) and turn_number >= 4:
                if _as_int_list(turn.get("new_evidence_indices", [])):
                    late_turn_positive_turns += 1
                else:
                    late_turn_negative_turns += 1
                    if _as_int_list(turn.get("repeated_evidence_indices", [])):
                        late_repeat_only_turns += 1
                    elif not _as_int_list(turn.get("evidence_indices", [])):
                        late_no_evidence_turns += 1
        profile_hits += len(raw_hits & profile_indices)
        profile_total += len(profile_indices)
        output_hits += len(raw_hits & output_indices)
        output_total += len(output_indices)
        legacy_output_hits += len(raw_hits & legacy_output_indices)
        legacy_output_total += len(legacy_output_indices)
        askable_output_preference_hits += len(raw_hits & askable_output_indices)
        askable_output_preference_total += len(askable_output_indices)

    sorted_repeated_slots = dict(sorted(repeated_slot_counts.items(), key=lambda item: (-item[1], item[0])))
    return {
        "records": len(records),
        "total_turns": total_turns,
        "missing_environment_ids": sorted(missing_environment_ids),
        "oracle_fallback_turns": oracle_fallback_turns,
        "oracle_fallback_rate": oracle_fallback_turns / total_turns if total_turns else 0.0,
        "prompt_state_turns": prompt_state_turns,
        "prompt_overlap_turns": prompt_overlap_turns,
        "prompt_overlap_rate": prompt_overlap_turns / prompt_state_turns if prompt_state_turns else 0.0,
        "turn_category_counts": turn_category_counts,
        "late_turn_positive_turns": late_turn_positive_turns,
        "late_turn_negative_turns": late_turn_negative_turns,
        "late_repeat_only_turns": late_repeat_only_turns,
        "late_no_evidence_turns": late_no_evidence_turns,
        "profile_hits": profile_hits,
        "profile_total": profile_total,
        "profile_coverage": profile_hits / profile_total if profile_total else 0.0,
        "output_hits": output_hits,
        "output_total": output_total,
        "output_coverage": output_hits / output_total if output_total else 0.0,
        "legacy_output_requirement_hits": legacy_output_hits,
        "legacy_output_requirement_total": legacy_output_total,
        "legacy_output_requirement_coverage": (
            legacy_output_hits / legacy_output_total if legacy_output_total else 0.0
        ),
        "askable_output_preference_hits": askable_output_preference_hits,
        "askable_output_preference_total": askable_output_preference_total,
        "askable_output_preference_coverage": (
            askable_output_preference_hits / askable_output_preference_total
            if askable_output_preference_total
            else 0.0
        ),
        "repeated_slot_counts": sorted_repeated_slots,
    }


def print_audit(audit: dict[str, Any]) -> None:
    print("rollout audit")
    print(f"records: {audit['records']}")
    print(f"total_turns: {audit['total_turns']}")
    print(f"missing_environment_ids: {audit['missing_environment_ids']}")
    print(f"oracle_fallback_turns: {audit['oracle_fallback_turns']}")
    print(f"oracle_fallback_rate: {audit['oracle_fallback_rate']:.4f}")
    print(f"prompt_state_turns: {audit['prompt_state_turns']}")
    print(f"prompt_overlap_turns: {audit['prompt_overlap_turns']}")
    print(f"prompt_overlap_rate: {audit['prompt_overlap_rate']:.4f}")
    print(f"profile_coverage: {audit['profile_hits']}/{audit['profile_total']} = {audit['profile_coverage']:.4f}")
    print(f"output_coverage: {audit['output_hits']}/{audit['output_total']} = {audit['output_coverage']:.4f}")
    print(
        "legacy_output_requirement_coverage: "
        f"{audit['legacy_output_requirement_hits']}/{audit['legacy_output_requirement_total']} = "
        f"{audit['legacy_output_requirement_coverage']:.4f}"
    )
    print(
        "askable_output_preference_coverage: "
        f"{audit['askable_output_preference_hits']}/{audit['askable_output_preference_total']} = "
        f"{audit['askable_output_preference_coverage']:.4f}"
    )
    print("turn_category_counts:")
    for turn in sorted(audit["turn_category_counts"]):
        print(f"  turn {turn}: {audit['turn_category_counts'][turn]}")
    print(f"late_turn_positive_turns: {audit['late_turn_positive_turns']}")
    print(f"late_turn_negative_turns: {audit['late_turn_negative_turns']}")
    print(f"late_repeat_only_turns: {audit['late_repeat_only_turns']}")
    print(f"late_no_evidence_turns: {audit['late_no_evidence_turns']}")
    print("repeated_slot_counts:")
    for label, count in list(audit["repeated_slot_counts"].items())[:20]:
        print(f"  {label}: {count}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit rollout JSONL against PPO environment JSONL")
    parser.add_argument("rollout_path", type=Path)
    parser.add_argument("--env", type=Path, required=True, help="Matching PPO/environment JSONL")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    audit = audit_rollout_records(load_jsonl(args.rollout_path), load_jsonl(args.env))
    if args.json:
        print(json.dumps(audit, ensure_ascii=False, indent=2))
    else:
        print_audit(audit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
