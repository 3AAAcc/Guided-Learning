#!/usr/bin/env python3
"""CPU-only candidate filtering and reweighting for precomputed training rows."""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from scripts.compare_rollout_regressions import _as_int_list, _environment_maps
    from scripts.pipeline_utils import load_jsonl, write_jsonl
except ModuleNotFoundError:
    from compare_rollout_regressions import _as_int_list, _environment_maps
    from pipeline_utils import load_jsonl, write_jsonl


DEFAULT_RISKY_REPEATED_LABELS = ("学习偏好", "学习目标")
STRATEGIES = ("baseline", "drop_broad_mixed", "clean_only_positive", "downweight_mixed", "downweight_broad_mixed")


def _extra_info(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("extra_info", {})
    return value if isinstance(value, dict) else {}


def row_category(row: dict[str, Any]) -> str:
    extra = _extra_info(row)
    new_indices = _as_int_list(extra.get("new_evidence_indices"))
    repeated_indices = _as_int_list(extra.get("repeated_evidence_indices"))
    evidence_indices = _as_int_list(extra.get("evidence_indices"))
    if new_indices and repeated_indices:
        return "mixed"
    if new_indices:
        return "clean"
    if repeated_indices:
        return "repeat_only"
    if not evidence_indices:
        return "no_evidence"
    return "other"


def _row_repeated_labels(row: dict[str, Any], labels_by_id: dict[str, dict[int, str]]) -> list[str]:
    extra = _extra_info(row)
    record_id = extra.get("id")
    if not isinstance(record_id, str):
        return []
    labels = labels_by_id.get(record_id, {})
    return [labels.get(index, f"evidence_{index}") for index in _as_int_list(extra.get("repeated_evidence_indices"))]


def _row_new_labels_and_kinds(
    row: dict[str, Any],
    labels_by_id: dict[str, dict[int, str]],
    kinds_by_id: dict[str, dict[int, str]],
) -> list[tuple[str, str]]:
    extra = _extra_info(row)
    record_id = extra.get("id")
    if not isinstance(record_id, str):
        return []
    labels = labels_by_id.get(record_id, {})
    kinds = kinds_by_id.get(record_id, {})
    return [
        (labels.get(index, f"evidence_{index}"), kinds.get(index, "unknown"))
        for index in _as_int_list(extra.get("new_evidence_indices"))
    ]


def _is_positive(row: dict[str, Any]) -> bool:
    return float(row.get("reward_score", 0.0)) > 0


def _has_risky_repeated_label(
    row: dict[str, Any],
    labels_by_id: dict[str, dict[int, str]],
    risky_repeated_labels: set[str],
) -> bool:
    return any(label in risky_repeated_labels for label in _row_repeated_labels(row, labels_by_id))


def _set_reward(row: dict[str, Any], reward: float) -> None:
    row["reward_score"] = reward
    reward_model = row.get("reward_model")
    if isinstance(reward_model, dict):
        reward_model["ground_truth"] = reward


def build_candidate_rows(
    rows: list[dict[str, Any]],
    environments: list[dict[str, Any]],
    strategy: str,
    mixed_reward: float = 0.5,
    risky_repeated_labels: tuple[str, ...] = DEFAULT_RISKY_REPEATED_LABELS,
) -> list[dict[str, Any]]:
    if strategy not in STRATEGIES:
        raise ValueError(f"unsupported strategy: {strategy}")
    _, labels_by_id, _ = _environment_maps(environments)
    risky = set(risky_repeated_labels)
    candidate: list[dict[str, Any]] = []
    for row in rows:
        category = row_category(row)
        is_positive = _is_positive(row)
        has_risky_repeated = _has_risky_repeated_label(row, labels_by_id, risky)
        if strategy == "drop_broad_mixed" and is_positive and category == "mixed" and has_risky_repeated:
            continue
        if strategy == "clean_only_positive" and is_positive and category != "clean":
            continue
        copied = copy.deepcopy(row)
        if strategy == "downweight_mixed" and is_positive and category == "mixed":
            _set_reward(copied, mixed_reward)
        if strategy == "downweight_broad_mixed" and is_positive and category == "mixed" and has_risky_repeated:
            _set_reward(copied, mixed_reward)
        candidate.append(copied)
    return candidate



def write_candidate_rows(
    rows: list[dict[str, Any]],
    environments: list[dict[str, Any]],
    strategy: str,
    output_path: Path,
    mixed_reward: float = 0.5,
    risky_repeated_labels: tuple[str, ...] = DEFAULT_RISKY_REPEATED_LABELS,
) -> int:
    candidate_rows = build_candidate_rows(
        rows,
        environments,
        strategy=strategy,
        mixed_reward=mixed_reward,
        risky_repeated_labels=risky_repeated_labels,
    )
    write_jsonl(output_path, candidate_rows)
    return len(candidate_rows)

def _string_counter(counter: Counter) -> dict[str, int]:
    return {str(key): value for key, value in sorted(counter.items(), key=lambda item: (-item[1], str(item[0])))}


def summarize_candidate_rows(
    name: str,
    rows: list[dict[str, Any]],
    environments: list[dict[str, Any]],
    risky_repeated_labels: tuple[str, ...] = DEFAULT_RISKY_REPEATED_LABELS,
) -> dict[str, Any]:
    _, labels_by_id, kinds_by_id = _environment_maps(environments)
    risky = set(risky_repeated_labels)
    reward_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    turn_category_counts: dict[int, Counter[str]] = {}
    positive_new_labels: Counter[str] = Counter()
    positive_new_output_labels: Counter[str] = Counter()
    mixed_positive_repeated_labels: Counter[str] = Counter()
    repeat_only_labels: Counter[str] = Counter()
    risky_mixed_positive_rows = 0
    late_positive_rows = 0
    late_negative_rows = 0

    for row in rows:
        reward = float(row.get("reward_score", 0.0))
        reward_counts[f"{reward:.1f}"] += 1
        category = row_category(row)
        category_counts[category] += 1
        extra = _extra_info(row)
        turn = extra.get("turn")
        if isinstance(turn, int):
            turn_category_counts.setdefault(turn, Counter())[category] += 1
            if turn >= 4:
                if _is_positive(row):
                    late_positive_rows += 1
                else:
                    late_negative_rows += 1
        repeated_labels = _row_repeated_labels(row, labels_by_id)
        new_labels_and_kinds = _row_new_labels_and_kinds(row, labels_by_id, kinds_by_id)
        if _is_positive(row):
            for label, kind in new_labels_and_kinds:
                positive_new_labels[label] += 1
                if kind == "askable_output_preference":
                    positive_new_output_labels[label] += 1
        if _is_positive(row) and category == "mixed":
            if any(label in risky for label in repeated_labels):
                risky_mixed_positive_rows += 1
            for label in repeated_labels:
                mixed_positive_repeated_labels[label] += 1
        if not _is_positive(row) and category == "repeat_only":
            for label in repeated_labels:
                repeat_only_labels[label] += 1

    return {
        "name": name,
        "rows": len(rows),
        "reward_counts": _string_counter(reward_counts),
        "category_counts": _string_counter(category_counts),
        "turn_category_counts": {
            turn: _string_counter(counter) for turn, counter in sorted(turn_category_counts.items())
        },
        "late_positive_rows": late_positive_rows,
        "late_negative_rows": late_negative_rows,
        "positive_new_labels": _string_counter(positive_new_labels),
        "positive_new_output_labels": _string_counter(positive_new_output_labels),
        "mixed_positive_repeated_labels": _string_counter(mixed_positive_repeated_labels),
        "repeat_only_labels": _string_counter(repeat_only_labels),
        "risky_mixed_positive_rows": risky_mixed_positive_rows,
    }



def evaluate_candidate_gate(summary: dict[str, Any]) -> dict[str, Any]:
    failed_checks: list[str] = []
    if int(summary.get("rows", 0)) < 1800:
        failed_checks.append("rows_lt_1800")
    if int(summary.get("risky_mixed_positive_rows", 0)) != 0:
        failed_checks.append("risky_mixed_positive_rows_not_zero")
    if int(summary.get("late_positive_rows", 0)) < 550:
        failed_checks.append("late_positive_rows_lt_550")
    output_labels = summary.get("positive_new_output_labels", {})
    if not isinstance(output_labels, dict):
        failed_checks.append("missing_positive_new_output_labels")
    else:
        required = {
            "plan_granularity": 200,
            "evaluation_preference": 180,
            "format_preference": 100,
        }
        for label, minimum in required.items():
            if int(output_labels.get(label, 0)) < minimum:
                failed_checks.append(f"{label}_lt_{minimum}")
    return {"passed": not failed_checks, "failed_checks": failed_checks}

def build_candidate_report(
    rows: list[dict[str, Any]],
    environments: list[dict[str, Any]],
    strategies: tuple[str, ...] = STRATEGIES,
    mixed_reward: float = 0.5,
    risky_repeated_labels: tuple[str, ...] = DEFAULT_RISKY_REPEATED_LABELS,
) -> dict[str, Any]:
    candidates = {}
    for strategy in strategies:
        candidate_rows = build_candidate_rows(
            rows,
            environments,
            strategy=strategy,
            mixed_reward=mixed_reward,
            risky_repeated_labels=risky_repeated_labels,
        )
        summary = summarize_candidate_rows(
            strategy,
            candidate_rows,
            environments,
            risky_repeated_labels=risky_repeated_labels,
        )
        summary["gate"] = evaluate_candidate_gate(summary)
        candidates[strategy] = summary
    return {
        "input_rows": len(rows),
        "risky_repeated_labels": list(risky_repeated_labels),
        "mixed_reward": mixed_reward,
        "candidates": candidates,
    }


def print_candidate_report(report: dict[str, Any]) -> None:
    print("training row candidate filter report")
    print(f"input_rows: {report['input_rows']}")
    print(f"risky_repeated_labels: {report['risky_repeated_labels']}")
    print(f"mixed_reward: {report['mixed_reward']}")
    for name, summary in report["candidates"].items():
        print()
        print(f"[{name}]")
        print(f"rows: {summary['rows']}")
        print(f"reward_counts: {summary['reward_counts']}")
        print(f"category_counts: {summary['category_counts']}")
        print(f"late_positive_rows: {summary['late_positive_rows']}")
        print(f"late_negative_rows: {summary['late_negative_rows']}")
        print(f"risky_mixed_positive_rows: {summary['risky_mixed_positive_rows']}")
        print("positive_new_output_labels:")
        for label, count in list(summary["positive_new_output_labels"].items())[:12]:
            print(f"  {label}: {count}")
        print("mixed_positive_repeated_labels:")
        for label, count in list(summary["mixed_positive_repeated_labels"].items())[:12]:
            print(f"  {label}: {count}")
        print("repeat_only_labels:")
        for label, count in list(summary["repeat_only_labels"].items())[:12]:
            print(f"  {label}: {count}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CPU-only training row filtering candidates")
    parser.add_argument("--input", type=Path, required=True, help="Input training rows JSONL")
    parser.add_argument("--env", type=Path, required=True, help="Matching PPO train environment JSONL")
    parser.add_argument("--mixed-reward", type=float, default=0.5)
    parser.add_argument(
        "--risky-label",
        action="append",
        dest="risky_labels",
        help="Repeated evidence label to treat as risky in mixed positives; repeatable",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    parser.add_argument("--output-report", type=Path, help="Write report JSON")
    parser.add_argument("--write-candidates-dir", type=Path, help="Optionally write candidate JSONL rows")
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    environments = load_jsonl(args.env)
    risky_labels = tuple(args.risky_labels or DEFAULT_RISKY_REPEATED_LABELS)
    report = build_candidate_report(
        rows,
        environments,
        mixed_reward=args.mixed_reward,
        risky_repeated_labels=risky_labels,
    )

    if args.output_report:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        args.output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.write_candidates_dir:
        for strategy in STRATEGIES:
            write_candidate_rows(
                rows,
                environments,
                strategy=strategy,
                output_path=args.write_candidates_dir / f"{strategy}.jsonl",
                mixed_reward=args.mixed_reward,
                risky_repeated_labels=risky_labels,
            )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_candidate_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
