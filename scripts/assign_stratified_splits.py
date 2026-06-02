#!/usr/bin/env python3
"""Assign deterministic stratified train/dev/test splits for task records."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl, write_jsonl
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl, write_jsonl

SPLIT_STRATEGY = "stratified_v1"
DEFAULT_SEED = 20260527
SPLIT_ORDER = ["train", "dev", "test"]
TASK_SPLIT_TARGETS = {
    "skill_learning": {"train": 160, "dev": 20, "test": 20},
    "exam_preparation": {"train": 80, "dev": 10, "test": 10},
    "project_based": {"train": 80, "dev": 10, "test": 10},
    "diagnosis_remediation": {"train": 80, "dev": 10, "test": 10},
}

DOMAIN_BUCKETS = {
    "math_science": {
        "mathematics",
        "applied_mathematics",
        "geometry",
        "statistics",
        "physics",
        "chemistry",
        "biology",
        "science",
        "science_experiment",
    },
    "programming_data": {
        "programming",
        "web_development",
        "data_science",
        "data_analysis",
        "python_data_analysis",
        "go_concurrency",
    },
    "language_writing": {
        "language_learning",
        "writing",
        "english_writing",
        "english_speaking",
        "english_grammar",
        "business_writing",
        "essay_writing",
        "chinese_writing",
    },
    "arts_music_design": {
        "art",
        "art_drawing",
        "art_history",
        "visual_arts",
        "music",
        "music_practice",
        "music_theory",
        "design",
        "photography",
        "calligraphy",
    },
    "humanities_social": {
        "history",
        "literature",
        "chinese_literature",
        "psychology",
        "career_development",
        "study_skills",
    },
    "life_practical": {
        "cooking",
        "fitness",
        "nutrition",
        "personal_finance",
        "digital_marketing",
        "public_speaking",
        "business",
    },
}


def domain_bucket_for(domain: str) -> str:
    normalized = str(domain).strip().lower().replace(" ", "_")
    if any(token in normalized for token in ["exam", "certification", "specialty", "licensing", "ncre"]):
        return "exam_certification"
    for bucket, domains in DOMAIN_BUCKETS.items():
        if normalized in domains:
            return bucket
    return "other"



def _stable_seed(seed: int, *parts: str) -> int:
    payload = "::".join([str(seed), *parts]).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


def stratum_key(record: dict[str, Any]) -> str:
    return f"{domain_bucket_for(str(record.get('domain', '')))}::{record.get('difficulty', '')}"


def _validate_targets(records: list[dict[str, Any]], task_split_targets: dict[str, dict[str, int]]) -> None:
    actual = Counter(record.get("task_type") for record in records)
    for task_type, split_targets in task_split_targets.items():
        expected_total = sum(split_targets.values())
        if actual.get(task_type, 0) != expected_total:
            raise ValueError(
                f"task_type {task_type} expected {expected_total} records, found {actual.get(task_type, 0)}"
            )


def _choose_split(assigned: dict[str, int], targets: dict[str, int]) -> str:
    best_split = None
    best_score = None
    for split in SPLIT_ORDER:
        remaining = targets[split] - assigned.get(split, 0)
        if remaining <= 0:
            continue
        score = remaining / targets[split]
        if best_score is None or score > best_score:
            best_score = score
            best_split = split
    if best_split is None:
        raise ValueError("no split has remaining capacity")
    return best_split


def _assign_task_records(records: list[dict[str, Any]], targets: dict[str, int], seed: int, task_type: str) -> dict[str, str]:
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        strata[stratum_key(record)].append(record)

    ordered_strata = sorted(strata.items(), key=lambda item: (-len(item[1]), item[0]))
    assigned_counts = {split: 0 for split in SPLIT_ORDER}
    split_by_id: dict[str, str] = {}

    for key, items in ordered_strata:
        shuffled = sorted(items, key=lambda record: record["id"])
        random.Random(_stable_seed(seed, task_type, key)).shuffle(shuffled)
        for record in shuffled:
            split = _choose_split(assigned_counts, targets)
            split_by_id[record["id"]] = split
            assigned_counts[split] += 1

    if assigned_counts != targets:
        raise ValueError(f"failed to assign exact targets for {task_type}: {assigned_counts} != {targets}")
    return split_by_id


def assign_stratified_splits(
    records: list[dict[str, Any]],
    seed: int = DEFAULT_SEED,
    task_split_targets: dict[str, dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    targets_by_task = task_split_targets or TASK_SPLIT_TARGETS
    _validate_targets(records, targets_by_task)

    records_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_task[str(record.get("task_type", ""))].append(record)

    split_by_id: dict[str, str] = {}
    for task_type in sorted(targets_by_task):
        split_by_id.update(_assign_task_records(records_by_task[task_type], targets_by_task[task_type], seed, task_type))

    output: list[dict[str, Any]] = []
    for record in records:
        copied = copy.deepcopy(record)
        metadata = copied.setdefault("metadata", {})
        legacy_split = metadata.get("split")
        metadata["legacy_split"] = legacy_split
        metadata["split"] = split_by_id[copied["id"]]
        metadata["split_strategy"] = SPLIT_STRATEGY
        metadata["split_seed"] = seed
        metadata["domain_bucket"] = domain_bucket_for(str(copied.get("domain", "")))
        output.append(copied)
    return output



def parse_task_targets(value: str | None) -> dict[str, dict[str, int]] | None:
    if value is None:
        return None
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("task target JSON must be an object")
    targets: dict[str, dict[str, int]] = {}
    for task_type, split_targets in parsed.items():
        if not isinstance(split_targets, dict):
            raise ValueError(f"targets for {task_type} must be an object")
        targets[str(task_type)] = {str(split): int(count) for split, count in split_targets.items()}
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assign deterministic stratified splits to task JSONL records")
    parser.add_argument("--input", type=Path, default=Path("data/tasks.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--task-target-json", help="Override task split targets for tests or custom splits")
    args = parser.parse_args(argv)

    records = load_jsonl(args.input)
    output = assign_stratified_splits(
        records,
        seed=args.seed,
        task_split_targets=parse_task_targets(args.task_target_json),
    )
    write_jsonl(args.output, output)
    print(f"wrote stratified records: {len(output)}", flush=True)
    print(f"output: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
