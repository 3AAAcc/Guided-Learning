#!/usr/bin/env python3
"""Prepare RL environment records from first-stage task records."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

try:
    from scripts.output_preferences import derive_askable_output_preferences
    from scripts.pipeline_utils import load_jsonl, write_jsonl
except ModuleNotFoundError:
    from output_preferences import derive_askable_output_preferences
    from pipeline_utils import load_jsonl, write_jsonl


PROFILE_SPLIT_PATTERN = re.compile(r"[；;，,、]")
OUTPUT_EVIDENCE_MODES = {"requirements", "askable", "both", "none"}


def split_profile_value(value: str) -> list[str]:
    parts = [part.strip() for part in PROFILE_SPLIT_PATTERN.split(value) if part.strip()]
    return parts or [value.strip()]


def iter_profile_evidence_items(key: str, value: str, profile_granularity: str) -> list[dict[str, Any]]:
    if profile_granularity == "field":
        return [{"kind": "profile_field", "key": key, "text": value.strip()}]
    if profile_granularity == "subslot":
        return [
            {"kind": "profile_field", "key": key, "parent_key": key, "subslot_index": index, "text": part}
            for index, part in enumerate(split_profile_value(value))
        ]
    raise ValueError(f"unsupported profile_granularity: {profile_granularity}")


def build_environment(
    task: dict[str, Any],
    profile_granularity: str = "field",
    output_evidence_mode: str = "requirements",
) -> dict[str, Any]:
    if output_evidence_mode not in OUTPUT_EVIDENCE_MODES:
        raise ValueError(f"unsupported output_evidence_mode: {output_evidence_mode}")
    evidence_items: list[dict[str, Any]] = []
    profile_fields = task.get("profile_fields", {})
    if isinstance(profile_fields, dict):
        for key, value in profile_fields.items():
            if isinstance(value, str) and value.strip():
                for item in iter_profile_evidence_items(key, value, profile_granularity):
                    item = dict(item)
                    item["index"] = len(evidence_items)
                    evidence_items.append(item)

    if output_evidence_mode in {"requirements", "both"}:
        output_requirements = task.get("output_requirements", [])
        if isinstance(output_requirements, list):
            for offset, value in enumerate(output_requirements):
                if isinstance(value, str) and value.strip():
                    evidence_items.append(
                        {
                            "index": len(evidence_items),
                            "kind": "output_requirement",
                            "key": f"requirement_{offset}",
                            "text": value.strip(),
                        }
                    )

    if output_evidence_mode in {"askable", "both"}:
        for preference in derive_askable_output_preferences(task):
            evidence_items.append(
                {
                    "index": len(evidence_items),
                    "kind": "askable_output_preference",
                    "key": preference["key"],
                    "text": preference["text"],
                }
            )

    metadata = task.get("metadata", {})
    split = metadata.get("split") if isinstance(metadata, dict) else None
    return {
        "id": task["id"],
        "task_type": task["task_type"],
        "domain": task["domain"],
        "difficulty": task["difficulty"],
        "split": split,
        "visible": {
            "objective": task["o"],
            "user_input": task["i"],
        },
        "hidden": {
            "profile": task["p"],
            "output_spec": task["s"],
        },
        "evidence_items": evidence_items,
    }


def build_environments(
    tasks: list[dict[str, Any]],
    split: str | None = None,
    limit: int | None = None,
    profile_granularity: str = "field",
    output_evidence_mode: str = "requirements",
) -> list[dict[str, Any]]:
    environments: list[dict[str, Any]] = []
    for task in tasks:
        metadata = task.get("metadata", {})
        task_split = metadata.get("split") if isinstance(metadata, dict) else None
        if split and task_split != split:
            continue
        environments.append(
            build_environment(
                task,
                profile_granularity=profile_granularity,
                output_evidence_mode=output_evidence_mode,
            )
        )
        if limit is not None and len(environments) >= limit:
            break
    return environments


def main() -> int:
    parser = argparse.ArgumentParser(description="Build RL environment JSONL records")
    parser.add_argument("--input", type=Path, default=Path("data/tasks.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/rl_environments.jsonl"))
    parser.add_argument("--split", choices=["train", "dev", "test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--profile-granularity", choices=["field", "subslot"], default="field")
    parser.add_argument("--output-evidence-mode", choices=sorted(OUTPUT_EVIDENCE_MODES), default="requirements")
    args = parser.parse_args()

    tasks = load_jsonl(args.input)
    write_jsonl(
        args.output,
        build_environments(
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
