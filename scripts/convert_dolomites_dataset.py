#!/usr/bin/env python3
"""Convert DOLOMITES tasks/examples into local proactive-evaluation environments."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl, write_jsonl
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl, write_jsonl


TASK_ID_KEYS = ("task_id", "id", "taskId", "task")
OBJECTIVE_KEYS = ("task_objective", "objective", "o", "goal", "instruction")
PROCEDURE_KEYS = ("task_procedure", "procedure", "p", "domain_expertise", "background")
OUTPUT_SPEC_KEYS = ("output_specification", "output_spec", "task_output", "s", "specification", "rubric")
INPUT_KEYS = ("example_input", "input", "input_section", "task_input", "i", "user_input", "prompt", "query")
EXAMPLE_ID_KEYS = ("example_id", "id", "instance_id", "uid")


def first_string(record: dict[str, Any], keys: tuple[str, ...], default: str = "") -> str:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, int):
            return str(value)
    return default


def normalize_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", value.strip())
    return cleaned.strip("_") or "unknown"


def task_id_for(record: dict[str, Any]) -> str:
    return first_string(record, TASK_ID_KEYS, default="")


def example_id_for(record: dict[str, Any], position: int) -> str:
    value = first_string(record, EXAMPLE_ID_KEYS, default="")
    return value or f"example_{position:06d}"


def split_text_evidence(text: str, min_chars: int = 8) -> list[str]:
    pieces = re.split(r"(?:\n+|(?<=[。！？.!?])\s+)", str(text).strip())
    chunks: list[str] = []
    for piece in pieces:
        normalized = re.sub(r"\s+", " ", piece).strip(" \t\r\n-•")
        if len(normalized) >= min_chars:
            chunks.append(normalized)
    return chunks


def extract_checklist_items(output_specification: str) -> list[str]:
    text = str(output_specification).strip()
    if not text:
        return []
    text = re.sub(r"^[^:：]{0,80}[:：]\s*", "", text)
    bullet_items = [item.strip(" ;；。.") for item in re.split(r"\s+\*\s+", " " + text) if item.strip(" ;；。.")]
    if len(bullet_items) >= 2:
        return bullet_items
    numbered = re.split(r"(?:^|[;；\n])\s*(?:\d+[\.)、]|[-•])\s*", text)
    items = [item.strip(" ;；。.") for item in numbered if item.strip(" ;；。.")]
    if len(items) >= 2:
        return items
    semicolon_items = [item.strip(" ;；。.") for item in re.split(r"[;；\n]+", text) if item.strip(" ;；。.")]
    if len(semicolon_items) >= 2:
        return semicolon_items
    return [text]


def build_dolomites_environment_records(
    tasks: list[dict[str, Any]],
    examples: list[dict[str, Any]],
    split: str = "test",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    task_by_id = {task_id_for(task): task for task in tasks if task_id_for(task)}
    records: list[dict[str, Any]] = []
    for position, example in enumerate(examples, start=1):
        nested_task = example.get("task") if isinstance(example.get("task"), dict) else {}
        example_task_id = task_id_for(example) or task_id_for(nested_task)
        task = nested_task or task_by_id.get(example_task_id, {})
        objective = first_string(example, OBJECTIVE_KEYS) or first_string(task, OBJECTIVE_KEYS)
        user_input = first_string(example, INPUT_KEYS)
        procedure = first_string(example, PROCEDURE_KEYS) or first_string(task, PROCEDURE_KEYS)
        output_spec = first_string(example, OUTPUT_SPEC_KEYS) or first_string(task, OUTPUT_SPEC_KEYS)
        domain = first_string(example, ("domain",), default=first_string(task, ("domain",), default="dolomites"))
        example_id = normalize_id(example_id_for(example, position))

        evidence_items: list[dict[str, Any]] = []
        for chunk in split_text_evidence(procedure):
            evidence_items.append(
                {
                    "kind": "dolomites_procedure",
                    "key": f"procedure_{len(evidence_items)}",
                    "label": "任务流程/领域知识",
                    "text": chunk,
                    "index": len(evidence_items),
                }
            )
        for item in extract_checklist_items(output_spec):
            evidence_items.append(
                {
                    "kind": "output_requirement",
                    "key": f"requirement_{len(evidence_items)}",
                    "label": "输出要求",
                    "text": item,
                    "index": len(evidence_items),
                }
            )

        records.append(
            {
                "id": f"dolomites_{example_id}",
                "task_type": "dolomites_external",
                "domain": domain or "dolomites",
                "difficulty": "unknown",
                "split": split,
                "visible": {"objective": objective, "user_input": user_input},
                "hidden": {"profile": procedure, "output_spec": output_spec},
                "evidence_items": evidence_items,
                "turn_budget": 5,
                "metadata": {
                    "source": "dolomites",
                    "task_id": example_task_id,
                    "example_position": position,
                },
            }
        )
        if limit is not None and len(records) >= limit:
            break
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert DOLOMITES JSONL tasks/examples into local rollout environments")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    records = build_dolomites_environment_records(load_jsonl(args.tasks), load_jsonl(args.examples), split=args.split, limit=args.limit)
    write_jsonl(args.output, records)
    print(f"wrote {len(records)} DOLOMITES environments to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
