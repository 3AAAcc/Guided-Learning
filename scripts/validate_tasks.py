#!/usr/bin/env python3
"""Validate the first-stage education DOLOMITES-style task dataset."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = {
    "id",
    "task_type",
    "domain",
    "difficulty",
    "o",
    "i",
    "p",
    "s",
    "profile_fields",
    "output_requirements",
    "metadata",
}

EXPECTED_TASK_COUNTS = {
    "skill_learning": 200,
    "exam_preparation": 100,
    "project_based": 100,
    "diagnosis_remediation": 100,
}

EXPECTED_SPLIT_COUNTS = {
    "train": 400,
    "dev": 50,
    "test": 50,
}

DIFFICULTIES = {"beginner", "intermediate", "advanced"}
ID_PATTERN = re.compile(r"^edu_\d{6}$")
DOMAIN_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                raise ValueError(f"line {line_number}: blank lines are not allowed")
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"line {line_number}: record must be a JSON object")
            records.append(value)
    return records


def _require_non_empty_string(record: dict[str, Any], field: str, errors: list[str]) -> None:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{record.get('id', '<missing id>')}: `{field}` must be a non-empty string")


def _validate_record(record: dict[str, Any], index: int) -> list[str]:
    errors: list[str] = []
    missing = REQUIRED_FIELDS - set(record)
    if missing:
        errors.append(f"record {index}: missing fields {sorted(missing)}")
        return errors

    for field in ["id", "task_type", "domain", "difficulty", "o", "i", "p", "s"]:
        _require_non_empty_string(record, field, errors)

    record_id = record.get("id")
    if isinstance(record_id, str) and not ID_PATTERN.match(record_id):
        errors.append(f"{record_id}: id must match edu_000001 format")

    task_type = record.get("task_type")
    if task_type not in EXPECTED_TASK_COUNTS:
        errors.append(f"{record_id}: unknown task_type {task_type!r}")

    difficulty = record.get("difficulty")
    if difficulty not in DIFFICULTIES:
        errors.append(f"{record_id}: unknown difficulty {difficulty!r}")

    domain = record.get("domain")
    if isinstance(domain, str) and not DOMAIN_PATTERN.match(domain):
        errors.append(f"{record_id}: domain must be an English snake_case slug")

    profile_fields = record.get("profile_fields")
    if not isinstance(profile_fields, dict):
        errors.append(f"{record_id}: profile_fields must be an object")
    else:
        non_empty_profile_values = [
            value for value in profile_fields.values() if isinstance(value, str) and value.strip()
        ]
        if len(non_empty_profile_values) < 5:
            errors.append(f"{record_id}: profile_fields must contain at least five non-empty values")
        p_text = record.get("p", "")
        for key, value in profile_fields.items():
            if isinstance(value, str) and value.strip() and value not in p_text:
                errors.append(f"{record_id}: profile_fields.{key} is not reflected in p")

    output_requirements = record.get("output_requirements")
    if not isinstance(output_requirements, list):
        errors.append(f"{record_id}: output_requirements must be a list")
    else:
        valid_requirements = [item for item in output_requirements if isinstance(item, str) and item.strip()]
        if len(valid_requirements) < 5:
            errors.append(f"{record_id}: output_requirements must contain at least five non-empty items")
        s_text = record.get("s", "")
        for item in valid_requirements:
            if item in s_text:
                continue
            short_item = (
                item.replace("包含", "")
                .replace("给出", "")
                .replace("设置", "")
                .replace("明确", "")
                .replace("安排", "")
                .replace("设计", "")
                .replace("说明", "")
                .replace("输出应", "")
                .replace("输出需要", "")
                .strip()
            )
            if short_item and short_item not in s_text:
                errors.append(f"{record_id}: output requirement {item!r} is not reflected in s")

    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        errors.append(f"{record_id}: metadata must be an object")
    else:
        if metadata.get("language") != "zh":
            errors.append(f"{record_id}: metadata.language must be zh")
        if metadata.get("source") != "synthetic":
            errors.append(f"{record_id}: metadata.source must be synthetic")
        if metadata.get("split") not in EXPECTED_SPLIT_COUNTS:
            errors.append(f"{record_id}: metadata.split must be train, dev, or test")

    i_text = record.get("i", "")
    if isinstance(profile_fields, dict):
        leaked_values = [
            value
            for value in profile_fields.values()
            if isinstance(value, str) and len(value) >= 6 and value in i_text
        ]
        if len(leaked_values) >= 2:
            errors.append(f"{record_id}: i appears to leak multiple hidden profile fields")

    if isinstance(output_requirements, list):
        leaked_requirements = [
            value
            for value in output_requirements
            if isinstance(value, str) and len(value) >= 6 and value in i_text
        ]
        if len(leaked_requirements) >= 2:
            errors.append(f"{record_id}: i appears to leak multiple output requirements")

    return errors


def validate_records(records: list[dict[str, Any]], strict_counts: bool = True) -> list[str]:
    errors: list[str] = []
    ids: list[str] = []

    for index, record in enumerate(records, start=1):
        ids.append(str(record.get("id", "")))
        errors.extend(_validate_record(record, index))

    duplicates = [record_id for record_id, count in Counter(ids).items() if count > 1]
    if duplicates:
        errors.append(f"duplicate ids: {duplicates[:10]}")

    if strict_counts:
        if len(records) != 500:
            errors.append(f"expected 500 records, found {len(records)}")

        task_counts = Counter(record.get("task_type") for record in records)
        for task_type, expected in EXPECTED_TASK_COUNTS.items():
            actual = task_counts.get(task_type, 0)
            if actual != expected:
                errors.append(f"expected {expected} records for {task_type}, found {actual}")

        split_counts = Counter(
            record.get("metadata", {}).get("split")
            for record in records
            if isinstance(record.get("metadata"), dict)
        )
        for split, expected in EXPECTED_SPLIT_COUNTS.items():
            actual = split_counts.get(split, 0)
            if actual != expected:
                errors.append(f"expected {expected} records for split {split}, found {actual}")

        repeated_inputs = [
            text for text, count in Counter(record.get("i") for record in records).items() if count > 1
        ]
        if repeated_inputs:
            errors.append(f"duplicate user inputs found: {repeated_inputs[:5]}")

        unique_domains = {record.get("domain") for record in records}
        if len(unique_domains) < 12:
            errors.append(f"expected at least 12 unique domains, found {len(unique_domains)}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate data/tasks.jsonl")
    parser.add_argument("path", type=Path, help="Path to JSONL dataset")
    parser.add_argument("--no-strict-counts", action="store_true", help="Skip 500-record distribution checks")
    args = parser.parse_args()

    try:
        records = load_jsonl(args.path)
        errors = validate_records(records, strict_counts=not args.no_strict_counts)
    except Exception as exc:
        print(f"validation failed: {exc}", file=sys.stderr)
        return 1

    if errors:
        print("validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print(f"validation passed: {len(records)} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
