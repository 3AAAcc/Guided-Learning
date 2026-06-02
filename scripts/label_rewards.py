#!/usr/bin/env python3
"""Label evidence-sentence rewards for generated clarification dialogues."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl, text_matches_evidence, write_jsonl
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl, text_matches_evidence, write_jsonl


def _find_evidence_indices(env: dict[str, Any], turn: dict[str, Any]) -> list[int]:
    indices: set[int] = set()
    for value in turn.get("source_evidence_indices", []):
        if isinstance(value, int):
            indices.add(value)

    answer = str(turn.get("answer", ""))
    for item in env.get("evidence_items", []):
        index = item.get("index")
        if isinstance(index, int) and text_matches_evidence(answer, str(item.get("text", ""))):
            indices.add(index)
    return sorted(indices)


def label_dialogue(env: dict[str, Any], dialogue: dict[str, Any]) -> dict[str, Any]:
    evidence_by_index = {
        item["index"]: item for item in env.get("evidence_items", []) if isinstance(item.get("index"), int)
    }
    labeled_turns: list[dict[str, Any]] = []
    covered_profile_fields: set[str] = set()
    covered_output_requirements: set[str] = set()

    for turn_number, turn in enumerate(dialogue.get("turns", []), start=1):
        evidence_indices = _find_evidence_indices(env, turn)
        reward = 1 if evidence_indices else 0
        for index in evidence_indices:
            item = evidence_by_index.get(index)
            if not item:
                continue
            if item.get("kind") == "profile_field":
                covered_profile_fields.add(str(item.get("key")))
            elif item.get("kind") == "output_requirement":
                covered_output_requirements.add(str(item.get("key")))
        labeled_turns.append(
            {
                **turn,
                "turn": turn_number,
                "evidence_indices": evidence_indices,
                "reward": reward,
            }
        )

    return {
        "id": env["id"],
        "split": env.get("split"),
        "turns": labeled_turns,
        "reward_sum": sum(turn["reward"] for turn in labeled_turns),
        "covered_profile_fields": sorted(covered_profile_fields),
        "covered_output_requirements": sorted(covered_output_requirements),
    }


def label_dialogues(
    environments: list[dict[str, Any]], dialogues: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    env_by_id = {env["id"]: env for env in environments}
    labeled: list[dict[str, Any]] = []
    for dialogue in dialogues:
        env = env_by_id.get(dialogue.get("id"))
        if env is None:
            raise ValueError(f"missing environment for dialogue {dialogue.get('id')}")
        labeled.append(label_dialogue(env, dialogue))
    return labeled


def main() -> int:
    parser = argparse.ArgumentParser(description="Label evidence rewards for dialogues")
    parser.add_argument("--environments", type=Path, default=Path("data/rl_environments.jsonl"))
    parser.add_argument("--dialogues", type=Path, default=Path("data/dialogues.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/rewards.jsonl"))
    args = parser.parse_args()

    environments = load_jsonl(args.environments)
    dialogues = load_jsonl(args.dialogues)
    write_jsonl(args.output, label_dialogues(environments, dialogues))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
