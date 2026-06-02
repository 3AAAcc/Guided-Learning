#!/usr/bin/env python3
"""Relabel rollout trajectories with a reward mode without regenerating policy/oracle turns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl
    from scripts.reward_model import EvidenceRewardState, summarize_episode_rewards
    from scripts.rollout_qwen_episode import scoped_evidence_indices
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl
    from reward_model import EvidenceRewardState, summarize_episode_rewards
    from rollout_qwen_episode import scoped_evidence_indices


def _env_by_id(envs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(env.get("id")): env for env in envs if env.get("id") is not None}


def _raw_indices_for_turn(turn: dict[str, Any]) -> list[int]:
    raw = turn.get("raw_evidence_indices", turn.get("evidence_indices", []))
    if not isinstance(raw, list):
        return []
    return sorted({value for value in raw if isinstance(value, int) and value >= 0})


def relabel_rollout_records(
    rollouts: list[dict[str, Any]],
    envs: list[dict[str, Any]],
    *,
    reward_mode: str,
    reward_evidence_scope: str = "all",
) -> list[dict[str, Any]]:
    environments = _env_by_id(envs)
    relabeled: list[dict[str, Any]] = []
    for rollout in rollouts:
        record_id = str(rollout.get("id"))
        if record_id not in environments:
            raise KeyError(f"missing environment for rollout id: {record_id}")
        env = environments[record_id]
        evidence_items = env.get("evidence_items", [])
        reward_state = EvidenceRewardState(reward_mode=reward_mode, evidence_items=evidence_items)
        new_turns: list[dict[str, Any]] = []
        for turn in rollout.get("turns", []):
            raw_evidence_indices = _raw_indices_for_turn(turn)
            evidence_indices = scoped_evidence_indices(env, raw_evidence_indices, reward_evidence_scope)
            reward_result = reward_state.score(evidence_indices)
            new_turn = dict(turn)
            new_turn["raw_evidence_indices"] = raw_evidence_indices
            new_turn.update(reward_result)
            new_turns.append(new_turn)

        if reward_evidence_scope == "profile":
            total_evidence_count = sum(1 for item in evidence_items if item.get("kind") == "profile_field")
        else:
            total_evidence_count = len(evidence_items)
        summary = summarize_episode_rewards(
            new_turns,
            total_evidence_count=total_evidence_count,
            evidence_items=evidence_items,
        )
        new_rollout = dict(rollout)
        new_rollout.update(summary)
        new_rollout["turns"] = new_turns
        new_rollout["reward_mode"] = reward_mode
        new_rollout["reward_evidence_scope"] = reward_evidence_scope
        new_rollout["covered_evidence_indices"] = new_turns[-1]["covered_evidence_indices"] if new_turns else []
        relabeled.append(new_rollout)
    return relabeled


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Relabel rollout JSONL rewards without regenerating trajectories")
    parser.add_argument("--input", type=Path, required=True, help="Input rollout JSONL")
    parser.add_argument("--env", type=Path, required=True, help="Environment JSONL with evidence_items")
    parser.add_argument("--output", type=Path, required=True, help="Output relabeled rollout JSONL")
    parser.add_argument("--reward-mode", choices=["binary", "shaped", "shaped-v2"], default="shaped-v2")
    parser.add_argument("--reward-evidence-scope", choices=["all", "profile"], default="all")
    args = parser.parse_args()

    rollouts = load_jsonl(args.input)
    envs = load_jsonl(args.env)
    records = relabel_rollout_records(
        rollouts,
        envs,
        reward_mode=args.reward_mode,
        reward_evidence_scope=args.reward_evidence_scope,
    )
    write_jsonl(args.output, records)
    print(f"loaded rollouts: {len(rollouts)}", flush=True)
    print(f"wrote relabeled rollouts: {len(records)}", flush=True)
    print(f"output: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
