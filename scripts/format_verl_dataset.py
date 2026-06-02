#!/usr/bin/env python3
"""Format rollout trajectories into per-turn PPO rows for verl experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl


SYSTEM_PROMPT = "你是主动信息收集助手，只提出一个澄清问题。"
DATA_SOURCE = "guided_learning_pig"
ABILITY = "proactive_information_gathering"


def _as_float_reward(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def build_verl_rows(rollouts: list[dict[str, Any]], max_turns: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rollout in rollouts:
        turns = rollout.get("turns", [])
        if max_turns is not None:
            turns = turns[:max_turns]
        for turn in turns:
            prompt = str(turn.get("prompt", "")).strip()
            question = str(turn.get("question", "")).strip()
            if not prompt or not question:
                continue
            reward = _as_float_reward(turn.get("reward", 0))
            rows.append(
                {
                    "data_source": DATA_SOURCE,
                    "ability": ABILITY,
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "response": question,
                    "reward_score": reward,
                    "reward_model": {"style": "precomputed", "ground_truth": reward},
                    "extra_info": {
                        "id": rollout.get("id"),
                        "split": rollout.get("split"),
                        "iteration": rollout.get("iteration"),
                        "turn": turn.get("turn"),
                        "answer": str(turn.get("answer", "")).strip(),
                        "binary_reward": turn.get("binary_reward", turn.get("reward", 0)),
                        "evidence_indices": turn.get("evidence_indices", []),
                        "new_evidence_indices": turn.get("new_evidence_indices", []),
                        "repeated_evidence_indices": turn.get("repeated_evidence_indices", []),
                        "covered_evidence_indices": turn.get("covered_evidence_indices", []),
                        "reward_sum": rollout.get("reward_sum"),
                        "policy_checkpoint": rollout.get("policy_checkpoint"),
                        "oracle_checkpoint": rollout.get("oracle_checkpoint"),
                    },
                }
            )
    return rows


def write_jsonl_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_parquet_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def print_progress(rollouts: list[dict[str, Any]]) -> None:
    total = len(rollouts)
    for index, rollout in enumerate(rollouts, start=1):
        print(
            f"formatting {rollout.get('id')} ({index}/{total}) "
            f"turns={len(rollout.get('turns', []))} reward_sum={rollout.get('reward_sum')}",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Format rollout JSONL into per-turn verl-style PPO rows")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-records", type=int)
    parser.add_argument("--max-turns", type=int)
    args = parser.parse_args()

    print(f"loading rollout file: {args.input}", flush=True)
    rollouts = load_jsonl(args.input)
    if args.limit_records is not None:
        rollouts = rollouts[: args.limit_records]
    print(f"loaded rollout records: {len(rollouts)}", flush=True)
    print_progress(rollouts)

    rows = build_verl_rows(rollouts, max_turns=args.max_turns)
    if args.output.suffix == ".parquet":
        write_parquet_rows(args.output, rows)
    else:
        write_jsonl_rows(args.output, rows)

    reward_sum = sum(row["reward_score"] for row in rows)
    mean_reward = reward_sum / len(rows) if rows else 0.0
    print(f"wrote rows: {len(rows)}", flush=True)
    print(f"mean_reward_per_turn: {mean_reward:.4f}", flush=True)
    print(f"output: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
