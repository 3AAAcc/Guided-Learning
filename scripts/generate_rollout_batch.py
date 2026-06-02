#!/usr/bin/env python3
"""Generate checkpointed rollout batches for serial PPO/RFT training."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

try:
    from scripts.oracle_client import load_api_config
    from scripts.pipeline_utils import load_jsonl
    from scripts.rollout_qwen_episode import MockPolicy, QwenPolicy, make_api_oracle, rollout_episode
    from scripts.local_model_oracle import LocalModelOracle
except ModuleNotFoundError:
    from oracle_client import load_api_config
    from pipeline_utils import load_jsonl
    from rollout_qwen_episode import MockPolicy, QwenPolicy, make_api_oracle, rollout_episode
    from local_model_oracle import LocalModelOracle


def make_output_path(output_dir: Path, iteration: int) -> Path:
    return output_dir / f"iter_{iteration:03d}.jsonl"


def load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for record in load_jsonl(path):
        record_id = record.get("id")
        if isinstance(record_id, str):
            ids.add(record_id)
    return ids


def write_checkpointed_trajectory(path: Path, trajectory: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(trajectory, ensure_ascii=False) + "\n")


def parse_max_memory_json(value: str | None) -> dict[int | str, str] | None:
    if value is None or not str(value).strip():
        return None
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("max memory JSON must be an object")
    max_memory: dict[int | str, str] = {}
    for key, memory_value in parsed.items():
        normalized_key: int | str
        if isinstance(key, str) and key.isdigit():
            normalized_key = int(key)
        else:
            normalized_key = str(key)
        max_memory[normalized_key] = str(memory_value)
    return max_memory



def set_generation_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

def build_policy(args: argparse.Namespace):
    if args.policy == "mock":
        return MockPolicy()
    if args.policy == "qwen":
        return QwenPolicy.from_pretrained(
            args.model_path,
            device_map=args.device_map,
            max_new_tokens=args.policy_max_new_tokens,
            temperature=args.policy_temperature,
            top_p=args.policy_top_p,
        )
    raise ValueError(f"unsupported policy: {args.policy}")


def build_oracle(args: argparse.Namespace):
    if args.oracle == "echo":
        def oracle_fn(env: dict[str, Any], question: str, history: list[dict[str, str]]) -> dict[str, Any]:
            items = env.get("evidence_items", [])
            if not items:
                return {"answer": "", "evidence_indices": []}
            item = items[len(history) % len(items)]
            return {"answer": str(item.get("text", "")), "evidence_indices": [item.get("index", -1)]}
        return oracle_fn
    if args.oracle == "api":
        return make_api_oracle(load_api_config(args.api_config), retries=args.retries)
    if args.oracle == "local-model":
        local_oracle = LocalModelOracle.from_pretrained(
            args.oracle_model_path,
            device_map=args.oracle_device_map,
            max_new_tokens=args.oracle_max_new_tokens,
            temperature=args.oracle_temperature,
            top_p=args.oracle_top_p,
            max_memory=parse_max_memory_json(args.oracle_max_memory_json),
        )
        def oracle_fn(env: dict[str, Any], question: str, history: list[dict[str, str]]) -> dict[str, Any]:
            return local_oracle.answer_question(env, question=question, history=history)
        return oracle_fn
    raise ValueError(f"unsupported oracle: {args.oracle}")


def generate_rollout_batch(args: argparse.Namespace) -> Path:
    set_generation_seed(getattr(args, "seed", None))
    records = load_jsonl(args.input)
    if args.limit is not None:
        records = records[: args.limit]
    output = make_output_path(args.output_dir, args.iteration)
    seen_ids = load_existing_ids(output) if args.resume else set()
    policy = build_policy(args)
    oracle_fn = build_oracle(args)

    total = len(records)
    for position, env in enumerate(records, start=1):
        record_id = env.get("id")
        if record_id in seen_ids:
            print(f"skipping {record_id} ({position}/{total})", flush=True)
            continue
        print(f"rolling out {record_id} ({position}/{total})", flush=True)
        trajectory = rollout_episode(
            env,
            policy=policy,
            oracle_fn=oracle_fn,
            max_turns=args.max_turns,
            reward_mode=args.reward_mode,
            policy_state_mode=args.policy_state_mode,
            reward_evidence_scope=args.reward_evidence_scope,
            allow_stop=args.allow_stop,
            min_stop_turn=args.min_stop_turn,
        )
        trajectory["iteration"] = args.iteration
        trajectory["generation_seed"] = getattr(args, "seed", None)
        trajectory["policy_checkpoint"] = str(args.model_path) if args.policy == "qwen" else args.policy
        trajectory["oracle_checkpoint"] = str(args.oracle_model_path) if args.oracle == "local-model" else args.oracle
        write_checkpointed_trajectory(output, trajectory)
        print(f"wrote {record_id} reward_sum={trajectory.get('reward_sum')} to {output}", flush=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate checkpointed rollout batch JSONL")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/rollouts"))
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--policy", choices=["mock", "qwen"], default="mock")
    parser.add_argument("--model-path", type=Path, default=Path("models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--oracle", choices=["echo", "api", "local-model"], default="echo")
    parser.add_argument("--api-config", type=Path, default=Path("config/api_config.json"))
    parser.add_argument("--oracle-model-path", type=Path, default=Path("models/Qwen2.5-72B-Instruct"))
    parser.add_argument("--oracle-device-map", default="auto")
    parser.add_argument(
        "--oracle-max-memory-json",
        help="JSON object passed to transformers max_memory for local-model oracle, for example: '{\"0\": \"120GiB\", \"1\": \"120GiB\", \"2\": \"0GiB\"}'.",
    )
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--reward-mode", choices=["binary", "shaped", "shaped-v2"], default="binary")
    parser.add_argument("--reward-evidence-scope", choices=["all", "profile"], default="all")
    parser.add_argument("--policy-state-mode", choices=["none", "covered-evidence", "covered-evidence-v2", "covered-evidence-v3", "covered-evidence-v4", "covered-evidence-v4b"], default="none")
    parser.add_argument("--allow-stop", action="store_true")
    parser.add_argument("--min-stop-turn", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--policy-max-new-tokens", type=int, default=96)
    parser.add_argument("--policy-temperature", type=float, default=0.7)
    parser.add_argument("--policy-top-p", type=float, default=0.9)
    parser.add_argument("--oracle-max-new-tokens", type=int, default=192)
    parser.add_argument("--oracle-temperature", type=float, default=0.0)
    parser.add_argument("--oracle-top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, help="Seed Python/Torch generation for reproducible rollout sampling")
    args = parser.parse_args()

    output = generate_rollout_batch(args)
    print(f"rollout batch written to {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
