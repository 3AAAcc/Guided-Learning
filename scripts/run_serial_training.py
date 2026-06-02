#!/usr/bin/env python3
"""Run serial rollout -> format -> precomputed PPO update iterations."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def rollout_file_for_iteration(rollout_dir: Path, iteration: int) -> Path:
    return rollout_dir / f"iter_{iteration:03d}.jsonl"


def verl_file_for_iteration(verl_dir: Path, iteration: int) -> Path:
    return verl_dir / f"iter_{iteration:03d}_train.parquet"


def checkpoint_for_iteration(checkpoint_root: Path, iteration: int) -> Path:
    return checkpoint_root / f"iter_{iteration:03d}"


def model_path_for_iteration(checkpoint_root: Path, initial_model_path: Path, iteration: int) -> Path:
    if iteration == 0:
        return initial_model_path
    return checkpoint_for_iteration(checkpoint_root, iteration)


def _append_optional(command: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def build_iteration_commands(
    *,
    iteration: int,
    input_path: Path,
    rollout_dir: Path,
    verl_dir: Path,
    checkpoint_root: Path,
    initial_model_path: Path,
    oracle_model_path: Path,
    limit: int | None,
    max_turns: int,
    reward_mode: str,
    policy_state_mode: str,
    reward_evidence_scope: str,
    allow_stop: bool,
    min_stop_turn: int,
    train_batch_size: int,
    train_epochs: int,
    learning_rate: float,
    clip_range: float,
    kl_coef: float,
    train_advantage_mode: str,
    train_min_reward_score: float | None,
    train_max_reward_score: float | None,
    device: str,
    torch_dtype: str,
    gradient_checkpointing: bool,
    resume: bool,
    current_model_path: Path | None = None,
) -> list[list[str]]:
    current_model = current_model_path or model_path_for_iteration(checkpoint_root, initial_model_path, iteration)
    next_checkpoint = checkpoint_for_iteration(checkpoint_root, iteration + 1)
    rollout_path = rollout_file_for_iteration(rollout_dir, iteration)
    verl_path = verl_file_for_iteration(verl_dir, iteration)

    rollout_cmd = [
        sys.executable,
        "scripts/generate_rollout_batch.py",
        "--input",
        str(input_path),
        "--output-dir",
        str(rollout_dir),
        "--iteration",
        str(iteration),
        "--policy",
        "qwen",
        "--model-path",
        str(current_model),
        "--oracle",
        "local-model",
        "--oracle-model-path",
        str(oracle_model_path),
        "--max-turns",
        str(max_turns),
        "--reward-mode",
        reward_mode,
        "--reward-evidence-scope",
        reward_evidence_scope,
        "--policy-state-mode",
        policy_state_mode,
    ]
    _append_optional(rollout_cmd, "--limit", limit)
    if allow_stop:
        rollout_cmd.append("--allow-stop")
        rollout_cmd.extend(["--min-stop-turn", str(min_stop_turn)])
    if resume:
        rollout_cmd.append("--resume")

    summarize_cmd = [sys.executable, "scripts/summarize_rollouts.py", str(rollout_path), "--examples", "1"]

    format_cmd = [
        sys.executable,
        "scripts/format_verl_dataset.py",
        "--input",
        str(rollout_path),
        "--output",
        str(verl_path),
    ]

    train_cmd = [
        sys.executable,
        "scripts/train_precomputed_ppo.py",
        "--input",
        str(verl_path),
        "--model-path",
        str(current_model),
        "--output-dir",
        str(next_checkpoint),
        "--batch-size",
        str(train_batch_size),
        "--epochs",
        str(train_epochs),
        "--learning-rate",
        str(learning_rate),
        "--clip-range",
        str(clip_range),
        "--kl-coef",
        str(kl_coef),
        "--advantage-mode",
        train_advantage_mode,
        "--device",
        device,
        "--torch-dtype",
        torch_dtype,
    ]
    _append_optional(train_cmd, "--min-reward-score", train_min_reward_score)
    _append_optional(train_cmd, "--max-reward-score", train_max_reward_score)
    if gradient_checkpointing:
        train_cmd.append("--gradient-checkpointing")

    return [rollout_cmd, summarize_cmd, format_cmd, train_cmd]


def run_command(stage: str, command: list[str], dry_run: bool = False) -> None:
    print("=" * 80, flush=True)
    print(f"stage: {stage}", flush=True)
    print("command: " + " ".join(command), flush=True)
    if dry_run:
        return
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run serial proactive information gathering training iterations")
    parser.add_argument("--input", type=Path, default=Path("data/ppo_train.jsonl"))
    parser.add_argument("--rollout-dir", type=Path, default=Path("data/rollouts"))
    parser.add_argument("--verl-dir", type=Path, default=Path("data/verl"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints/pig_qwen7b_serial"))
    parser.add_argument("--initial-model-path", type=Path, default=Path("models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--oracle-model-path", type=Path, default=Path("models/Qwen2.5-72B-Instruct"))
    parser.add_argument("--start-iteration", type=int, default=0)
    parser.add_argument(
        "--start-model-path",
        type=Path,
        help="Optional model checkpoint to use only for the first requested iteration. Useful when branching from an existing checkpoint root.",
    )
    parser.add_argument("--num-iterations", type=int, required=True)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--reward-mode", choices=["binary", "shaped", "shaped-v2"], default="binary")
    parser.add_argument("--reward-evidence-scope", choices=["all", "profile"], default="all")
    parser.add_argument("--policy-state-mode", choices=["none", "covered-evidence", "covered-evidence-v2", "covered-evidence-v3", "covered-evidence-v4", "covered-evidence-v4b"], default="none")
    parser.add_argument("--allow-stop", action="store_true")
    parser.add_argument("--min-stop-turn", type=int, default=5)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--train-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument(
        "--train-advantage-mode",
        choices=["normalized", "centered", "raw"],
        default="normalized",
        help="Advantage transform passed to train_precomputed_ppo.py.",
    )
    parser.add_argument("--train-min-reward-score", type=float, help="Drop lower-reward rows in train_precomputed_ppo.py")
    parser.add_argument("--train-max-reward-score", type=float, help="Drop higher-reward rows in train_precomputed_ppo.py")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print("serial training configuration", flush=True)
    print(f"start_iteration={args.start_iteration} num_iterations={args.num_iterations}", flush=True)
    print(f"initial_model_path={args.initial_model_path}", flush=True)
    if args.start_model_path is not None:
        print(f"start_model_path={args.start_model_path}", flush=True)
    print(f"checkpoint_root={args.checkpoint_root}", flush=True)
    print(f"rollout_dir={args.rollout_dir} verl_dir={args.verl_dir}", flush=True)

    for iteration in range(args.start_iteration, args.start_iteration + args.num_iterations):
        print("#" * 80, flush=True)
        current_model_override = args.start_model_path if iteration == args.start_iteration else None
        current_model = current_model_override or model_path_for_iteration(
            args.checkpoint_root, args.initial_model_path, iteration
        )
        print(f"iteration {iteration}: model={current_model}", flush=True)
        commands = build_iteration_commands(
            iteration=iteration,
            input_path=args.input,
            rollout_dir=args.rollout_dir,
            verl_dir=args.verl_dir,
            checkpoint_root=args.checkpoint_root,
            initial_model_path=args.initial_model_path,
            oracle_model_path=args.oracle_model_path,
            limit=args.limit,
            max_turns=args.max_turns,
            reward_mode=args.reward_mode,
            policy_state_mode=args.policy_state_mode,
            reward_evidence_scope=args.reward_evidence_scope,
            allow_stop=args.allow_stop,
            min_stop_turn=args.min_stop_turn,
            train_batch_size=args.train_batch_size,
            train_epochs=args.train_epochs,
            learning_rate=args.learning_rate,
            clip_range=args.clip_range,
            kl_coef=args.kl_coef,
            train_advantage_mode=args.train_advantage_mode,
            train_min_reward_score=args.train_min_reward_score,
            train_max_reward_score=args.train_max_reward_score,
            device=args.device,
            torch_dtype=args.torch_dtype,
            gradient_checkpointing=args.gradient_checkpointing,
            resume=args.resume,
            current_model_path=current_model_override,
        )
        for stage, command in zip(["rollout", "summarize", "format", "ppo_update"], commands):
            run_command(stage, command, dry_run=args.dry_run)
        print(f"iteration {iteration} complete; next checkpoint={checkpoint_for_iteration(args.checkpoint_root, iteration + 1)}", flush=True)

    print("serial training complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
