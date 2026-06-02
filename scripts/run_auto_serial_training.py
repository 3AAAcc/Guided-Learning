#!/usr/bin/env python3
"""Run automatic rollout -> update -> dev-eval iterations with patience early stop."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl
    from scripts.summarize_rollouts import summarize_rollout_records
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl
    from summarize_rollouts import summarize_rollout_records


HIGHER_IS_BETTER_METRICS = {
    "mean_binary_reward_per_turn",
    "mean_reward_sum",
    "mean_reward_per_turn",
    "mean_binary_reward_sum",
    "mean_coverage",
    "mean_profile_evidence_coverage",
    "mean_output_evidence_coverage",
}


def checkpoint_for_iteration(checkpoint_root: Path, iteration: int) -> Path:
    return checkpoint_root / f"iter_{iteration:03d}"


def rollout_file_for_iteration(rollout_dir: Path, iteration: int) -> Path:
    return rollout_dir / f"iter_{iteration:03d}.jsonl"


def verl_file_for_iteration(verl_dir: Path, iteration: int) -> Path:
    return verl_dir / f"iter_{iteration:03d}.jsonl"


def summary_file_for_iteration(summary_dir: Path, split: str, iteration: int) -> Path:
    return summary_dir / f"{split}_iter_{iteration:03d}.summary.json"


def model_path_for_iteration(checkpoint_root: Path, initial_model_path: Path, iteration: int) -> Path:
    if iteration == 0:
        return initial_model_path
    return checkpoint_for_iteration(checkpoint_root, iteration)


def is_metric_improved(candidate: float, best: float | None, metric: str, min_delta: float) -> bool:
    if best is None:
        return True
    if metric in HIGHER_IS_BETTER_METRICS:
        return candidate > best + min_delta
    return candidate < best - min_delta


def build_rollout_command(
    *,
    input_path: Path,
    output_dir: Path,
    iteration: int,
    model_path: Path,
    oracle_model_path: Path,
    max_turns: int,
    reward_mode: str,
    reward_evidence_scope: str,
    policy_state_mode: str,
    seed: int | None,
    limit: int | None,
    resume: bool,
    policy_temperature: float,
    policy_top_p: float,
    oracle_temperature: float,
    oracle_top_p: float,
    oracle_max_memory_json: str | None,
) -> list[str]:
    command = [
        sys.executable,
        "scripts/generate_rollout_batch.py",
        "--input",
        str(input_path),
        "--output-dir",
        str(output_dir),
        "--iteration",
        str(iteration),
        "--policy",
        "qwen",
        "--model-path",
        str(model_path),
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
        "--policy-temperature",
        str(policy_temperature),
        "--policy-top-p",
        str(policy_top_p),
        "--oracle-temperature",
        str(oracle_temperature),
        "--oracle-top-p",
        str(oracle_top_p),
    ]
    if seed is not None:
        command.extend(["--seed", str(seed)])
    if limit is not None:
        command.extend(["--limit", str(limit)])
    if oracle_max_memory_json:
        command.extend(["--oracle-max-memory-json", oracle_max_memory_json])
    if resume:
        command.append("--resume")
    return command


def build_format_command(rollout_path: Path, verl_path: Path) -> list[str]:
    return [
        sys.executable,
        "scripts/format_verl_dataset.py",
        "--input",
        str(rollout_path),
        "--output",
        str(verl_path),
    ]


def build_train_command(
    *,
    verl_path: Path,
    model_path: Path,
    output_dir: Path,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    clip_range: float,
    kl_coef: float,
    advantage_mode: str,
    device: str,
    torch_dtype: str,
    gradient_checkpointing: bool,
    shuffle_seed: int | None,
    limit_rows: int | None,
    min_reward_score: float | None,
    max_reward_score: float | None,
    require_clean_new_evidence: bool,
    max_new_evidence_count: int | None,
) -> list[str]:
    command = [
        sys.executable,
        "scripts/train_precomputed_ppo.py",
        "--input",
        str(verl_path),
        "--model-path",
        str(model_path),
        "--output-dir",
        str(output_dir),
        "--batch-size",
        str(batch_size),
        "--epochs",
        str(epochs),
        "--learning-rate",
        str(learning_rate),
        "--clip-range",
        str(clip_range),
        "--kl-coef",
        str(kl_coef),
        "--advantage-mode",
        advantage_mode,
        "--device",
        device,
        "--torch-dtype",
        torch_dtype,
    ]
    if gradient_checkpointing:
        command.append("--gradient-checkpointing")
    if shuffle_seed is not None:
        command.extend(["--shuffle-seed", str(shuffle_seed)])
    if limit_rows is not None:
        command.extend(["--limit-rows", str(limit_rows)])
    if min_reward_score is not None:
        command.extend(["--min-reward-score", str(min_reward_score)])
    if max_reward_score is not None:
        command.extend(["--max-reward-score", str(max_reward_score)])
    if require_clean_new_evidence:
        command.append("--require-clean-new-evidence")
    if max_new_evidence_count is not None:
        command.extend(["--max-new-evidence-count", str(max_new_evidence_count)])
    return command


def summarize_to_file(rollout_path: Path, output_path: Path) -> dict[str, Any]:
    summary = summarize_rollout_records(load_jsonl(rollout_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def run_command(stage: str, command: list[str], dry_run: bool) -> None:
    print("=" * 80, flush=True)
    print(f"stage: {stage}", flush=True)
    print("command: " + " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_auto_training(args: argparse.Namespace) -> dict[str, Any]:
    train_rollout_dir = args.work_dir / "train_rollouts"
    dev_rollout_dir = args.work_dir / "dev_rollouts"
    verl_dir = args.work_dir / "verl"
    summary_dir = args.work_dir / "summaries"
    metrics_path = args.work_dir / "metrics.jsonl"

    args.work_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.work_dir / "config.json"
    config_path.write_text(json.dumps(vars(args), ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    best_metric: float | None = None
    best_iteration = -1
    best_checkpoint = args.initial_model_path
    no_improve_count = 0

    baseline_dev_model = args.initial_model_path
    baseline_dev_iteration = 0
    baseline_dev_cmd = build_rollout_command(
        input_path=args.dev_input,
        output_dir=dev_rollout_dir,
        iteration=baseline_dev_iteration,
        model_path=baseline_dev_model,
        oracle_model_path=args.oracle_model_path,
        max_turns=args.max_turns,
        reward_mode=args.reward_mode,
        reward_evidence_scope=args.reward_evidence_scope,
        policy_state_mode=args.policy_state_mode,
        seed=args.seed_base,
        limit=args.dev_limit,
        resume=args.resume,
        policy_temperature=args.policy_temperature,
        policy_top_p=args.policy_top_p,
        oracle_temperature=args.oracle_temperature,
        oracle_top_p=args.oracle_top_p,
        oracle_max_memory_json=args.oracle_max_memory_json,
    )
    run_command("baseline_dev_rollout", baseline_dev_cmd, dry_run=args.dry_run)
    if not args.dry_run:
        baseline_dev_path = rollout_file_for_iteration(dev_rollout_dir, baseline_dev_iteration)
        baseline_summary = summarize_to_file(baseline_dev_path, summary_file_for_iteration(summary_dir, "dev", baseline_dev_iteration))
        best_metric = float(baseline_summary.get(args.early_stop_metric, 0.0))
        append_jsonl(metrics_path, {
            "kind": "baseline_dev",
            "iteration": baseline_dev_iteration,
            "checkpoint": str(baseline_dev_model),
            "summary": baseline_summary,
            "early_stop_metric": args.early_stop_metric,
            "metric_value": best_metric,
            "best_metric": best_metric,
            "best_iteration": best_iteration,
            "no_improve_count": no_improve_count,
        })
        print(f"baseline dev {args.early_stop_metric}={best_metric:.6f}", flush=True)

    completed_iterations = 0
    stopped_reason = "max_iterations"
    for iteration in range(args.max_iterations):
        current_model = model_path_for_iteration(args.checkpoint_root, args.initial_model_path, iteration)
        next_checkpoint = checkpoint_for_iteration(args.checkpoint_root, iteration + 1)
        train_rollout_path = rollout_file_for_iteration(train_rollout_dir, iteration)
        verl_path = verl_file_for_iteration(verl_dir, iteration)
        dev_iteration = iteration + 1
        dev_rollout_path = rollout_file_for_iteration(dev_rollout_dir, dev_iteration)

        train_seed = args.seed_base + iteration + 1 if args.seed_base is not None else None
        dev_seed = args.seed_base + 1000 + iteration + 1 if args.seed_base is not None else None
        shuffle_seed = args.seed_base + 2000 + iteration + 1 if args.seed_base is not None else None

        run_command(
            "train_rollout",
            build_rollout_command(
                input_path=args.train_input,
                output_dir=train_rollout_dir,
                iteration=iteration,
                model_path=current_model,
                oracle_model_path=args.oracle_model_path,
                max_turns=args.max_turns,
                reward_mode=args.reward_mode,
                reward_evidence_scope=args.reward_evidence_scope,
                policy_state_mode=args.policy_state_mode,
                seed=train_seed,
                limit=args.train_limit,
                resume=args.resume,
                policy_temperature=args.policy_temperature,
                policy_top_p=args.policy_top_p,
                oracle_temperature=args.oracle_temperature,
                oracle_top_p=args.oracle_top_p,
                oracle_max_memory_json=args.oracle_max_memory_json,
            ),
            dry_run=args.dry_run,
        )
        if not args.dry_run:
            train_summary = summarize_to_file(train_rollout_path, summary_file_for_iteration(summary_dir, "train", iteration))
            print(f"train iter={iteration} mean_reward_sum={train_summary.get('mean_reward_sum'):.6f}", flush=True)

        run_command("format_train_rows", build_format_command(train_rollout_path, verl_path), dry_run=args.dry_run)
        run_command(
            "ppo_update",
            build_train_command(
                verl_path=verl_path,
                model_path=current_model,
                output_dir=next_checkpoint,
                batch_size=args.train_batch_size,
                epochs=args.train_epochs,
                learning_rate=args.learning_rate,
                clip_range=args.clip_range,
                kl_coef=args.kl_coef,
                advantage_mode=args.train_advantage_mode,
                device=args.device,
                torch_dtype=args.torch_dtype,
                gradient_checkpointing=args.gradient_checkpointing,
                shuffle_seed=shuffle_seed,
                limit_rows=args.limit_rows,
                min_reward_score=args.train_min_reward_score,
                max_reward_score=args.train_max_reward_score,
                require_clean_new_evidence=args.train_require_clean_new_evidence,
                max_new_evidence_count=args.train_max_new_evidence_count,
            ),
            dry_run=args.dry_run,
        )

        run_command(
            "dev_rollout",
            build_rollout_command(
                input_path=args.dev_input,
                output_dir=dev_rollout_dir,
                iteration=dev_iteration,
                model_path=next_checkpoint,
                oracle_model_path=args.oracle_model_path,
                max_turns=args.max_turns,
                reward_mode=args.reward_mode,
                reward_evidence_scope=args.reward_evidence_scope,
                policy_state_mode=args.policy_state_mode,
                seed=dev_seed,
                limit=args.dev_limit,
                resume=args.resume,
                policy_temperature=args.policy_temperature,
                policy_top_p=args.policy_top_p,
                oracle_temperature=args.oracle_temperature,
                oracle_top_p=args.oracle_top_p,
                oracle_max_memory_json=args.oracle_max_memory_json,
            ),
            dry_run=args.dry_run,
        )

        completed_iterations += 1
        if args.dry_run:
            continue

        dev_summary = summarize_to_file(dev_rollout_path, summary_file_for_iteration(summary_dir, "dev", dev_iteration))
        metric_value = float(dev_summary.get(args.early_stop_metric, 0.0))
        improved = is_metric_improved(metric_value, best_metric, args.early_stop_metric, args.min_delta)
        if improved:
            best_metric = metric_value
            best_iteration = dev_iteration
            best_checkpoint = next_checkpoint
            no_improve_count = 0
        else:
            no_improve_count += 1

        record = {
            "kind": "iteration",
            "iteration": iteration,
            "checkpoint": str(next_checkpoint),
            "train_rollout": str(train_rollout_path),
            "dev_rollout": str(dev_rollout_path),
            "train_summary_path": str(summary_file_for_iteration(summary_dir, "train", iteration)),
            "dev_summary_path": str(summary_file_for_iteration(summary_dir, "dev", dev_iteration)),
            "early_stop_metric": args.early_stop_metric,
            "metric_value": metric_value,
            "improved": improved,
            "best_metric": best_metric,
            "best_iteration": best_iteration,
            "best_checkpoint": str(best_checkpoint),
            "no_improve_count": no_improve_count,
            "train_summary": train_summary,
            "dev_summary": dev_summary,
        }
        append_jsonl(metrics_path, record)
        print(
            f"dev iter={dev_iteration} {args.early_stop_metric}={metric_value:.6f} "
            f"best={best_metric:.6f} no_improve={no_improve_count}/{args.patience}",
            flush=True,
        )
        if no_improve_count >= args.patience:
            stopped_reason = "patience_exhausted"
            print(f"early stop: no dev improvement for {no_improve_count} iterations", flush=True)
            break

    final = {
        "completed_iterations": completed_iterations,
        "stopped_reason": stopped_reason,
        "best_metric": best_metric,
        "best_iteration": best_iteration,
        "best_checkpoint": str(best_checkpoint),
        "metrics_path": str(metrics_path),
        "work_dir": str(args.work_dir),
    }
    if not args.dry_run:
        (args.work_dir / "final_summary.json").write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)
    return final


def main() -> int:
    parser = argparse.ArgumentParser(description="Run automatic on-policy-style serial PPO/RFT experiment with dev patience early stop")
    parser.add_argument("--train-input", type=Path, required=True)
    parser.add_argument("--dev-input", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--initial-model-path", type=Path, default=Path("models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--oracle-model-path", type=Path, default=Path("models/Qwen2.5-72B-Instruct"))
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--early-stop-metric", default="mean_binary_reward_per_turn")
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--dev-limit", type=int)
    parser.add_argument("--limit-rows", type=int)
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--reward-mode", choices=["binary", "shaped", "shaped-v2"], default="shaped")
    parser.add_argument("--reward-evidence-scope", choices=["all", "profile"], default="all")
    parser.add_argument("--policy-state-mode", choices=["none", "covered-evidence", "covered-evidence-v2", "covered-evidence-v3", "covered-evidence-v4", "covered-evidence-v4b"], default="covered-evidence-v4b")
    parser.add_argument("--policy-temperature", type=float, default=0.7)
    parser.add_argument("--policy-top-p", type=float, default=0.9)
    parser.add_argument("--oracle-temperature", type=float, default=0.0)
    parser.add_argument("--oracle-top-p", type=float, default=0.9)
    parser.add_argument("--oracle-max-memory-json")
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--train-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-9)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--train-advantage-mode", choices=["normalized", "centered", "raw"], default="centered")
    parser.add_argument("--train-min-reward-score", type=float)
    parser.add_argument("--train-max-reward-score", type=float)
    parser.add_argument("--train-require-clean-new-evidence", action="store_true")
    parser.add_argument("--train-max-new-evidence-count", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--seed-base", type=int, default=20260602)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.max_iterations <= 0:
        raise ValueError("--max-iterations must be positive")
    if args.patience <= 0:
        raise ValueError("--patience must be positive")
    run_auto_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
