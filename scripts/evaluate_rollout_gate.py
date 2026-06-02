#!/usr/bin/env python3
"""Evaluate one or more dev rollout runs against a baseline gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl
    from scripts.summarize_rollouts import summarize_rollout_records
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl
    from summarize_rollouts import summarize_rollout_records


GATE_RULES: dict[str, str] = {
    "mean_binary_reward_per_turn": ">=",
    "repeat_only_turns": "<=",
    "late_repeat_only_turns": "<=",
    "no_evidence_turns": "<=",
    "late_no_evidence_turns": "<=",
    "mean_output_evidence_coverage": ">=",
}


def aggregate_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    if not summaries:
        raise ValueError("at least one summary is required")
    keys = sorted({key for summary in summaries for key, value in summary.items() if isinstance(value, (int, float))})
    aggregate: dict[str, Any] = {"runs": len(summaries)}
    for key in keys:
        values = [float(summary[key]) for summary in summaries if isinstance(summary.get(key), (int, float))]
        if values:
            aggregate[key] = sum(values) / len(values)
    return aggregate


def evaluate_gate(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    for metric, direction in GATE_RULES.items():
        candidate_value = float(candidate.get(metric, 0.0))
        baseline_value = float(baseline.get(metric, 0.0))
        if direction == ">=":
            passed = candidate_value >= baseline_value
        elif direction == "<=":
            passed = candidate_value <= baseline_value
        else:
            raise ValueError(f"unsupported gate direction: {direction}")
        checks[metric] = {
            "candidate": candidate_value,
            "baseline": baseline_value,
            "direction": direction,
            "passed": passed,
        }
        if not passed:
            failed.append(metric)
    return {
        "passed": not failed,
        "failed_checks": failed,
        "checks": checks,
        "candidate": candidate,
        "baseline": baseline,
    }


def summarize_paths(paths: list[Path]) -> list[dict[str, Any]]:
    return [summarize_rollout_records(load_jsonl(path)) for path in paths]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate candidate rollout files against a baseline rollout gate")
    parser.add_argument("--candidate", type=Path, action="append", required=True, help="Candidate dev rollout JSONL; repeat for multi-run averaging")
    parser.add_argument("--baseline", type=Path, action="append", required=True, help="Baseline dev rollout JSONL; repeat to average baseline runs")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()

    candidate = aggregate_summaries(summarize_paths(args.candidate))
    baseline = aggregate_summaries(summarize_paths(args.baseline))
    report = evaluate_gate(candidate, baseline)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
