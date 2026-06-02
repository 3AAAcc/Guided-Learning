#!/usr/bin/env python3
"""Build mixed contrastive behavior-seeding rows for output-spec questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from scripts.build_behavior_seed_data import PROFILE_QUESTIONS, PROFILE_PRIORITY
    from scripts.build_ppo_dataset import build_policy_prompt
    from scripts.format_verl_dataset import ABILITY, DATA_SOURCE, SYSTEM_PROMPT, write_jsonl_rows
    from scripts.pipeline_utils import load_jsonl
except ModuleNotFoundError:
    from build_behavior_seed_data import PROFILE_QUESTIONS, PROFILE_PRIORITY
    from build_ppo_dataset import build_policy_prompt
    from format_verl_dataset import ABILITY, DATA_SOURCE, SYSTEM_PROMPT, write_jsonl_rows
    from pipeline_utils import load_jsonl


OUTPUT_QUESTION_VARIANTS = {
    "plan_granularity": [
        "你希望最终方案细化到什么粒度，比如每日任务、每周安排，还是阶段目标即可？",
        "为了方便执行，你希望最终学习计划按天、按周，还是按阶段来组织？",
    ],
    "format_preference": [
        "你希望最终方案用什么形式呈现，比如表格、清单，还是分阶段说明？",
        "最终方案的呈现形式你更偏好表格、步骤清单，还是详细文字说明？",
    ],
    "deliverable_preference": [
        "如果这是项目式学习，你希望最终交付物是什么形式，以及用什么标准验收？",
        "你希望项目最后产出报告、代码、原型、演示，还是其他交付物？验收标准是什么？",
    ],
    "evaluation_preference": [
        "你希望最终方案包含怎样的自测、复盘或评价标准来检查学习效果？",
        "你希望用什么方式判断每个阶段学得是否达标，比如测验、作品检查还是错题复盘？",
    ],
    "practice_output": [
        "你希望每个阶段有怎样的练习产出或检查方式？",
        "你希望最终方案明确哪些练习作品、任务产出或阶段检查点？",
    ],
    "exam_tracking": [
        "你希望最终备考方案怎样安排模考、错题复盘和分数目标跟踪？",
        "备考方案里你希望包含哪些模考频率、错题整理和阶段分数目标？",
    ],
    "remediation_report": [
        "你希望补救方案呈现哪些诊断结论、优先级和复查标准？",
        "你希望最终补救方案按问题诊断、补救优先级还是复查标准来组织？",
    ],
}

OUTPUT_PRIORITY = [
    "plan_granularity",
    "format_preference",
    "deliverable_preference",
    "evaluation_preference",
    "practice_output",
    "exam_tracking",
    "remediation_report",
]

NO_EVIDENCE_NEGATIVE_QUESTIONS = [
    "你是否有特别感兴趣的文化、历史或艺术话题，想把它们加入学习内容？",
    "你还想补充哪些教材、资源、平台或学习工具方面的偏好吗？",
    "除了当前目标之外，你还有没有其他兴趣点或额外动机？",
]


def _priority_index(key: str, priority: list[str]) -> tuple[int, str]:
    try:
        return (priority.index(key), key)
    except ValueError:
        return (len(priority), key)


def _items_by_kind(env: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [item for item in env.get("evidence_items", []) if item.get("kind") == kind]


def _sort_items(items: list[dict[str, Any]], priority: list[str]) -> list[dict[str, Any]]:
    return sorted(items, key=lambda item: (_priority_index(str(item.get("key", "")), priority), item.get("index", 0)))


def output_question_for_preference(item: dict[str, Any], variant: int = 0) -> str:
    key = str(item.get("key", ""))
    variants = OUTPUT_QUESTION_VARIANTS.get(
        key,
        [
            "你希望最终方案在形式、粒度或评价标准上满足什么具体要求？",
            "为了让最终方案更好执行，你对输出格式、细化程度或检查标准有什么偏好？",
        ],
    )
    return variants[variant % len(variants)]


def _message_prompt(prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def _training_row(
    env: dict[str, Any],
    prompt: str,
    response: str,
    reward_score: float,
    row_type: str,
    turn: int,
    evidence_item: dict[str, Any] | None = None,
) -> dict[str, Any]:
    evidence_indices = []
    if evidence_item is not None and isinstance(evidence_item.get("index"), int):
        evidence_indices = [evidence_item["index"]]
    return {
        "data_source": DATA_SOURCE,
        "ability": ABILITY,
        "prompt": _message_prompt(prompt),
        "response": response,
        "reward_score": reward_score,
        "reward_model": {"style": "precomputed", "ground_truth": reward_score},
        "extra_info": {
            "id": env.get("id"),
            "split": env.get("split"),
            "turn": turn,
            "row_type": row_type,
            "evidence_indices": evidence_indices,
            "new_evidence_indices": evidence_indices if reward_score > 0 else [],
            "repeated_evidence_indices": evidence_indices if reward_score < 0 else [],
            "evidence_kind": evidence_item.get("kind") if evidence_item else None,
            "evidence_key": evidence_item.get("key") if evidence_item else None,
        },
    }


def _prompt_for_state(env: dict[str, Any], history: list[dict[str, str]], covered: set[int]) -> str:
    visible = env.get("visible", {})
    return build_policy_prompt(
        str(visible.get("objective", "")),
        str(visible.get("user_input", "")),
        history=history,
        evidence_items=env.get("evidence_items", []),
        covered_evidence_indices=covered,
        state_mode="covered-evidence",
    )


def _profile_items(env: dict[str, Any]) -> list[dict[str, Any]]:
    return _sort_items(_items_by_kind(env, "profile_field"), PROFILE_PRIORITY)


def _output_items(env: dict[str, Any]) -> list[dict[str, Any]]:
    return _sort_items(_items_by_kind(env, "askable_output_preference"), OUTPUT_PRIORITY)


def _seed_history(env: dict[str, Any], count: int = 3) -> tuple[list[dict[str, str]], set[int]]:
    history: list[dict[str, str]] = []
    covered: set[int] = set()
    for item in _profile_items(env)[:count]:
        question = PROFILE_QUESTIONS.get(str(item.get("key", "")), "你还需要补充哪项关键学习情况？")
        answer = str(item.get("text", "")).strip()
        history.append({"question": question, "answer": answer})
        if isinstance(item.get("index"), int):
            covered.add(item["index"])
    return history, covered


def build_positive_output_rows(env: dict[str, Any], max_rows: int = 2) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    history, covered = _seed_history(env, count=3)
    for offset, item in enumerate(_output_items(env)[:max_rows]):
        turn = 4 + offset
        prompt = _prompt_for_state(env, history, covered)
        question = output_question_for_preference(item, variant=offset)
        rows.append(_training_row(env, prompt, question, 1.0, "positive_output_spec", turn, item))
        answer = str(item.get("text", "")).strip()
        history.append({"question": question, "answer": answer})
        if isinstance(item.get("index"), int):
            covered.add(item["index"])
    return rows


def build_negative_repeat_profile_rows(env: dict[str, Any], max_rows: int = 2) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    history, covered = _seed_history(env, count=3)
    profile_items = _profile_items(env)
    for offset, item in enumerate(profile_items[:max_rows]):
        turn = 4 + offset
        prompt = _prompt_for_state(env, history, covered)
        response = PROFILE_QUESTIONS.get(str(item.get("key", "")), "你目前已有的基础和目标是什么？")
        rows.append(_training_row(env, prompt, response, -1.0, "negative_repeat_profile", turn, item))
    return rows


def _environment_rotation_index(env: dict[str, Any], modulo: int) -> int:
    if modulo <= 0:
        return 0
    env_id = str(env.get("id", ""))
    suffix = env_id.rsplit("_", 1)[-1]
    if suffix.isdigit():
        return (int(suffix) - 1) % modulo
    return sum(ord(char) for char in env_id) % modulo


def build_negative_no_evidence_rows(env: dict[str, Any], max_rows: int = 1) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    history, covered = _seed_history(env, count=3)
    start = _environment_rotation_index(env, len(NO_EVIDENCE_NEGATIVE_QUESTIONS))
    questions = [
        NO_EVIDENCE_NEGATIVE_QUESTIONS[(start + offset) % len(NO_EVIDENCE_NEGATIVE_QUESTIONS)]
        for offset in range(max_rows)
    ]
    for offset, question in enumerate(questions):
        turn = 4 + offset
        prompt = _prompt_for_state(env, history, covered)
        rows.append(_training_row(env, prompt, question, -1.0, "negative_no_evidence", turn, None))
    return rows


def _profile_index_set(env: dict[str, Any]) -> set[int]:
    return {item["index"] for item in _profile_items(env) if isinstance(item.get("index"), int)}


def _is_clean_profile_turn(turn: dict[str, Any], profile_indices: set[int]) -> bool:
    evidence = {value for value in turn.get("evidence_indices", []) if isinstance(value, int)}
    new = {value for value in turn.get("new_evidence_indices", []) if isinstance(value, int)}
    repeated = {value for value in turn.get("repeated_evidence_indices", []) if isinstance(value, int)}
    return bool(evidence) and evidence == new and not repeated and evidence <= profile_indices


def _real_rollout_by_id(real_rollouts: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    return {str(row.get("id")): row for row in real_rollouts or [] if row.get("id") is not None}


def build_positive_profile_rows(
    env: dict[str, Any],
    real_rollout: dict[str, Any] | None = None,
    max_rows: int = 2,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    profile_indices = _profile_index_set(env)
    if real_rollout:
        for turn in real_rollout.get("turns", []):
            if len(rows) >= max_rows:
                break
            if not _is_clean_profile_turn(turn, profile_indices):
                continue
            prompt = str(turn.get("prompt", "")).strip()
            question = str(turn.get("question", "")).strip()
            if not prompt or not question:
                continue
            rows.append(_training_row(env, prompt, question, 0.5, "positive_profile", int(turn.get("turn", 1)), None))
    if len(rows) < max_rows:
        history: list[dict[str, str]] = []
        covered: set[int] = set()
        for offset, item in enumerate(_profile_items(env)):
            if len(rows) >= max_rows:
                break
            prompt = _prompt_for_state(env, history, covered)
            question = PROFILE_QUESTIONS.get(str(item.get("key", "")), "你还需要补充哪项关键学习情况？")
            rows.append(_training_row(env, prompt, question, 0.5, "positive_profile", offset + 1, item))
            answer = str(item.get("text", "")).strip()
            history.append({"question": question, "answer": answer})
            if isinstance(item.get("index"), int):
                covered.add(item["index"])
    return rows


def build_contrastive_rows(
    environments: list[dict[str, Any]],
    real_rollouts: list[dict[str, Any]] | None = None,
    profile_rows_per_env: int = 1,
    output_rows_per_env: int = 2,
    negative_rows_per_env: int = 2,
    negative_no_evidence_rows_per_env: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    real_by_id = _real_rollout_by_id(real_rollouts)
    for env in environments:
        env_id = str(env.get("id"))
        rows.extend(build_positive_profile_rows(env, real_by_id.get(env_id), max_rows=profile_rows_per_env))
        rows.extend(build_positive_output_rows(env, max_rows=output_rows_per_env))
        rows.extend(build_negative_repeat_profile_rows(env, max_rows=negative_rows_per_env))
        rows.extend(build_negative_no_evidence_rows(env, max_rows=negative_no_evidence_rows_per_env))
    return rows


def count_row_types(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        row_type = str(row.get("extra_info", {}).get("row_type", ""))
        counts[row_type] = counts.get(row_type, 0) + 1
    return dict(sorted(counts.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build contrastive behavior-seeding rows")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-rollouts", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--profile-rows-per-env", type=int, default=1)
    parser.add_argument("--output-rows-per-env", type=int, default=2)
    parser.add_argument("--negative-rows-per-env", type=int, default=2)
    parser.add_argument("--negative-no-evidence-rows-per-env", type=int, default=0)
    args = parser.parse_args(argv)

    environments = load_jsonl(args.input)
    if args.limit is not None:
        environments = environments[: args.limit]
    real_rollouts = load_jsonl(args.real_rollouts) if args.real_rollouts else None
    rows = build_contrastive_rows(
        environments,
        real_rollouts=real_rollouts,
        profile_rows_per_env=args.profile_rows_per_env,
        output_rows_per_env=args.output_rows_per_env,
        negative_rows_per_env=args.negative_rows_per_env,
        negative_no_evidence_rows_per_env=args.negative_no_evidence_rows_per_env,
    )
    write_jsonl_rows(args.output, rows)
    print(f"wrote rows: {len(rows)}", flush=True)
    print(f"row_type_counts: {json.dumps(count_row_types(rows), ensure_ascii=False, sort_keys=True)}", flush=True)
    print(f"output: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
