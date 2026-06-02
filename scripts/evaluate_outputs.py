#!/usr/bin/env python3
"""Evaluate final educational answers against checklist requirements."""

from __future__ import annotations

import argparse
import json
from math import ceil
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl, normalize_requirement, write_jsonl
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl, normalize_requirement, write_jsonl


CONCEPT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("phase", ("阶段性", "阶段", "分阶段", "周期", "周")),
    ("pronunciation", ("发音", "读音", "音标", "跟读")),
    ("vocabulary", ("词汇", "单词", "短语", "表达")),
    ("goal", ("目标", "成果", "达成", "掌握")),
    ("daily", ("每日", "每天", "日常", "天天")),
    ("micro_learning", ("微学习", "微任务", "短时", "碎片", "30分钟", "30min")),
    ("arrangement", ("安排", "计划", "任务", "节奏", "日程")),
    ("scenario", ("情境", "情景", "场景", "点餐", "问路", "购物", "旅行")),
    ("dialogue", ("对话", "会话", "口语", "交流")),
    ("list", ("清单", "列表", "列出", "包括", "包含")),
    ("culture", ("文化", "习俗", "礼仪", "背景")),
    ("tips", ("小贴士", "提示", "提醒", "注意事项")),
    ("parent", ("家长", "父母", "家庭", "陪伴")),
    ("guidance", ("指导", "引导", "辅导", "陪伴")),
    ("error", ("错误", "错题", "误区", "易错")),
    ("grammar", ("语法", "句型", "规则")),
    ("quick_reference", ("速查卡", "速查表", "速查", "卡片", "表格")),
    ("self_test", ("自测", "测验", "测试", "检查", "小测验")),
    ("task", ("小任务", "任务", "练习", "作业", "实践")),
    ("project", ("项目", "作品", "产出", "交付")),
    ("checkpoint", ("检查点", "进度检查", "验收", "复盘")),
    ("milestone", ("里程碑", "成就感", "阶段成果", "成就")),
    ("self_learning", ("自学", "后续", "延伸", "拓展")),
)


def _compact_text(text: str) -> str:
    return "".join(ch for ch in text.lower() if not ch.isspace() and ch not in "，。、“”‘’；：！？,.!?;:()（）[]【】{}《》<>|/\-—_*")


def _contains_any(compact_answer: str, terms: tuple[str, ...]) -> bool:
    return any(_compact_text(term) in compact_answer for term in terms if term)


def _concept_groups_for_requirement(requirement: str) -> list[tuple[str, tuple[str, ...]]]:
    compact_requirement = _compact_text(normalize_requirement(requirement))
    groups: list[tuple[str, tuple[str, ...]]] = []
    for name, terms in CONCEPT_GROUPS:
        if _contains_any(compact_requirement, terms):
            groups.append((name, terms))
    return groups


def _keyword_requirement_covered(answer: str, requirement: str) -> bool:
    groups = _concept_groups_for_requirement(requirement)
    if not groups:
        return False

    compact_answer = _compact_text(answer)
    matched = sum(1 for _, terms in groups if _contains_any(compact_answer, terms))
    required = 1 if len(groups) == 1 else max(2, ceil(len(groups) * 0.6))
    return matched >= required


def _requirement_covered(answer: str, requirement: str) -> bool:
    if requirement in answer:
        return True
    core = normalize_requirement(requirement)
    if core and core in answer:
        return True
    return _keyword_requirement_covered(answer, requirement)


def evaluate_answer_record(env: dict[str, Any], answer_record: dict[str, Any]) -> dict[str, Any]:
    answer = str(answer_record.get("answer", ""))
    requirements = [
        item["text"]
        for item in env.get("evidence_items", [])
        if item.get("kind") == "output_requirement" and isinstance(item.get("text"), str)
    ]
    covered = [requirement for requirement in requirements if _requirement_covered(answer, requirement)]
    total = len(requirements)
    return {
        "id": env["id"],
        "split": env.get("split"),
        "covered_requirements": covered,
        "covered_count": len(covered),
        "total_requirements": total,
        "coverage": len(covered) / total if total else 0.0,
    }


def summarize_evaluations(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {"count": 0, "mean_coverage": 0.0, "mean_covered_count": 0.0}
    return {
        "count": len(results),
        "mean_coverage": sum(float(result["coverage"]) for result in results) / len(results),
        "mean_covered_count": sum(int(result["covered_count"]) for result in results) / len(results),
    }


def evaluate_answers(
    environments: list[dict[str, Any]], answers: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    env_by_id = {env["id"]: env for env in environments}
    results: list[dict[str, Any]] = []
    for answer_record in answers:
        env = env_by_id.get(answer_record.get("id"))
        if env is None:
            raise ValueError(f"missing environment for answer {answer_record.get('id')}")
        results.append(evaluate_answer_record(env, answer_record))
    return results, summarize_evaluations(results)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate final answers against output requirements")
    parser.add_argument("--environments", type=Path, default=Path("data/rl_environments.jsonl"))
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/evaluation.jsonl"))
    parser.add_argument("--summary", type=Path, default=Path("data/evaluation_summary.json"))
    args = parser.parse_args()

    environments = load_jsonl(args.environments)
    answers = load_jsonl(args.answers)
    results, summary = evaluate_answers(environments, answers)
    write_jsonl(args.output, results)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
