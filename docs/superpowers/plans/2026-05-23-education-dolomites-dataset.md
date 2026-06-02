# Education DOLOMITES-Style Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first-stage 500-record Chinese education-domain DOLOMITES-style dataset with schema documentation, generation tooling, validation tooling, and README.

**Architecture:** Use a deterministic blueprint-first Python generator to produce `data/tasks.jsonl`, then validate it with an independent Python validator. Keep data generation, validation, and documentation separate so later LLM-based generation can reuse the same schema and quality checks.

**Tech Stack:** Python 3 standard library, JSONL, Markdown, shell commands. No external Python packages are required.

---

## File Structure

- Create `/Users/aaacc/Documents/NLP/大作业/Guided Learning/README.md`
  - Explains dataset purpose, file layout, task distribution, and how to regenerate/validate.
- Create `/Users/aaacc/Documents/NLP/大作业/Guided Learning/docs/schema.md`
  - Documents every field in `tasks.jsonl`, including visibility in later proactive-information-gathering experiments.
- Create `/Users/aaacc/Documents/NLP/大作业/Guided Learning/scripts/generate_tasks.py`
  - Builds 500 blueprint-first synthetic records with varied Chinese user inputs and hidden learner profiles.
- Create `/Users/aaacc/Documents/NLP/大作业/Guided Learning/scripts/validate_tasks.py`
  - Validates JSONL syntax, required fields, task distribution, split distribution, minimum profile/output dimensions, simple leakage checks, and diversity thresholds.
- Create `/Users/aaacc/Documents/NLP/大作业/Guided Learning/tests/test_validate_tasks.py`
  - Unit tests for validator behavior on valid and invalid records.
- Create `/Users/aaacc/Documents/NLP/大作业/Guided Learning/data/tasks.jsonl`
  - Generated 500-record dataset.

The current workspace is not a git repository. Commit steps are included for worktree-compatible execution, but when `git status` reports `not a git repository`, record the checkpoint in the final response instead of committing.

---

### Task 1: Add Schema Documentation

**Files:**
- Create: `/Users/aaacc/Documents/NLP/大作业/Guided Learning/docs/schema.md`

- [ ] **Step 1: Create `docs/schema.md`**

Write this exact document:

````markdown
# Education DOLOMITES-Style Dataset Schema

This dataset contains first-stage education-domain tasks inspired by the DOLOMITES task structure. Each record keeps the core four fields `o`, `p`, `i`, and `s`, and adds structured helper fields for validation and future proactive-information-gathering experiments.

## Visibility

In later proactive-information-gathering experiments:

- Visible information: `o` and `i`
- Hidden information: `p` and `s`
- Structured helper fields: `profile_fields` and `output_requirements`

The first-stage dataset does not include simulated dialogues, rewards, or final answers.

## JSONL Format

Each line in `data/tasks.jsonl` is one UTF-8 JSON object.

```json
{
  "id": "edu_000001",
  "task_type": "skill_learning",
  "domain": "programming",
  "difficulty": "beginner",
  "o": "为学习者制定个性化 Python 入门学习计划。",
  "i": "我想学 Python，但不知道怎么开始。",
  "p": "学习者是大一学生，有一点 C 语言基础，每周可学习 6 小时，目标是在 8 周内完成一个数据分析课程项目，偏好项目式学习，容易在纯语法学习中失去兴趣。",
  "s": "输出应包含阶段性学习目标、每周学习安排、核心知识点、练习任务、项目建议、进度检查点，以及根据学习者基础和时间预算进行难度适配的说明。",
  "profile_fields": {
    "learner_background": "大一学生，有一点 C 语言基础",
    "prior_knowledge": "了解基础变量、循环和函数，但没有 Python 经验",
    "learning_goal": "8 周内完成一个数据分析课程项目",
    "time_budget": "每周 6 小时",
    "constraints": "容易在纯语法学习中失去兴趣",
    "learning_preference": "偏好项目式学习",
    "assessment_context": "需要能完成课程项目并展示基本数据分析能力"
  },
  "output_requirements": [
    "包含阶段性学习目标",
    "包含每周学习安排",
    "列出核心知识点",
    "设计练习任务",
    "给出项目建议",
    "设置进度检查点",
    "说明难度适配方式"
  ],
  "metadata": {
    "language": "zh",
    "source": "synthetic",
    "split": "train"
  }
}
```

## Required Fields

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `id` | string | yes | Stable identifier in the form `edu_000001`. |
| `task_type` | string | yes | One of `skill_learning`, `exam_preparation`, `project_based`, `diagnosis_remediation`. |
| `domain` | string | yes | Subject or educational domain. |
| `difficulty` | string | yes | One of `beginner`, `intermediate`, `advanced`. |
| `o` | string | yes | Task objective. Later visible to the assistant. |
| `i` | string | yes | Explicit underspecified user request. Later visible to the assistant. |
| `p` | string | yes | Hidden learner profile and context. Later hidden from the assistant. |
| `s` | string | yes | Hidden output specification. Later hidden from the assistant. |
| `profile_fields` | object | yes | Structured decomposition of `p`. |
| `output_requirements` | array[string] | yes | Checklist decomposition of `s`. |
| `metadata` | object | yes | Bookkeeping fields. |

## `profile_fields`

Each record should contain at least five non-empty learner-profile dimensions. The generator uses these keys:

- `learner_background`
- `prior_knowledge`
- `learning_goal`
- `time_budget`
- `constraints`
- `learning_preference`
- `assessment_context`

## `metadata`

Required metadata keys:

- `language`: `zh`
- `source`: `synthetic`
- `split`: one of `train`, `dev`, `test`

## Expected Distribution

| Task type | Count |
| --- | ---: |
| `skill_learning` | 200 |
| `exam_preparation` | 100 |
| `project_based` | 100 |
| `diagnosis_remediation` | 100 |

Expected split:

| Split | Count |
| --- | ---: |
| `train` | 400 |
| `dev` | 50 |
| `test` | 50 |
````

- [ ] **Step 2: Verify the document exists**

Run:

```bash
test -f docs/schema.md
```

Expected: command exits with code 0 and prints nothing.

- [ ] **Step 3: Commit checkpoint when git is available**

Run:

```bash
git status --short
```

Expected in this workspace: `fatal: not a git repository`. If running inside a git repo, commit with:

```bash
git add docs/schema.md
git commit -m "docs: add dataset schema"
```

---

### Task 2: Add Dataset Validator With Tests

**Files:**
- Create: `/Users/aaacc/Documents/NLP/大作业/Guided Learning/scripts/validate_tasks.py`
- Create: `/Users/aaacc/Documents/NLP/大作业/Guided Learning/tests/test_validate_tasks.py`

- [ ] **Step 1: Create `scripts/validate_tasks.py`**

```python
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
            short_item = item.replace("包含", "").replace("给出", "").replace("设置", "").strip()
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
            value for value in profile_fields.values()
            if isinstance(value, str) and len(value) >= 6 and value in i_text
        ]
        if len(leaked_values) >= 2:
            errors.append(f"{record_id}: i appears to leak multiple hidden profile fields")

    if isinstance(output_requirements, list):
        leaked_requirements = [
            value for value in output_requirements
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
```

- [ ] **Step 2: Create `tests/test_validate_tasks.py`**

```python
import unittest

from scripts.validate_tasks import validate_records


def valid_record(record_id="edu_000001", task_type="skill_learning", split="train"):
    return {
        "id": record_id,
        "task_type": task_type,
        "domain": "programming",
        "difficulty": "beginner",
        "o": "为学习者制定个性化 Python 入门学习计划。",
        "i": "我想学 Python，但不知道怎么开始。",
        "p": (
            "学习者是大一学生，有一点 C 语言基础，了解基础变量和循环，"
            "目标是在 8 周内完成一个数据分析课程项目，每周可学习 6 小时，"
            "偏好项目式学习，容易在纯语法学习中失去兴趣，需要能展示基本数据分析能力。"
        ),
        "s": (
            "输出应包含阶段性学习目标、每周学习安排、核心知识点、练习任务、"
            "项目建议、进度检查点和难度适配方式。"
        ),
        "profile_fields": {
            "learner_background": "大一学生，有一点 C 语言基础",
            "prior_knowledge": "了解基础变量和循环",
            "learning_goal": "目标是在 8 周内完成一个数据分析课程项目",
            "time_budget": "每周可学习 6 小时",
            "constraints": "容易在纯语法学习中失去兴趣",
            "learning_preference": "偏好项目式学习",
            "assessment_context": "需要能展示基本数据分析能力",
        },
        "output_requirements": [
            "包含阶段性学习目标",
            "包含每周学习安排",
            "包含核心知识点",
            "包含练习任务",
            "包含项目建议",
            "包含进度检查点",
            "包含难度适配方式",
        ],
        "metadata": {"language": "zh", "source": "synthetic", "split": split},
    }


class ValidateTasksTest(unittest.TestCase):
    def test_valid_record_passes_without_strict_counts(self):
        errors = validate_records([valid_record()], strict_counts=False)
        self.assertEqual(errors, [])

    def test_missing_required_field_fails(self):
        record = valid_record()
        del record["profile_fields"]
        errors = validate_records([record], strict_counts=False)
        self.assertTrue(any("missing fields" in error for error in errors))

    def test_profile_field_must_be_reflected_in_p(self):
        record = valid_record()
        record["profile_fields"]["time_budget"] = "每天学习 10 小时"
        errors = validate_records([record], strict_counts=False)
        self.assertTrue(any("profile_fields.time_budget" in error for error in errors))

    def test_user_input_cannot_leak_multiple_hidden_fields(self):
        record = valid_record()
        record["i"] = "我是大一学生，有一点 C 语言基础，每周可学习 6 小时，想学 Python。"
        errors = validate_records([record], strict_counts=False)
        self.assertTrue(any("leak multiple hidden profile fields" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 3: Run tests and verify they pass**

Run:

```bash
python3 -m unittest tests/test_validate_tasks.py -v
```

Expected: four tests pass.

- [ ] **Step 4: Commit checkpoint when git is available**

Run:

```bash
git status --short
```

Expected in this workspace: `fatal: not a git repository`. If running inside a git repo, commit with:

```bash
git add scripts/validate_tasks.py tests/test_validate_tasks.py
git commit -m "test: add dataset validation checks"
```

---

### Task 3: Add Deterministic Dataset Generator

**Files:**
- Create: `/Users/aaacc/Documents/NLP/大作业/Guided Learning/scripts/generate_tasks.py`

- [ ] **Step 1: Create `scripts/generate_tasks.py`**

Implement a deterministic generator with:

- `random.Random(20260523)` for reproducibility.
- Target counts matching the design: 200/100/100/100.
- Split assignment preserving the 160/80/80/80, 20/10/10/10, 20/10/10/10 distribution.
- Separate pools for domains, backgrounds, prior knowledge, goals, time budgets, constraints, preferences, assessment contexts, and output requirements.
- Multiple user-input styles per task type so `i` is not a fixed template.

Use this file structure:

```python
#!/usr/bin/env python3
"""Generate the first-stage education DOLOMITES-style task dataset."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


SEED = 20260523

TASK_COUNTS = {
    "skill_learning": 200,
    "exam_preparation": 100,
    "project_based": 100,
    "diagnosis_remediation": 100,
}

SPLIT_COUNTS_BY_TYPE = {
    "skill_learning": {"train": 160, "dev": 20, "test": 20},
    "exam_preparation": {"train": 80, "dev": 10, "test": 10},
    "project_based": {"train": 80, "dev": 10, "test": 10},
    "diagnosis_remediation": {"train": 80, "dev": 10, "test": 10},
}

DIFFICULTIES = ["beginner", "intermediate", "advanced"]

DOMAIN_POOLS = {
    "skill_learning": [
        "programming", "mathematics", "english", "machine_learning", "statistics",
        "academic_writing", "data_analysis", "public_speaking", "physics", "economics",
        "chinese_writing", "research_methods",
    ],
    "exam_preparation": [
        "cet4", "cet6", "postgraduate_math", "postgraduate_english", "final_exam",
        "ielts", "toefl", "computer_rank_exam", "teacher_certification", "civil_service_exam",
    ],
    "project_based": [
        "web_development", "nlp_project", "data_visualization", "recommendation_system",
        "course_project", "portfolio_project", "mobile_app", "research_replication",
        "database_project", "machine_learning_project",
    ],
    "diagnosis_remediation": [
        "calculus", "linear_algebra", "english_reading", "code_debugging", "algorithm_learning",
        "academic_writing", "listening_comprehension", "study_planning", "statistics",
        "physics_problem_solving",
    ],
}

DOMAIN_LABELS = {
    "programming": "Python 编程",
    "mathematics": "高等数学",
    "english": "英语",
    "machine_learning": "机器学习",
    "statistics": "统计学",
    "academic_writing": "学术写作",
    "data_analysis": "数据分析",
    "public_speaking": "公开表达",
    "physics": "大学物理",
    "economics": "经济学",
    "chinese_writing": "中文写作",
    "research_methods": "研究方法",
    "cet4": "大学英语四级",
    "cet6": "大学英语六级",
    "postgraduate_math": "考研数学",
    "postgraduate_english": "考研英语",
    "final_exam": "期末考试",
    "ielts": "雅思",
    "toefl": "托福",
    "computer_rank_exam": "计算机等级考试",
    "teacher_certification": "教师资格证",
    "civil_service_exam": "公务员考试",
    "web_development": "Web 应用开发",
    "nlp_project": "NLP 项目",
    "data_visualization": "数据可视化项目",
    "recommendation_system": "推荐系统项目",
    "course_project": "课程大作业",
    "portfolio_project": "作品集项目",
    "mobile_app": "移动应用项目",
    "research_replication": "论文复现实验",
    "database_project": "数据库项目",
    "machine_learning_project": "机器学习项目",
    "calculus": "高数",
    "linear_algebra": "线性代数",
    "english_reading": "英语阅读",
    "code_debugging": "代码调试",
    "algorithm_learning": "算法学习",
    "listening_comprehension": "听力理解",
    "study_planning": "学习规划",
    "physics_problem_solving": "物理题目分析",
}

BACKGROUNDS = [
    "高一学生", "高三学生", "大一学生", "大二学生", "大三学生", "跨专业考研学生",
    "研一学生", "准备转码的在职学习者", "刚入职的新人", "自学能力较强的成人学习者",
    "基础一般但执行力不错的本科生", "时间紧张的在职学习者",
]

PRIOR_KNOWLEDGE = [
    "只了解少量基础概念",
    "学过入门内容但没有系统练习",
    "能听懂课堂讲解但独立做题困难",
    "有相邻学科基础但没有接触过该主题",
    "掌握零散知识点，缺少完整框架",
    "做过一些练习，但错误类型比较集中",
    "基础概念比较熟，但迁移到实际任务时不稳定",
    "以前学过一遍，现在遗忘较多",
]

TIME_BUDGETS = [
    "每天 30 分钟", "每天 1 小时", "每天 90 分钟", "每周 3 小时", "每周 5 小时",
    "每周 7 小时", "工作日晚上学习，周末可集中 3 小时", "只有碎片时间，平均每周 4 小时",
    "接下来 3 周可以高强度复习", "未来 10 周每周能安排两到三次学习",
]

CONSTRAINTS = [
    "容易在长篇理论材料中走神",
    "遇到难题时容易放弃",
    "没有稳定的学习环境",
    "经常拖延，复盘不够及时",
    "对考试压力比较敏感",
    "缺少同伴反馈",
    "不喜欢只看视频不动手",
    "基础漏洞多，直接刷题挫败感强",
    "表达能力弱，知道答案但写不清楚",
    "时间安排容易被课程和实习打断",
]

PREFERENCES = [
    "偏好项目式学习",
    "喜欢先看例子再总结规律",
    "希望用清单推进",
    "偏好短周期反馈",
    "喜欢图示和类比解释",
    "适合番茄钟式学习",
    "希望通过错题和复盘提升",
    "喜欢先做小任务再逐步加难",
    "更能接受苏格拉底式追问",
    "希望每一步都有可交付成果",
]

ASSESSMENT_CONTEXTS = {
    "skill_learning": [
        "希望能独立完成一个小作品",
        "需要在课程展示中说明学习成果",
        "想为后续进阶课程打基础",
        "希望能把知识应用到真实问题中",
    ],
    "exam_preparation": [
        "目标是在下一次考试中明显提分",
        "需要在有限时间内优先补齐高频薄弱点",
        "希望通过模考判断复习是否有效",
        "目标是达到申请或毕业要求的分数线",
    ],
    "project_based": [
        "需要按课程截止日期提交可演示成果",
        "希望项目能写进简历或作品集",
        "需要最终展示技术路线和结果分析",
        "希望项目过程能沉淀成报告或演示材料",
    ],
    "diagnosis_remediation": [
        "希望先找出卡住的真正原因",
        "需要把薄弱环节拆成可训练的小目标",
        "希望减少重复犯错",
        "需要恢复学习信心并建立稳定节奏",
    ],
}

OUTPUT_REQUIREMENTS = {
    "skill_learning": [
        "包含阶段性学习目标", "包含时间安排", "列出核心知识点", "设计练习任务",
        "给出资源建议", "包含复习机制", "说明难度适配方式", "设置进度检查点",
    ],
    "exam_preparation": [
        "包含诊断步骤", "明确目标分数或目标水平", "安排复习阶段", "区分高频考点",
        "设计刷题计划", "包含模考安排", "设计错题复盘方法", "说明临考调整策略",
    ],
    "project_based": [
        "拆分项目里程碑", "明确最终交付物", "列出必要前置知识", "建议技术路线",
        "安排实现步骤", "包含调试和风险处理", "设置验收标准", "说明展示或报告产出",
    ],
    "diagnosis_remediation": [
        "包含问题诊断方法", "分析可能原因", "设计针对性练习", "安排反馈循环",
        "设置短期改进目标", "包含复盘方式", "说明鼓励和动机维持方法", "提供进度监测指标",
    ],
}

INPUT_STYLES = {
    "skill_learning": [
        "我想学{subject}，但不知道该从哪儿开始。",
        "最近想把{subject}补起来，有没有适合我的学习路线？",
        "{subject}我一直断断续续学，感觉没形成体系，想重新规划一下。",
        "能不能帮我安排一个{subject}学习计划？我现在有点没头绪。",
        "我想认真学一下{subject}，希望别只是列一堆资料。",
    ],
    "exam_preparation": [
        "我准备考{subject}，现在有点慌，不知道怎么复习。",
        "{subject}快考试了，想要一个更靠谱的备考安排。",
        "能帮我规划一下{subject}复习吗？我怕自己抓不住重点。",
        "我想冲一下{subject}成绩，但现在复习很乱。",
        "{subject}备考时间不算多了，想知道该怎么取舍。",
    ],
    "project_based": [
        "我想做一个{subject}，但不知道怎么拆任务。",
        "课程要求做{subject}，我现在只知道大概方向。",
        "能不能帮我规划一个{subject}的学习和实现路线？",
        "我想把{subject}做得像样一点，不想只堆代码。",
        "{subject}这个项目我有兴趣，但不知道先学什么、先做什么。",
    ],
    "diagnosis_remediation": [
        "我在{subject}上总是卡住，想知道该怎么补。",
        "{subject}学得很吃力，感觉问题不只是刷题少。",
        "能帮我分析一下{subject}为什么一直提不上去吗？",
        "我想把{subject}的薄弱点补起来，但不知道怎么开始。",
        "{subject}越学越乱，想要一个能坚持下去的补弱计划。",
    ],
}


def choose(rng: random.Random, values: list[str]) -> str:
    return values[rng.randrange(len(values))]


def build_split_sequence(task_type: str) -> list[str]:
    sequence: list[str] = []
    for split, count in SPLIT_COUNTS_BY_TYPE[task_type].items():
        sequence.extend([split] * count)
    return sequence


def build_record(record_id: int, task_type: str, split: str, rng: random.Random) -> dict:
    domain = choose(rng, DOMAIN_POOLS[task_type])
    subject = DOMAIN_LABELS[domain]
    difficulty = choose(rng, DIFFICULTIES)
    background = choose(rng, BACKGROUNDS)
    prior = choose(rng, PRIOR_KNOWLEDGE)
    time_budget = choose(rng, TIME_BUDGETS)
    constraint = choose(rng, CONSTRAINTS)
    preference = choose(rng, PREFERENCES)
    assessment = choose(rng, ASSESSMENT_CONTEXTS[task_type])
    selected_requirements = rng.sample(OUTPUT_REQUIREMENTS[task_type], 6)

    goal_templates = {
        "skill_learning": [
            f"在 6 到 10 周内建立{subject}的入门框架",
            f"能用{subject}完成一个可展示的小任务",
            f"为后续深入学习{subject}打下稳定基础",
        ],
        "exam_preparation": [
            f"在下一轮{subject}考试中稳定提升成绩",
            f"用剩余复习时间优先突破{subject}高频薄弱点",
            f"建立适合自己的{subject}模考和复盘节奏",
        ],
        "project_based": [
            f"完成一个可演示的{subject}",
            f"把{subject}推进到能写入作品集的程度",
            f"按截止日期提交结构完整的{subject}",
        ],
        "diagnosis_remediation": [
            f"找出{subject}长期卡住的原因并形成补弱计划",
            f"把{subject}薄弱点拆成可练习的小目标",
            f"恢复学习{subject}的信心并稳定提高正确率",
        ],
    }
    learning_goal = choose(rng, goal_templates[task_type])

    profile_fields = {
        "learner_background": background,
        "prior_knowledge": prior,
        "learning_goal": learning_goal,
        "time_budget": time_budget,
        "constraints": constraint,
        "learning_preference": preference,
        "assessment_context": assessment,
    }

    profile_items = list(profile_fields.values())
    rng.shuffle(profile_items)
    p = "；".join(profile_items) + "。"

    s = "输出应" + "、".join(selected_requirements) + "，并根据学习者的基础、时间预算和约束条件进行个性化调整。"

    objectives = {
        "skill_learning": f"为学习者制定个性化{subject}学习计划。",
        "exam_preparation": f"为学习者制定个性化{subject}备考方案。",
        "project_based": f"为学习者规划{subject}的学习与实施路径。",
        "diagnosis_remediation": f"为学习者诊断{subject}学习困难并制定补弱方案。",
    }

    i_template = choose(rng, INPUT_STYLES[task_type])
    i = i_template.format(subject=subject)

    return {
        "id": f"edu_{record_id:06d}",
        "task_type": task_type,
        "domain": domain,
        "difficulty": difficulty,
        "o": objectives[task_type],
        "i": i,
        "p": p,
        "s": s,
        "profile_fields": profile_fields,
        "output_requirements": selected_requirements,
        "metadata": {
            "language": "zh",
            "source": "synthetic",
            "split": split,
        },
    }


def generate_records() -> list[dict]:
    rng = random.Random(SEED)
    records: list[dict] = []
    record_id = 1
    for task_type, count in TASK_COUNTS.items():
        splits = build_split_sequence(task_type)
        rng.shuffle(splits)
        for split in splits[:count]:
            records.append(build_record(record_id, task_type, split, rng))
            record_id += 1
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate data/tasks.jsonl")
    parser.add_argument("--output", type=Path, default=Path("data/tasks.jsonl"))
    args = parser.parse_args()

    records = generate_records()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Generate the dataset**

Run:

```bash
python3 scripts/generate_tasks.py --output data/tasks.jsonl
```

Expected:

```text
wrote 500 records to data/tasks.jsonl
```

- [ ] **Step 3: Validate the generated dataset**

Run:

```bash
python3 scripts/validate_tasks.py data/tasks.jsonl
```

Expected:

```text
validation passed: 500 records
```

- [ ] **Step 4: Inspect sample records**

Run:

```bash
python3 -m json.tool < data/tasks.jsonl | sed -n '1,120p'
```

Expected: readable JSON showing the first records with Chinese `o`, `i`, `p`, `s`, `profile_fields`, and `output_requirements`.

- [ ] **Step 5: Commit checkpoint when git is available**

Run:

```bash
git status --short
```

Expected in this workspace: `fatal: not a git repository`. If running inside a git repo, commit with:

```bash
git add scripts/generate_tasks.py data/tasks.jsonl
git commit -m "feat: generate education task dataset"
```

---

### Task 4: Add README

**Files:**
- Create: `/Users/aaacc/Documents/NLP/大作业/Guided Learning/README.md`

- [ ] **Step 1: Create `README.md`**

````markdown
# Guided Learning Dataset

This repository contains a first-stage Chinese education-domain dataset inspired by the DOLOMITES benchmark structure. The dataset is designed for research on proactive information gathering in educational assistance.

## Goal

The dataset represents underspecified learner requests. Each record contains visible information that a learner might initially provide, plus hidden information that a good assistant would need to ask about before giving a personalized learning plan, exam strategy, project roadmap, or remediation plan.

## Files

```text
data/tasks.jsonl      # 500 first-stage task records
docs/schema.md        # field definitions and expected distribution
scripts/generate_tasks.py
scripts/validate_tasks.py
tests/test_validate_tasks.py
research_notes.md
```

## Dataset Structure

Each record contains the DOLOMITES-style four fields:

- `o`: task objective
- `i`: explicit user input
- `p`: hidden learner profile and context
- `s`: hidden output specification

It also contains:

- `profile_fields`: structured learner profile fields derived from `p`
- `output_requirements`: checklist items derived from `s`
- `metadata`: language, source, and split

In later proactive-information-gathering experiments, `o + i` should be visible to the assistant, while `p + s` should be hidden.

## Distribution

| Task type | Count |
| --- | ---: |
| `skill_learning` | 200 |
| `exam_preparation` | 100 |
| `project_based` | 100 |
| `diagnosis_remediation` | 100 |

Split:

| Split | Count |
| --- | ---: |
| `train` | 400 |
| `dev` | 50 |
| `test` | 50 |

## Regenerate

```bash
python3 scripts/generate_tasks.py --output data/tasks.jsonl
```

## Validate

```bash
python3 scripts/validate_tasks.py data/tasks.jsonl
```

Expected output:

```text
validation passed: 500 records
```

## Current Scope

This first stage only builds the base task dataset. It does not include simulated dialogues, reward labels, final answers, model fine-tuning, or PPO/RFT training.
````

- [ ] **Step 2: Verify commands documented in README work**

Run:

```bash
python3 scripts/generate_tasks.py --output data/tasks.jsonl
python3 scripts/validate_tasks.py data/tasks.jsonl
python3 -m unittest tests/test_validate_tasks.py -v
```

Expected:

```text
wrote 500 records to data/tasks.jsonl
validation passed: 500 records
...
OK
```

- [ ] **Step 3: Commit checkpoint when git is available**

Run:

```bash
git status --short
```

Expected in this workspace: `fatal: not a git repository`. If running inside a git repo, commit with:

```bash
git add README.md
git commit -m "docs: add dataset README"
```

---

### Task 5: Final Verification

**Files:**
- Verify: `/Users/aaacc/Documents/NLP/大作业/Guided Learning/data/tasks.jsonl`
- Verify: `/Users/aaacc/Documents/NLP/大作业/Guided Learning/docs/schema.md`
- Verify: `/Users/aaacc/Documents/NLP/大作业/Guided Learning/README.md`
- Verify: `/Users/aaacc/Documents/NLP/大作业/Guided Learning/scripts/generate_tasks.py`
- Verify: `/Users/aaacc/Documents/NLP/大作业/Guided Learning/scripts/validate_tasks.py`
- Verify: `/Users/aaacc/Documents/NLP/大作业/Guided Learning/tests/test_validate_tasks.py`

- [ ] **Step 1: Run unit tests**

Run:

```bash
python3 -m unittest tests/test_validate_tasks.py -v
```

Expected: all tests pass.

- [ ] **Step 2: Regenerate dataset**

Run:

```bash
python3 scripts/generate_tasks.py --output data/tasks.jsonl
```

Expected:

```text
wrote 500 records to data/tasks.jsonl
```

- [ ] **Step 3: Validate dataset**

Run:

```bash
python3 scripts/validate_tasks.py data/tasks.jsonl
```

Expected:

```text
validation passed: 500 records
```

- [ ] **Step 4: Check task and split counts**

Run:

```bash
python3 -c "import json, collections; rows=[json.loads(x) for x in open('data/tasks.jsonl', encoding='utf-8')]; print(collections.Counter(r['task_type'] for r in rows)); print(collections.Counter(r['metadata']['split'] for r in rows)); print(len(rows))"
```

Expected:

```text
Counter({'skill_learning': 200, 'exam_preparation': 100, 'project_based': 100, 'diagnosis_remediation': 100})
Counter({'train': 400, 'dev': 50, 'test': 50})
500
```

- [ ] **Step 5: Review input diversity**

Run:

```bash
python3 -c "import json, collections; rows=[json.loads(x) for x in open('data/tasks.jsonl', encoding='utf-8')]; print('unique i:', len(set(r['i'] for r in rows))); print('domains:', len(set(r['domain'] for r in rows))); print(collections.Counter(r['difficulty'] for r in rows))"
```

Expected:

```text
unique i: 500
domains: at least 12
difficulty counts: all three difficulty levels present
```

- [ ] **Step 6: Commit final checkpoint when git is available**

Run:

```bash
git status --short
```

Expected in this workspace: `fatal: not a git repository`. If running inside a git repo, commit with:

```bash
git add README.md docs/schema.md scripts/generate_tasks.py scripts/validate_tasks.py tests/test_validate_tasks.py data/tasks.jsonl
git commit -m "feat: add first-stage education dataset"
```

---

## Self-Review

- Spec coverage: The plan creates `tasks.jsonl`, `docs/schema.md`, and `README.md`; preserves the 500-record 200/100/100/100 task distribution; uses the hybrid `o/p/i/s` plus `profile_fields` and `output_requirements` schema; includes randomness/diversity controls; and validates schema, counts, splits, consistency, and leakage.
- Placeholder scan: The plan contains no placeholder markers. All commands and expected outputs are concrete.
- Type consistency: Field names match the design document: `id`, `task_type`, `domain`, `difficulty`, `o`, `i`, `p`, `s`, `profile_fields`, `output_requirements`, and `metadata`.
