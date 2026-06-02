# Askable Output Preferences Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a user-answerable `askable_output_preferences` target and build PPO environments that reward output-specification questions without confusing them with final-answer checklist items.

**Architecture:** Keep `output_requirements` as checklist data. Add a small deterministic derivation layer for `askable_output_preferences`, wire it into environment building through an explicit `output_evidence_mode`, and extend summaries/audits to report askable preference coverage. Existing legacy behavior remains available through the default `requirements` mode.

**Tech Stack:** Python 3 standard library, JSONL task data, existing unittest suite.

---

## File Structure

- Create `scripts/output_preferences.py`: deterministic helpers for normalizing explicit preferences and deriving fallback preferences from each task.
- Modify `scripts/prepare_rl_data.py`: add `output_evidence_mode`, include askable preference evidence items when requested.
- Modify `scripts/build_ppo_dataset.py`: pass `output_evidence_mode`, label askable output preference slots, expose CLI flag.
- Modify `scripts/reward_model.py`: report askable output preference coverage and keep active output-side coverage meaningful.
- Modify `scripts/audit_rollouts.py`: report askable output preference coverage in audits.
- Modify tests in `tests/test_pipeline.py`, `tests/test_ppo_dataset.py`, `tests/test_reward_model.py`, and `tests/test_audit_rollouts.py`.
- Generate `data/ppo_train.stratified.askable.jsonl`, `data/ppo_dev.stratified.askable.jsonl`, and `data/ppo_test.stratified.askable.jsonl`.
- Update `docs/gpu_commands_current.md` with evaluation commands only; no training.

### Task 1: Add Askable Preference Helper Tests

**Files:**
- Create: `tests/test_output_preferences.py`
- Create: `scripts/output_preferences.py`

- [ ] **Step 1: Write failing tests**

```python
import unittest

from scripts.output_preferences import derive_askable_output_preferences, normalize_askable_output_preferences


class OutputPreferencesTest(unittest.TestCase):
    def test_normalize_explicit_string_and_object_preferences(self):
        raw = [
            "希望计划按周展示。",
            {"key": "format_preference", "text": "希望用表格呈现。"},
            {"key": "bad", "text": ""},
            3,
        ]
        self.assertEqual(
            normalize_askable_output_preferences(raw),
            [
                {"key": "preference_0", "text": "希望计划按周展示。"},
                {"key": "format_preference", "text": "希望用表格呈现。"},
            ],
        )

    def test_derives_project_deliverable_preference(self):
        task = {
            "task_type": "project_based",
            "profile_fields": {"learning_preference": "喜欢边做边学"},
            "output_requirements": ["输出应包含项目里程碑", "输出应包含验收标准"],
        }
        prefs = derive_askable_output_preferences(task)
        texts = [item["text"] for item in prefs]
        self.assertIn("希望先明确项目最终交付物形式和验收标准。", texts)
        self.assertGreaterEqual(len(prefs), 4)
```

- [ ] **Step 2: Run test and verify RED**

Run: `python3 -m unittest tests/test_output_preferences.py -v`

Expected: import failure because `scripts.output_preferences` does not exist.

- [ ] **Step 3: Implement helper module**

Create `scripts/output_preferences.py` with:

```python
#!/usr/bin/env python3
"""Build user-answerable output preference evidence from task records."""

from __future__ import annotations

from typing import Any

DEFAULT_PREFERENCES = [
    {"key": "plan_granularity", "text": "希望学习计划细化到每日或每周任务。"},
    {"key": "format_preference", "text": "希望最终方案用表格或清单呈现，便于执行。"},
    {"key": "evaluation_preference", "text": "希望方案包含可检查学习效果的自测或评价标准。"},
]

TASK_TYPE_PREFERENCES = {
    "skill_learning": [
        {"key": "practice_output", "text": "希望方案明确练习产出和阶段性检查方式。"},
    ],
    "exam_preparation": [
        {"key": "exam_tracking", "text": "希望方案包含模考安排、错题复盘和分数目标跟踪。"},
    ],
    "project_based": [
        {"key": "deliverable_preference", "text": "希望先明确项目最终交付物形式和验收标准。"},
    ],
    "diagnosis_remediation": [
        {"key": "remediation_report", "text": "希望方案包含问题诊断结果、补救优先级和复查标准。"},
    ],
}


def normalize_askable_output_preferences(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    preferences: list[dict[str, str]] = []
    for index, item in enumerate(value):
        if isinstance(item, str):
            text = item.strip()
            if text:
                preferences.append({"key": f"preference_{index}", "text": text})
        elif isinstance(item, dict):
            text = str(item.get("text", "")).strip()
            if text:
                key = str(item.get("key") or f"preference_{index}").strip()
                preferences.append({"key": key, "text": text})
    return preferences


def derive_askable_output_preferences(task: dict[str, Any]) -> list[dict[str, str]]:
    explicit = normalize_askable_output_preferences(task.get("askable_output_preferences"))
    if explicit:
        return explicit
    task_type = str(task.get("task_type", "")).strip()
    preferences = [dict(item) for item in DEFAULT_PREFERENCES]
    preferences.extend(dict(item) for item in TASK_TYPE_PREFERENCES.get(task_type, []))
    return preferences
```

- [ ] **Step 4: Run test and verify GREEN**

Run: `python3 -m unittest tests/test_output_preferences.py -v`

Expected: two tests pass.

### Task 2: Add Output Evidence Mode To Environment Builder

**Files:**
- Modify: `scripts/prepare_rl_data.py`
- Modify: `tests/test_pipeline.py`

- [ ] **Step 1: Write failing tests**

Add tests asserting that `build_environment(sample_task(), output_evidence_mode="askable")` includes `askable_output_preference` items and excludes legacy `output_requirement` items, and that `output_evidence_mode="none"` includes only profile evidence.

- [ ] **Step 2: Run focused tests and verify RED**

Run: `python3 -m unittest tests/test_pipeline.py -v`

Expected: `build_environment()` rejects the new keyword argument.

- [ ] **Step 3: Implement mode wiring**

Change `build_environment`, `build_environments`, and CLI to accept `output_evidence_mode` with choices `requirements`, `askable`, `both`, `none`. Import `derive_askable_output_preferences`. Add evidence items with `kind="askable_output_preference"` and stable keys from preferences when mode includes askable.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run: `python3 -m unittest tests/test_pipeline.py -v`

Expected: all pipeline tests pass.

### Task 3: Wire PPO Dataset Builder And Slot Labels

**Files:**
- Modify: `scripts/build_ppo_dataset.py`
- Modify: `tests/test_ppo_dataset.py`

- [ ] **Step 1: Write failing tests**

Add tests that `build_ppo_record(sample_task(), output_evidence_mode="askable")` contains askable evidence and that `evidence_slot_label()` returns readable labels for `plan_granularity`, `format_preference`, `evaluation_preference`, and `deliverable_preference`.

- [ ] **Step 2: Run focused tests and verify RED**

Run: `python3 -m unittest tests/test_ppo_dataset.py -v`

Expected: new keyword argument or labels are missing.

- [ ] **Step 3: Implement builder changes**

Pass `output_evidence_mode` through `build_ppo_record`, `build_ppo_records`, and CLI. Add `ASKABLE_OUTPUT_LABELS` to `build_ppo_dataset.py` and map `askable_output_preference` kinds to readable labels.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run: `python3 -m unittest tests/test_ppo_dataset.py -v`

Expected: all PPO dataset tests pass.

### Task 4: Extend Coverage Metrics

**Files:**
- Modify: `scripts/reward_model.py`
- Modify: `scripts/audit_rollouts.py`
- Modify: `tests/test_reward_model.py`
- Modify: `tests/test_audit_rollouts.py`

- [ ] **Step 1: Write failing tests**

Add tests showing `summarize_episode_rewards()` reports `askable_output_preference_coverage`, and `audit_rollout_records()` reports `askable_output_preference_coverage` separately from legacy output requirement coverage.

- [ ] **Step 2: Run focused tests and verify RED**

Run: `python3 -m unittest tests/test_reward_model.py tests/test_audit_rollouts.py -v`

Expected: missing keys in result dictionaries.

- [ ] **Step 3: Implement metrics**

Treat both `output_requirement` and `askable_output_preference` as output-side evidence for active `output_evidence_coverage`, and report separate counts for each kind.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run: `python3 -m unittest tests/test_reward_model.py tests/test_audit_rollouts.py -v`

Expected: all tests pass.

### Task 5: Generate Askable Stratified PPO Splits And GPU Commands

**Files:**
- Create: `data/ppo_train.stratified.askable.jsonl`
- Create: `data/ppo_dev.stratified.askable.jsonl`
- Create: `data/ppo_test.stratified.askable.jsonl`
- Modify: `docs/gpu_commands_current.md`
- Modify: `docs/training/experiment_log.md`

- [ ] **Step 1: Build PPO files**

Run:

```bash
python3 scripts/build_ppo_dataset.py --input data/tasks.stratified.jsonl --output data/ppo_train.stratified.askable.jsonl --split train --output-evidence-mode askable
python3 scripts/build_ppo_dataset.py --input data/tasks.stratified.jsonl --output data/ppo_dev.stratified.askable.jsonl --split dev --output-evidence-mode askable
python3 scripts/build_ppo_dataset.py --input data/tasks.stratified.jsonl --output data/ppo_test.stratified.askable.jsonl --split test --output-evidence-mode askable
```

Expected counts: 400, 50, 50.

- [ ] **Step 2: Update GPU commands**

Write evaluation commands for askable stratified dev/test using current checkpoint `checkpoints/pig_qwen7b_state_256/iter_006`; no training command.

- [ ] **Step 3: Record experiment setup**

Append a short entry to `docs/training/experiment_log.md` explaining that askable split files are prepared and await GPU evaluation.

### Task 6: Final Verification

**Files:** all changed files.

- [ ] **Step 1: Run all tests**

Run: `python3 -m unittest discover -s tests -v`

Expected: all tests pass.

- [ ] **Step 2: Compile changed scripts**

Run: `python3 -m py_compile scripts/output_preferences.py scripts/prepare_rl_data.py scripts/build_ppo_dataset.py scripts/reward_model.py scripts/audit_rollouts.py`

Expected: exit code 0.

- [ ] **Step 3: Count generated PPO splits**

Run a JSONL count check for the three askable PPO files.

Expected: `400`, `50`, `50`.

- [ ] **Step 4: Report status**

Report changed files, verification results, and the exact GPU command file path.
