# Stratified Split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic stratified split tool that creates balanced train/dev/test task files without overwriting legacy split data.

**Architecture:** Add a standalone script `scripts/assign_stratified_splits.py` with pure helper functions for domain bucketing, split targets, and deterministic assignment. Reuse existing JSONL utilities and existing `build_ppo_dataset.py` for PPO file generation. Keep validation in unit tests and use `scripts/validate_tasks.py` for generated output.

**Tech Stack:** Python standard library, project JSONL helpers in `scripts/pipeline_utils.py`, `unittest`, existing dataset validator and PPO builder.

---

### Task 1: Domain Bucket Helper

**Files:**
- Create: `scripts/assign_stratified_splits.py`
- Create: `tests/test_assign_stratified_splits.py`

- [ ] **Step 1: Write the failing domain bucket test**

Add this to `tests/test_assign_stratified_splits.py`:

```python
import unittest

from scripts.assign_stratified_splits import domain_bucket_for


class AssignStratifiedSplitsTest(unittest.TestCase):
    def test_domain_bucket_for_known_and_pattern_domains(self):
        self.assertEqual(domain_bucket_for("mathematics"), "math_science")
        self.assertEqual(domain_bucket_for("python_data_analysis"), "programming_data")
        self.assertEqual(domain_bucket_for("english_writing"), "language_writing")
        self.assertEqual(domain_bucket_for("music_theory"), "arts_music_design")
        self.assertEqual(domain_bucket_for("history"), "humanities_social")
        self.assertEqual(domain_bucket_for("python_certification_exam"), "exam_certification")
        self.assertEqual(domain_bucket_for("nutrition"), "life_practical")
        self.assertEqual(domain_bucket_for("unknown_domain"), "other")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_assign_stratified_splits.py' -v
```

Expected: FAIL or ERROR because `scripts.assign_stratified_splits` does not exist.

- [ ] **Step 3: Implement minimal domain bucket helper**

Create `scripts/assign_stratified_splits.py`:

```python
#!/usr/bin/env python3
"""Assign deterministic stratified train/dev/test splits for task records."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from scripts.pipeline_utils import load_jsonl, write_jsonl
except ModuleNotFoundError:
    from pipeline_utils import load_jsonl, write_jsonl

SPLIT_STRATEGY = "stratified_v1"
DEFAULT_SEED = 20260527
SPLIT_ORDER = ["train", "dev", "test"]
TASK_SPLIT_TARGETS = {
    "skill_learning": {"train": 160, "dev": 20, "test": 20},
    "exam_preparation": {"train": 80, "dev": 10, "test": 10},
    "project_based": {"train": 80, "dev": 10, "test": 10},
    "diagnosis_remediation": {"train": 80, "dev": 10, "test": 10},
}

DOMAIN_BUCKETS = {
    "math_science": {
        "mathematics", "applied_mathematics", "geometry", "statistics", "physics",
        "chemistry", "biology", "science", "science_experiment",
    },
    "programming_data": {
        "programming", "web_development", "data_science", "data_analysis",
        "python_data_analysis", "go_concurrency",
    },
    "language_writing": {
        "language_learning", "writing", "english_writing", "english_speaking",
        "english_grammar", "business_writing", "essay_writing", "chinese_writing",
    },
    "arts_music_design": {
        "art", "art_drawing", "art_history", "visual_arts", "music", "music_practice",
        "music_theory", "design", "photography", "calligraphy",
    },
    "humanities_social": {
        "history", "literature", "chinese_literature", "psychology", "career_development",
        "study_skills",
    },
    "life_practical": {
        "cooking", "fitness", "nutrition", "personal_finance", "digital_marketing",
        "public_speaking", "business",
    },
}


def domain_bucket_for(domain: str) -> str:
    normalized = str(domain).strip().lower().replace(" ", "_")
    if any(token in normalized for token in ["exam", "certification", "specialty", "licensing", "ncre"]):
        return "exam_certification"
    for bucket, domains in DOMAIN_BUCKETS.items():
        if normalized in domains:
            return bucket
    return "other"
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_assign_stratified_splits.py' -v
```

Expected: PASS.

---

### Task 2: Deterministic Stratified Assignment

**Files:**
- Modify: `scripts/assign_stratified_splits.py`
- Modify: `tests/test_assign_stratified_splits.py`

- [ ] **Step 1: Add failing tests for counts, metadata, and determinism**

Append these helpers and tests to `tests/test_assign_stratified_splits.py` inside the same test class:

```python
    def _record(self, index, task_type, domain, difficulty="beginner", legacy_split="train"):
        return {
            "id": f"edu_{index:06d}",
            "task_type": task_type,
            "domain": domain,
            "difficulty": difficulty,
            "o": "任务目标",
            "i": f"用户输入 {index}",
            "p": "学习者背景；已有基础；学习目标；可投入时间；学习限制；学习偏好。",
            "s": "输出应包含阶段计划、练习安排、评估方式。",
            "profile_fields": {
                "learner_background": "学习者背景",
                "prior_knowledge": "已有基础",
                "learning_goal": "学习目标",
                "time_budget": "可投入时间",
                "constraints": "学习限制",
                "learning_preference": "学习偏好",
            },
            "output_requirements": ["包含阶段计划", "包含练习安排", "包含评估方式"],
            "metadata": {"language": "zh", "source": "synthetic", "split": legacy_split},
        }

    def test_assign_stratified_splits_preserves_exact_targets_and_metadata(self):
        from scripts.assign_stratified_splits import assign_stratified_splits

        records = []
        idx = 1
        for task_type, total in {
            "skill_learning": 200,
            "exam_preparation": 100,
            "project_based": 100,
            "diagnosis_remediation": 100,
        }.items():
            domains = ["mathematics", "programming", "language_learning", "history"]
            difficulties = ["beginner", "intermediate", "advanced"]
            for offset in range(total):
                records.append(self._record(idx, task_type, domains[offset % len(domains)], difficulties[offset % len(difficulties)]))
                idx += 1

        output = assign_stratified_splits(records, seed=20260527)
        counts = Counter(record["metadata"]["split"] for record in output)
        self.assertEqual(counts, {"train": 400, "dev": 50, "test": 50})
        task_split_counts = Counter((record["task_type"], record["metadata"]["split"]) for record in output)
        self.assertEqual(task_split_counts[("skill_learning", "train")], 160)
        self.assertEqual(task_split_counts[("skill_learning", "dev")], 20)
        self.assertEqual(task_split_counts[("skill_learning", "test")], 20)
        self.assertEqual(task_split_counts[("exam_preparation", "train")], 80)
        self.assertEqual(task_split_counts[("project_based", "dev")], 10)
        self.assertEqual(task_split_counts[("diagnosis_remediation", "test")], 10)
        self.assertTrue(all(record["metadata"]["legacy_split"] == "train" for record in output))
        self.assertTrue(all(record["metadata"]["split_strategy"] == "stratified_v1" for record in output))
        self.assertTrue(all(record["metadata"]["split_seed"] == 20260527 for record in output))
        self.assertTrue(all(record["metadata"]["domain_bucket"] for record in output))

    def test_assign_stratified_splits_is_deterministic_for_same_seed(self):
        from scripts.assign_stratified_splits import assign_stratified_splits

        records = [self._record(index, "skill_learning", "mathematics") for index in range(1, 201)]
        targets = {"skill_learning": {"train": 160, "dev": 20, "test": 20}}

        first = assign_stratified_splits(records, seed=11, task_split_targets=targets)
        second = assign_stratified_splits(records, seed=11, task_split_targets=targets)

        self.assertEqual(
            [(record["id"], record["metadata"]["split"]) for record in first],
            [(record["id"], record["metadata"]["split"]) for record in second],
        )
```

Also import `Counter` at the top:

```python
from collections import Counter
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_assign_stratified_splits.py' -v
```

Expected: FAIL because `assign_stratified_splits` is not implemented.

- [ ] **Step 3: Implement deterministic assignment**

Add these functions to `scripts/assign_stratified_splits.py`:

```python

def _stable_seed(seed: int, *parts: str) -> int:
    payload = "::".join([str(seed), *parts]).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


def stratum_key(record: dict[str, Any]) -> str:
    return f"{domain_bucket_for(str(record.get('domain', '')))}::{record.get('difficulty', '')}"


def _validate_targets(records: list[dict[str, Any]], task_split_targets: dict[str, dict[str, int]]) -> None:
    actual = Counter(record.get("task_type") for record in records)
    for task_type, split_targets in task_split_targets.items():
        expected_total = sum(split_targets.values())
        if actual.get(task_type, 0) != expected_total:
            raise ValueError(f"task_type {task_type} expected {expected_total} records, found {actual.get(task_type, 0)}")


def _choose_split(assigned: dict[str, int], targets: dict[str, int]) -> str:
    best_split = None
    best_score = None
    for split in SPLIT_ORDER:
        remaining = targets[split] - assigned.get(split, 0)
        if remaining <= 0:
            continue
        score = remaining / targets[split]
        if best_score is None or score > best_score:
            best_score = score
            best_split = split
    if best_split is None:
        raise ValueError("no split has remaining capacity")
    return best_split


def _assign_task_records(records: list[dict[str, Any]], targets: dict[str, int], seed: int, task_type: str) -> dict[str, str]:
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        strata[stratum_key(record)].append(record)

    ordered_strata = sorted(strata.items(), key=lambda item: (-len(item[1]), item[0]))
    assigned_counts = {split: 0 for split in SPLIT_ORDER}
    split_by_id: dict[str, str] = {}

    for key, items in ordered_strata:
        shuffled = sorted(items, key=lambda record: record["id"])
        random.Random(_stable_seed(seed, task_type, key)).shuffle(shuffled)
        for record in shuffled:
            split = _choose_split(assigned_counts, targets)
            split_by_id[record["id"]] = split
            assigned_counts[split] += 1

    if assigned_counts != targets:
        raise ValueError(f"failed to assign exact targets for {task_type}: {assigned_counts} != {targets}")
    return split_by_id


def assign_stratified_splits(
    records: list[dict[str, Any]],
    seed: int = DEFAULT_SEED,
    task_split_targets: dict[str, dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    targets_by_task = task_split_targets or TASK_SPLIT_TARGETS
    _validate_targets(records, targets_by_task)

    records_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_task[str(record.get("task_type", ""))].append(record)

    split_by_id: dict[str, str] = {}
    for task_type in sorted(targets_by_task):
        split_by_id.update(_assign_task_records(records_by_task[task_type], targets_by_task[task_type], seed, task_type))

    output: list[dict[str, Any]] = []
    for record in records:
        copied = copy.deepcopy(record)
        metadata = copied.setdefault("metadata", {})
        legacy_split = metadata.get("split")
        metadata["legacy_split"] = legacy_split
        metadata["split"] = split_by_id[copied["id"]]
        metadata["split_strategy"] = SPLIT_STRATEGY
        metadata["split_seed"] = seed
        metadata["domain_bucket"] = domain_bucket_for(str(copied.get("domain", "")))
        output.append(copied)
    return output
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_assign_stratified_splits.py' -v
```

Expected: PASS.

---

### Task 3: CLI And Output File Generation

**Files:**
- Modify: `scripts/assign_stratified_splits.py`
- Modify: `tests/test_assign_stratified_splits.py`

- [ ] **Step 1: Add failing CLI smoke test**

Add this test to `tests/test_assign_stratified_splits.py`:

```python
    def test_main_writes_output_jsonl(self):
        import tempfile
        from pathlib import Path
        from scripts.assign_stratified_splits import main

        records = [self._record(index, "skill_learning", "mathematics") for index in range(1, 201)]
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.jsonl"
            output_path = Path(tmpdir) / "output.jsonl"
            with input_path.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

            exit_code = main([
                "--input", str(input_path),
                "--output", str(output_path),
                "--seed", "11",
                "--task-target-json", '{"skill_learning":{"train":160,"dev":20,"test":20}}',
            ])

            self.assertEqual(exit_code, 0)
            written = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(written), 200)
            self.assertEqual(Counter(record["metadata"]["split"] for record in written), {"train": 160, "dev": 20, "test": 20})
```

Also import `json` at the top:

```python
import json
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_assign_stratified_splits.py' -v
```

Expected: FAIL because `main()` does not accept argv or write output.

- [ ] **Step 3: Implement CLI**

Add to `scripts/assign_stratified_splits.py`:

```python

def parse_task_targets(value: str | None) -> dict[str, dict[str, int]] | None:
    if value is None:
        return None
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("task target JSON must be an object")
    targets: dict[str, dict[str, int]] = {}
    for task_type, split_targets in parsed.items():
        if not isinstance(split_targets, dict):
            raise ValueError(f"targets for {task_type} must be an object")
        targets[str(task_type)] = {str(split): int(count) for split, count in split_targets.items()}
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assign deterministic stratified splits to task JSONL records")
    parser.add_argument("--input", type=Path, default=Path("data/tasks.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--task-target-json", help="Override task split targets for tests or custom splits")
    args = parser.parse_args(argv)

    records = load_jsonl(args.input)
    output = assign_stratified_splits(
        records,
        seed=args.seed,
        task_split_targets=parse_task_targets(args.task_target_json),
    )
    write_jsonl(args.output, output)
    print(f"wrote stratified records: {len(output)}", flush=True)
    print(f"output: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run focused tests**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_assign_stratified_splits.py' -v
```

Expected: PASS.

---

### Task 4: Generate Stratified Task And PPO Files

**Files:**
- Generated: `data/tasks.stratified.jsonl`
- Generated: `data/ppo_train.stratified.jsonl`
- Generated: `data/ppo_dev.stratified.jsonl`
- Generated: `data/ppo_test.stratified.jsonl`
- Modify: `docs/gpu_commands_current.md`

- [ ] **Step 1: Run all unit tests before data generation**

Run:

```bash
python3 -m unittest discover -s tests -v
```

Expected: PASS.

- [ ] **Step 2: Generate stratified task file**

Run:

```bash
python3 scripts/assign_stratified_splits.py --input data/tasks.jsonl --output data/tasks.stratified.jsonl --seed 20260527
```

Expected output includes:

```text
wrote stratified records: 500
output: data/tasks.stratified.jsonl
```

- [ ] **Step 3: Validate stratified task file**

Run:

```bash
python3 scripts/validate_tasks.py data/tasks.stratified.jsonl
```

Expected:

```text
validation passed: 500 records
```

- [ ] **Step 4: Build stratified PPO files**

Run:

```bash
python3 scripts/build_ppo_dataset.py --input data/tasks.stratified.jsonl --output data/ppo_train.stratified.jsonl --split train
python3 scripts/build_ppo_dataset.py --input data/tasks.stratified.jsonl --output data/ppo_dev.stratified.jsonl --split dev
python3 scripts/build_ppo_dataset.py --input data/tasks.stratified.jsonl --output data/ppo_test.stratified.jsonl --split test
```

Expected: commands exit 0 and create the three output files.

- [ ] **Step 5: Check split distribution**

Run:

```bash
python3 - <<'PY'
import json, collections
from pathlib import Path
records=[json.loads(l) for l in Path('data/tasks.stratified.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
for field in ['task_type','domain_bucket','difficulty']:
    print('\nFIELD', field)
    for split in ['train','dev','test']:
        print(split, dict(collections.Counter(r['metadata'].get(field, r.get(field)) for r in records if r['metadata']['split']==split)))
PY
```

Expected: `task_type` exactly matches target quotas; domain buckets and difficulty are visibly closer across dev/test than the legacy split.

- [ ] **Step 6: Update GPU command document for next evaluation**

Replace `docs/gpu_commands_current.md` with commands that evaluate baseline on `data/ppo_dev.stratified.jsonl` and `data/ppo_test.stratified.jsonl`. Use the same offline local-model command style already present in the file, but change output directories to:

```text
data/eval_rollouts_state_256_stratified_dev/iter_006.jsonl
data/test_rollouts_state_256_stratified/iter_006.jsonl
```

Include summary and audit commands for both files:

```bash
python3 scripts/summarize_rollouts.py data/eval_rollouts_state_256_stratified_dev/iter_006.jsonl --examples 1
python3 scripts/audit_rollouts.py data/eval_rollouts_state_256_stratified_dev/iter_006.jsonl --env data/ppo_dev.stratified.jsonl
python3 scripts/summarize_rollouts.py data/test_rollouts_state_256_stratified/iter_006.jsonl --examples 1
python3 scripts/audit_rollouts.py data/test_rollouts_state_256_stratified/iter_006.jsonl --env data/ppo_test.stratified.jsonl
```

---

### Task 5: Final Verification

**Files:**
- Verify all changed and generated files.

- [ ] **Step 1: Run full tests**

Run:

```bash
python3 -m unittest discover -s tests -v
```

Expected: PASS.

- [ ] **Step 2: Compile changed scripts**

Run:

```bash
python3 -m py_compile scripts/assign_stratified_splits.py scripts/build_ppo_dataset.py scripts/validate_tasks.py
```

Expected: command exits 0.

- [ ] **Step 3: Validate generated task file again**

Run:

```bash
python3 scripts/validate_tasks.py data/tasks.stratified.jsonl
```

Expected:

```text
validation passed: 500 records
```

- [ ] **Step 4: Confirm generated PPO counts**

Run:

```bash
python3 - <<'PY'
import json
from pathlib import Path
for path in ['data/ppo_train.stratified.jsonl','data/ppo_dev.stratified.jsonl','data/ppo_test.stratified.jsonl']:
    count=sum(1 for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip())
    print(path, count)
PY
```

Expected:

```text
data/ppo_train.stratified.jsonl 400
data/ppo_dev.stratified.jsonl 50
data/ppo_test.stratified.jsonl 50
```

- [ ] **Step 5: Record completion summary**

In the final response, report:

```text
- scripts/assign_stratified_splits.py added
- tests/test_assign_stratified_splits.py added
- data/tasks.stratified.jsonl generated and validated
- stratified PPO split files generated
- docs/gpu_commands_current.md updated for stratified baseline evaluation
- test and validation command results
```
