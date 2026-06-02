# Stratified Split Design

## Goal

Create a reproducible stratified dataset split for evaluation stability without overwriting the legacy split or invalidating historical experiment results.

## Problem

The current dataset has the correct global split size and task-type quotas, but the actual records are contiguous ID blocks inside each task type:

```text
skill_learning: train 1-160, dev 161-180, test 181-200
exam_preparation: train 201-280, dev 281-290, test 291-300
project_based: train 301-380, dev 381-390, test 391-400
diagnosis_remediation: train 401-480, dev 481-490, test 491-500
```

This preserves `task_type` balance but leaves room for dev/test drift in domain and learner profile phrasing. The observed pattern where several methods improve dev but not test is consistent with small-sample noise and split drift. The evaluation logic itself has not shown a clear dev/test mismatch.

## Requirements

- Preserve the current historical split as `metadata.legacy_split`.
- Write a new split to `metadata.split` in a new output file, not in-place.
- Use a fixed seed so the result is deterministic.
- Keep the existing split sizes:
  - train: 400
  - dev: 50
  - test: 50
- Keep the existing task-type quotas:
  - `skill_learning`: 160 / 20 / 20
  - `exam_preparation`: 80 / 10 / 10
  - `project_based`: 80 / 10 / 10
  - `diagnosis_remediation`: 80 / 10 / 10
- Improve dev/test balance over the legacy split for:
  - `task_type`
  - domain bucket
  - difficulty
- Produce PPO split files from the stratified task file using existing builders.
- Keep the old `data/tasks.jsonl`, `data/ppo_dev.jsonl`, and `data/ppo_test.jsonl` untouched.

## Domain Buckets

Use domain buckets rather than raw domains because many raw domains occur only once.

```text
math_science:
  mathematics, applied_mathematics, geometry, statistics, physics, chemistry,
  biology, science, science_experiment

programming_data:
  programming, web_development, data_science, data_analysis,
  python_data_analysis, go_concurrency

language_writing:
  language_learning, writing, english_writing, english_speaking,
  english_grammar, business_writing, essay_writing, chinese_writing

arts_music_design:
  art, art_drawing, art_history, visual_arts, music, music_practice,
  music_theory, design, photography, calligraphy

humanities_social:
  history, literature, chinese_literature, psychology, career_development,
  study_skills

exam_certification:
  domains containing exam, certification, specialty, licensing, or ncre

life_practical:
  cooking, fitness, nutrition, personal_finance, digital_marketing,
  public_speaking, business

other:
  all remaining domains
```

The mapping must be implemented as a pure helper function so tests can validate specific domains.

## Split Algorithm

The script will group records by `task_type`. Each task type is split independently to enforce exact task quotas.

For each task type:

1. Compute each record's stratum key:

   ```text
   domain_bucket + difficulty
   ```

2. Sort records inside each stratum by id, then shuffle with a deterministic seed derived from:

   ```text
   global_seed + task_type + stratum_key
   ```

3. Assign records to `train`, `dev`, and `test` using deficit-based allocation:
   - Maintain remaining target counts for the current task type.
   - Process strata from largest to smallest.
   - For each record in a stratum, choose the split with the largest remaining need after accounting for the split's desired ratio.
   - Break ties deterministically in `train`, `dev`, `test` order only after applying seeded stratum shuffle.

4. Validate exact per-task and global counts at the end.

This is intentionally conservative. It does not attempt complex optimization, but it avoids contiguous ID blocks and reduces obvious distribution drift.

## Output Files

The split script writes:

```text
data/tasks.stratified.jsonl
```

Then existing build scripts produce:

```text
data/ppo_train.stratified.jsonl
data/ppo_dev.stratified.jsonl
data/ppo_test.stratified.jsonl
```

Subslot PPO files are out of scope for the first implementation. They can be produced with the existing `--profile-granularity subslot` flag after the field-granularity stratified split is validated:

```text
data/ppo_dev.stratified_subslot.jsonl
data/ppo_test.stratified_subslot.jsonl
```

## Metadata

Each output task record must contain:

```json
{
  "metadata": {
    "language": "zh",
    "source": "synthetic",
    "legacy_split": "dev",
    "split": "test",
    "split_strategy": "stratified_v1",
    "split_seed": 20260527,
    "domain_bucket": "math_science"
  }
}
```

`legacy_split` is the original input split. `split` is the new active split used by existing build and validation scripts.

## Validation

The implementation must provide tests for:

- domain bucket mapping
- deterministic output with the same seed
- exact global split counts
- exact per-task split counts
- preservation of `legacy_split`
- new metadata fields
- small strata handling

After generation, run:

```bash
python3 scripts/validate_tasks.py data/tasks.stratified.jsonl
python3 scripts/build_ppo_dataset.py --input data/tasks.stratified.jsonl --output data/ppo_train.stratified.jsonl --split train
python3 scripts/build_ppo_dataset.py --input data/tasks.stratified.jsonl --output data/ppo_dev.stratified.jsonl --split dev
python3 scripts/build_ppo_dataset.py --input data/tasks.stratified.jsonl --output data/ppo_test.stratified.jsonl --split test
```

## Evaluation Afterward

Do not train immediately after creating the new split. First rerun baseline evaluation on stratified dev/test:

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence
reward_mode: shaped
reward_evidence_scope: all
profile_granularity: field
```

Then compare previous candidate variants on the same stratified dev/test files. Candidate acceptance should require improvement across multiple folds or at least stable stratified dev/test behavior, not a single dev-only gain.

## Out Of Scope

- Rewriting existing historical rollout files.
- Changing reward logic.
- Training a new checkpoint.
- Deleting or overwriting `data/tasks.jsonl`.
- Replacing `metadata.split` semantics globally.
