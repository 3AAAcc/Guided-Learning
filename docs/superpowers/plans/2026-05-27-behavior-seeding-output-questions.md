# Behavior Seeding Output Questions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate targeted behavior-seeding demonstrations that teach the policy to ask output-specification questions in late turns.

**Architecture:** Add a focused generator script that consumes existing PPO environment JSONL, builds rollout-like trajectories with early profile turns and late askable-output turns, and writes both rollouts and precomputed training rows. Reuse `build_policy_prompt`, `EvidenceRewardState`, and `build_verl_rows` so the output matches the existing training path.

**Tech Stack:** Python 3 standard library, existing JSONL utilities, unittest, current local Qwen training script.

---

## File Structure

- Create `scripts/build_behavior_seed_data.py`: deterministic trajectory and training-row generator.
- Create `tests/test_behavior_seed_data.py`: unit tests for evidence selection, question templates, rollout shape, and row conversion.
- Modify `docs/gpu_commands_current.md`: one-line GPU commands for conservative behavior-seeding update plus dev/test evaluation.
- Modify `docs/training/experiment_log.md`: record generated data and intended evaluation.

### Task 1: Add Failing Tests For Behavior Seed Generation

**Files:**
- Create: `tests/test_behavior_seed_data.py`
- Create: `scripts/build_behavior_seed_data.py`

- [ ] **Step 1: Write failing tests**

Create tests that import `build_seed_rollout`, `select_seed_evidence`, and `question_for_evidence`. The tests must assert that selection returns three profile items followed by two askable output preference items, that askable questions mention format/granularity/evaluation/deliverable concepts, and that generated training rows contain five positive responses.

- [ ] **Step 2: Run RED check**

Run: `python3 -m unittest discover -s tests -p 'test_behavior_seed_data.py' -v`

Expected: import failure because `scripts.build_behavior_seed_data` does not exist.

### Task 2: Implement Behavior Seed Generator

**Files:**
- Create: `scripts/build_behavior_seed_data.py`

- [ ] **Step 1: Implement evidence selection**

Select profile evidence by priority keys: `prior_knowledge`, `learning_goal`, `time_budget`, `constraints`, `learning_preference`, `learner_background`, then any remaining profile fields. Select askable output preferences by priority keys: `plan_granularity`, `format_preference`, `deliverable_preference`, `evaluation_preference`, then any remaining askable preferences.

- [ ] **Step 2: Implement question templates**

For profile evidence, generate non-leaking questions based on the evidence key. For askable output preferences, generate explicit output-specification questions such as plan granularity, table/list format, deliverable form, and self-test/evaluation criteria.

- [ ] **Step 3: Implement rollout construction**

For each turn, call `build_policy_prompt()` with current history and covered evidence state, ask the template question, answer with the selected evidence text, score with `EvidenceRewardState(reward_mode="shaped")`, and append a normal rollout turn.

- [ ] **Step 4: Implement CLI outputs**

Arguments: `--input`, `--rollout-output`, `--rows-output`, `--limit`, `--max-turns`. Write rollout JSONL and per-turn rows using `build_verl_rows()`.

- [ ] **Step 5: Run GREEN check**

Run: `python3 -m unittest discover -s tests -p 'test_behavior_seed_data.py' -v`

Expected: all behavior seed tests pass.

### Task 3: Generate Seed Data And Update GPU Commands

**Files:**
- Create: `data/behavior_seed/askable_train_seed_rollouts.jsonl`
- Create: `data/behavior_seed/askable_train_seed_rows.jsonl`
- Modify: `docs/gpu_commands_current.md`
- Modify: `docs/training/experiment_log.md`

- [ ] **Step 1: Generate data**

Run: `python3 scripts/build_behavior_seed_data.py --input data/ppo_train.stratified.askable.jsonl --rollout-output data/behavior_seed/askable_train_seed_rollouts.jsonl --rows-output data/behavior_seed/askable_train_seed_rows.jsonl`

Expected: 400 rollout records and 2000 training rows.

- [ ] **Step 2: Inspect generated rows**

Check that turn 4 and 5 rows are askable output preference questions and reward score is positive.

- [ ] **Step 3: Update GPU commands**

Write commands for one conservative update from `checkpoints/pig_qwen7b_state_256/iter_006` to `checkpoints/pig_qwen7b_behavior_seed_askable/iter_007`, using `--advantage-mode raw`, low learning rate, and then evaluate askable dev/test.

### Task 4: Final Verification

**Files:** all changed files.

- [ ] **Step 1: Run all tests**

Run: `python3 -m unittest discover -s tests -v`

Expected: all tests pass.

- [ ] **Step 2: Compile changed script**

Run: `python3 -m py_compile scripts/build_behavior_seed_data.py`

Expected: exit code 0.

- [ ] **Step 3: Count generated artifacts**

Run a JSONL count check for rollout and row files.

Expected: 400 rollouts and 2000 rows.

- [ ] **Step 4: Report completion**

Report files changed, verification results, and that GPU commands are ready.
