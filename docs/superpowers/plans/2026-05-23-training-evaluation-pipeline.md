# Training and Evaluation Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a local, testable second-stage data pipeline for proactive information-gathering training and evaluation.

**Architecture:** Keep each stage as a small standard-library Python script with importable helper functions and a CLI. The stages communicate through JSONL artifacts so API-based dialogue generation and verl training can be added later without changing the dataset schema.

**Tech Stack:** Python 3 standard library, JSONL, `unittest`, existing task schema.

---

## File Structure

- Create `scripts/pipeline_utils.py`: shared JSONL loading/writing and requirement normalization helpers.
- Create `scripts/prepare_rl_data.py`: convert task records into RL environment records with indexed evidence items.
- Create `scripts/simulate_dialogues.py`: generate deterministic local clarification dialogues from environments.
- Create `scripts/label_rewards.py`: label per-turn evidence rewards and coverage metrics.
- Create `scripts/evaluate_outputs.py`: compute local checklist coverage metrics for final answers.
- Create `tests/test_pipeline.py`: unit tests for all helper functions.
- Create `docs/pipeline.md`: user-facing command guide and artifact schema.

## Task 1: Shared Utilities and Environment Preparation

- [ ] Write failing tests for JSONL helpers, requirement normalization, and environment evidence creation.
- [ ] Implement `scripts/pipeline_utils.py`.
- [ ] Implement `scripts/prepare_rl_data.py`.
- [ ] Run targeted tests and fix failures.

## Task 2: Local Dialogue Simulation

- [ ] Write failing tests for deterministic dialogue generation with turn limits.
- [ ] Implement `scripts/simulate_dialogues.py`.
- [ ] Run targeted tests and fix failures.

## Task 3: Reward Labeling

- [ ] Write failing tests for evidence index matching, binary reward assignment, and coverage fields.
- [ ] Implement `scripts/label_rewards.py`.
- [ ] Run targeted tests and fix failures.

## Task 4: Answer Evaluation

- [ ] Write failing tests for per-record checklist coverage and aggregate summary metrics.
- [ ] Implement `scripts/evaluate_outputs.py`.
- [ ] Run targeted tests and fix failures.

## Task 5: Documentation and End-to-End Verification

- [ ] Write `docs/pipeline.md` with exact commands.
- [ ] Run `python3 -m unittest tests/test_validate_tasks.py tests/test_pipeline.py -v`.
- [ ] Run `python3 scripts/validate_tasks.py data/tasks.jsonl`.
- [ ] Run a small end-to-end smoke pipeline on the dev split with `--limit 3`.
