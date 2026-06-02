# Contrastive Output Question Seeding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate mixed positive/negative precomputed rows that encourage late output-specification questions and discourage repeated profile questions.

**Architecture:** Add a new generator script that consumes askable PPO environments and optional real rollouts. It writes JSONL rows in the same schema consumed by `train_precomputed_ppo.py`, with explicit row-type metadata and raw positive/negative rewards.

**Tech Stack:** Python 3 standard library, existing JSONL utilities, existing prompt builder, unittest.

---

## File Structure

- Create `scripts/build_contrastive_behavior_data.py`: mixed contrastive row generator.
- Create `tests/test_contrastive_behavior_data.py`: tests for row type counts, negative responses, output question diversity, and optional real profile reuse.
- Modify `scripts/run_current_gpu_job.sh`: current GPU job trains/evaluates the contrastive rows.
- Modify `docs/gpu_commands_current.md`: still points to the single script.
- Modify `docs/training/experiment_log.md`: record generated data and planned evaluation.

## Tasks

1. Write failing tests for `build_contrastive_behavior_data.py`.
2. Implement row generator with row types `positive_profile`, `positive_output_spec`, and `negative_repeat_profile`.
3. Generate `data/behavior_seed/askable_contrastive_rows.jsonl`.
4. Update the single GPU job script to train `checkpoints/pig_qwen7b_contrastive_askable/iter_007` and evaluate askable dev/test.
5. Run full tests, py_compile, data count checks, and log the setup.
