# Contrastive V2 No-Evidence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add negative no-evidence rows to contrastive output-question seeding while keeping total row count stable.

**Architecture:** Extend `scripts/build_contrastive_behavior_data.py` with `build_negative_no_evidence_rows()` and a `--negative-no-evidence-rows-per-env` CLI option. Generate a v2 row file and update the GPU single-entry script to train/evaluate the v2 checkpoint.

**Tech Stack:** Python 3 standard library, unittest, existing PPO row schema.

---

## Tasks

1. Add failing tests for negative no-evidence rows and v2 row-type counts.
2. Implement negative no-evidence row generation and CLI option.
3. Generate `data/behavior_seed/askable_contrastive_v2_rows.jsonl`.
4. Update `scripts/run_current_gpu_job.sh` for `checkpoints/pig_qwen7b_contrastive_v2_askable/iter_007`.
5. Run full tests, compile checks, count checks, and log the setup.
