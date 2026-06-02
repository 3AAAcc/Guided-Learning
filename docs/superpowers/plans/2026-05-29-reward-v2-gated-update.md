# Reward V2 Gated Update Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Add CPU-side tooling for a safer next training candidate: fine-grained shaped rewards, deterministic rollout seeding, rollout relabeling, and multi-dev acceptance gates.

**Architecture:** Keep the current serial rollout/update design. Add `shaped-v2` as a backward-compatible reward mode, relabel existing rollouts into new per-turn rewards without GPU rollout, and evaluate future candidates with aggregated dev metrics before preparing any test command.

**Tech Stack:** Python standard library, existing JSONL helpers, `unittest`, local Hugging Face rollout scripts.

---

### Task 1: Add `shaped-v2` Reward Mode

**Files:**
- Modify: `scripts/reward_model.py`
- Modify: `scripts/rollout_qwen_episode.py`
- Modify: `scripts/generate_rollout_batch.py`
- Modify: `scripts/run_serial_training.py`
- Test: `tests/test_reward_model.py`

- [x] **Step 1: Write failing tests**

Add tests proving `shaped-v2` gives clean new evidence high reward, mixed new+repeat lower reward, broad repeated labels stronger penalty, and no evidence penalty.

- [x] **Step 2: Run test to verify failure**

Run: `python3 -m unittest tests.test_reward_model -v`

- [x] **Step 3: Implement minimal reward-v2 logic**

Add optional `evidence_items` to `EvidenceRewardState`, map indices to labels, support `reward_mode="shaped-v2"`, and expose stable reward components.

- [x] **Step 4: Wire CLI choices**

Allow `shaped-v2` anywhere `reward_mode` is parsed.

- [x] **Step 5: Verify**

Run: `python3 -m unittest tests.test_reward_model -v`

### Task 2: Add Rollout Reward Relabel Tool

**Files:**
- Create: `scripts/relabel_rollout_rewards.py`
- Create: `tests/test_relabel_rollout_rewards.py`

- [x] **Step 1: Write failing tests**

Test that a rollout with clean, mixed, repeat-only, and no-evidence turns is relabeled with `shaped-v2`, preserves prompts/questions/answers, recomputes summary fields, and respects `reward_evidence_scope`.

- [x] **Step 2: Run test to verify failure**

Run: `python3 -m unittest tests.test_relabel_rollout_rewards -v`

- [x] **Step 3: Implement relabel script**

Load rollout JSONL and env JSONL, join by id, replay turns through `EvidenceRewardState`, replace reward fields, update top-level summary, and write JSONL.

- [x] **Step 4: Verify**

Run: `python3 -m unittest tests.test_relabel_rollout_rewards -v`

### Task 3: Add Multi-Dev Gate Tool

**Files:**
- Create: `scripts/evaluate_rollout_gate.py`
- Create: `tests/test_evaluate_rollout_gate.py`

- [x] **Step 1: Write failing tests**

Test aggregation across repeated dev rollout files and comparison against baseline thresholds for binary reward, repeat-only, late repeat-only, no-evidence, late no-evidence, and output coverage.

- [x] **Step 2: Run test to verify failure**

Run: `python3 -m unittest tests.test_evaluate_rollout_gate -v`

- [x] **Step 3: Implement gate script**

Use `summarize_rollouts.summarize_rollout_records`, average rate metrics across candidate runs, average count metrics across runs, compare to baseline metrics, and emit JSON plus readable output.

- [x] **Step 4: Verify**

Run: `python3 -m unittest tests.test_evaluate_rollout_gate -v`

### Task 4: Add Deterministic Rollout Seed Support

**Files:**
- Modify: `scripts/generate_rollout_batch.py`
- Modify: `scripts/rollout_qwen_episode.py`
- Test: `tests/test_generate_rollout_batch.py`
- Test: `tests/test_rollout_episode.py`

- [x] **Step 1: Write failing tests**

Test `--seed` is parsed, stored on output trajectories, and sets Python/Torch random state before generation.

- [x] **Step 2: Run tests to verify failure**

Run: `python3 -m unittest tests.test_generate_rollout_batch tests.test_rollout_episode -v`

- [x] **Step 3: Implement seed plumbing**

Add a small helper that seeds `random` and `torch` when available; call it at rollout batch startup and record `generation_seed`.

- [x] **Step 4: Verify**

Run: `python3 -m unittest tests.test_generate_rollout_batch tests.test_rollout_episode -v`

### Task 5: Document The Chosen Method And Keep GPU Idle

**Files:**
- Modify: `docs/training/experiment_log.md`
- Modify: `docs/training/improve_method.md`
- Modify: `docs/gpu_commands_current.md`
- Modify: `scripts/run_current_gpu_job.sh`

- [x] **Step 1: Update documentation**

Record that the selected next method is `shaped-v2 + centered advantage + on-policy rollout + multi-dev gate`; `5.2` is deferred.

- [x] **Step 2: Keep GPU command idle**

Ensure `docs/gpu_commands_current.md` says no GPU action is currently required.

- [x] **Step 3: Verify**

Run: `bash -n scripts/run_current_gpu_job.sh`

### Task 6: Full Verification

**Files:**
- All changed files

- [x] **Step 1: Run focused tests**

Run all focused test modules added or changed.

- [x] **Step 2: Run full suite**

Run: `python3 -m unittest discover -s tests -v`

- [x] **Step 3: Produce CPU artifact if data exists**

If `data/train_rollouts_contrastive_v4_v3state_update_400/iter_008.jsonl` exists, relabel it to `data/analysis/iter008_train_shaped_v2_rollouts.jsonl` and format candidate rows for inspection. Do not train.

- [x] **Step 4: Final decision**

Report whether CPU tooling is ready and whether a GPU command should be prepared later.
