# Drop Broad Mixed Single Update Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and audit a `drop_broad_mixed` training-row candidate from `iter_008`, document the analysis, then prepare exactly one conservative GPU update command if the CPU gate passes.

**Architecture:** Keep the workflow serial and evidence-driven. CPU tasks generate filtered JSONL rows, audit reward/slot distributions, and update documentation; only after those checks pass should `docs/gpu_commands_current.md` be overwritten with the current GPU commands for one update from `iter_008`.

**Tech Stack:** Python JSONL scripts, existing `unittest` suite, existing precomputed PPO trainer, local GPU-side Qwen checkpoints and rollout scripts.

---

### Task 1: Generate The Filtered Candidate Rows

**Files:**
- Modify: `scripts/filter_training_rows.py`
- Test: `tests/test_filter_training_rows.py`
- Create: `data/verl_contrastive_v4_v3state_update_train_400/iter_008.drop_broad_mixed.jsonl`
- Create: `data/analysis/iter008_drop_broad_mixed_rows_summary.json`

- [ ] **Step 1: Write the failing test for candidate row writing**

Add this test to `tests/test_filter_training_rows.py`:

```python
def test_write_candidate_rows_outputs_selected_strategy_jsonl(self):
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        rows = [
            row("clean", 1.0, 3, new=[2]),
            row("risky_mixed", 1.0, 4, new=[2], repeated=[0]),
            row("negative", -0.2, 5, repeated=[1]),
        ]

        written = write_candidate_rows(
            rows,
            [sample_env()],
            strategy="drop_broad_mixed",
            output_path=output_dir / "candidate.jsonl",
        )

        loaded = load_jsonl(output_dir / "candidate.jsonl")
        self.assertEqual(written, 2)
        self.assertEqual([item["response"] for item in loaded], ["clean", "negative"])
```

Also add these imports at the top of the same file:

```python
import tempfile
from pathlib import Path

from scripts.pipeline_utils import load_jsonl
from scripts.filter_training_rows import write_candidate_rows
```

- [ ] **Step 2: Run the focused test and verify it fails**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_filter_training_rows.py' -v
```

Expected: fail with `ImportError` or `AttributeError` for missing `write_candidate_rows`.

- [ ] **Step 3: Implement `write_candidate_rows`**

Add this function to `scripts/filter_training_rows.py`:

```python
def write_candidate_rows(
    rows: list[dict[str, Any]],
    environments: list[dict[str, Any]],
    strategy: str,
    output_path: Path,
    mixed_reward: float = 0.5,
    risky_repeated_labels: tuple[str, ...] = DEFAULT_RISKY_REPEATED_LABELS,
) -> int:
    candidate_rows = build_candidate_rows(
        rows,
        environments,
        strategy=strategy,
        mixed_reward=mixed_reward,
        risky_repeated_labels=risky_repeated_labels,
    )
    write_jsonl(output_path, candidate_rows)
    return len(candidate_rows)
```

- [ ] **Step 4: Run the focused test and verify it passes**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_filter_training_rows.py' -v
```

Expected: all tests in `test_filter_training_rows.py` pass.

- [ ] **Step 5: Generate the real candidate JSONL and report**

Run:

```bash
python3 scripts/filter_training_rows.py --input data/verl_contrastive_v4_v3state_update_train_400/iter_008.jsonl --env data/ppo_train.stratified.askable.jsonl --mixed-reward 0.5 --output-report data/analysis/iter008_drop_broad_mixed_rows_summary.json --write-candidates-dir data/analysis/iter008_filter_candidates --json
```

Then copy or move only the selected candidate to the canonical path:

```bash
cp data/analysis/iter008_filter_candidates/drop_broad_mixed.jsonl data/verl_contrastive_v4_v3state_update_train_400/iter_008.drop_broad_mixed.jsonl
```

Expected:

```text
data/verl_contrastive_v4_v3state_update_train_400/iter_008.drop_broad_mixed.jsonl exists
data/analysis/iter008_drop_broad_mixed_rows_summary.json exists
```

### Task 2: Add A CPU Gate For Candidate Acceptability

**Files:**
- Modify: `scripts/filter_training_rows.py`
- Test: `tests/test_filter_training_rows.py`
- Modify: `docs/training/archive/iter008_train_row_filter_candidate_analysis.md`
- Modify: `docs/training/experiment_log.md`

- [ ] **Step 1: Write the failing test for gate evaluation**

Add this test to `tests/test_filter_training_rows.py`:

```python
def test_evaluate_candidate_gate_accepts_drop_broad_mixed_shape(self):
    summary = {
        "rows": 1867,
        "risky_mixed_positive_rows": 0,
        "late_positive_rows": 586,
        "positive_new_output_labels": {
            "plan_granularity": 251,
            "evaluation_preference": 205,
            "format_preference": 121,
        },
    }

    result = evaluate_candidate_gate(summary)

    self.assertTrue(result["passed"])
    self.assertEqual(result["failed_checks"], [])
```

Also import:

```python
from scripts.filter_training_rows import evaluate_candidate_gate
```

- [ ] **Step 2: Run the focused test and verify it fails**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_filter_training_rows.py' -v
```

Expected: fail because `evaluate_candidate_gate` is missing.

- [ ] **Step 3: Implement `evaluate_candidate_gate`**

Add this function to `scripts/filter_training_rows.py`:

```python
def evaluate_candidate_gate(summary: dict[str, Any]) -> dict[str, Any]:
    failed_checks: list[str] = []
    if int(summary.get("rows", 0)) < 1800:
        failed_checks.append("rows_lt_1800")
    if int(summary.get("risky_mixed_positive_rows", 0)) != 0:
        failed_checks.append("risky_mixed_positive_rows_not_zero")
    if int(summary.get("late_positive_rows", 0)) < 550:
        failed_checks.append("late_positive_rows_lt_550")
    output_labels = summary.get("positive_new_output_labels", {})
    if not isinstance(output_labels, dict):
        failed_checks.append("missing_positive_new_output_labels")
    else:
        required = {
            "plan_granularity": 200,
            "evaluation_preference": 180,
            "format_preference": 100,
        }
        for label, minimum in required.items():
            if int(output_labels.get(label, 0)) < minimum:
                failed_checks.append(f"{label}_lt_{minimum}")
    return {"passed": not failed_checks, "failed_checks": failed_checks}
```

- [ ] **Step 4: Include gate results in JSON report**

In `build_candidate_report`, after each candidate summary is built, add:

```python
summary["gate"] = evaluate_candidate_gate(summary)
```

Expected for `drop_broad_mixed` on the real report:

```text
passed=true
failed_checks=[]
```

- [ ] **Step 5: Update analysis documentation**

Append to `docs/training/archive/iter008_train_row_filter_candidate_analysis.md`:

```markdown
## CPU Gate Result

`drop_broad_mixed` passes the CPU gate:

```text
rows >= 1800
risky_mixed_positive_rows == 0
late_positive_rows >= 550
plan_granularity >= 200
evaluation_preference >= 180
format_preference >= 100
```

This permits preparing one GPU update command, but does not itself prove the update will improve dev/test.
```

Also append a one-paragraph summary to `docs/training/experiment_log.md` under section 25.

### Task 3: Prepare The GPU Command File For One Conservative Update

**Files:**
- Modify: `docs/gpu_commands_current.md`
- Modify: `scripts/run_current_gpu_job.sh`
- Test: `tests/test_gpu_current_job_script.py`

- [ ] **Step 1: Write the failing test for the current GPU workflow**

Add a test to `tests/test_gpu_current_job_script.py` that asserts:

```python
def test_script_uses_drop_broad_mixed_iter008_update(self):
    script = Path("scripts/run_current_gpu_job.sh").read_text(encoding="utf-8")

    self.assertIn("iter_008.drop_broad_mixed.jsonl", script)
    self.assertIn("pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_update", script)
    self.assertIn("learning-rate 5e-9", script)
    self.assertIn("covered-evidence-v3", script)
```

- [ ] **Step 2: Run the focused GPU script test and verify it fails**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_gpu_current_job_script.py' -v
```

Expected: fail because the GPU script still points to the old idle or previous workflow.

- [ ] **Step 3: Update `scripts/run_current_gpu_job.sh`**

Set the script to perform exactly one GPU round:

```bash
python3 scripts/train_precomputed_ppo.py --input data/verl_contrastive_v4_v3state_update_train_400/iter_008.drop_broad_mixed.jsonl --model-path checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008 --output-dir checkpoints/pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_update/iter_009 --batch-size 1 --epochs 1 --learning-rate 5e-9 --clip-range 0.2 --kl-coef 0.02 --device cuda:0 --torch-dtype bfloat16 --gradient-checkpointing --advantage-mode raw --shuffle-seed 20260529
python3 scripts/generate_rollout_batch.py --input data/ppo_dev.stratified.askable.jsonl --output-dir data/eval_rollouts_contrastive_v4_v3state_drop_broad_mixed_dev --iteration 9 --policy qwen --model-path checkpoints/pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_update/iter_009 --oracle local-model --oracle-model-path models/Qwen2.5-72B-Instruct --max-turns 5 --reward-mode shaped --reward-evidence-scope all --output-evidence-mode askable --policy-state-mode covered-evidence-v3 --resume
python3 scripts/summarize_rollouts.py data/eval_rollouts_contrastive_v4_v3state_drop_broad_mixed_dev/iter_009.jsonl --examples 3
python3 scripts/audit_rollouts.py data/eval_rollouts_contrastive_v4_v3state_drop_broad_mixed_dev/iter_009.jsonl --env data/ppo_dev.stratified.askable.jsonl
```

Keep every command one line. Do not include test rollout yet.

- [ ] **Step 4: Update `docs/gpu_commands_current.md`**

Overwrite the file so it contains only the current round:

```markdown
# GPU Commands Current

Run this on the offline GPU machine:

```bash
bash scripts/run_current_gpu_job.sh
```

Purpose: one conservative `drop_broad_mixed` update from `iter_008`, followed by dev-only evaluation with `covered-evidence-v3`.
```

- [ ] **Step 5: Verify shell syntax and focused tests**

Run:

```bash
bash -n scripts/run_current_gpu_job.sh
python3 -m unittest discover -s tests -p 'test_gpu_current_job_script.py' -v
```

Expected: shell syntax passes and focused tests pass.

### Task 4: Record The GPU Result After The User Runs It

**Files:**
- Modify: `docs/training/experiment_log.md`
- Modify: `docs/training/archive/iter008_train_row_filter_candidate_analysis.md`
- Modify: `docs/gpu_commands_current.md`

- [ ] **Step 1: Collect result files after GPU run**

After the user runs the command on the GPU machine, inspect:

```bash
python3 scripts/summarize_rollouts.py data/eval_rollouts_contrastive_v4_v3state_drop_broad_mixed_dev/iter_009.jsonl --examples 3
python3 scripts/audit_rollouts.py data/eval_rollouts_contrastive_v4_v3state_drop_broad_mixed_dev/iter_009.jsonl --env data/ppo_dev.stratified.askable.jsonl
```

- [ ] **Step 2: Apply the dev acceptance rule**

Accept for test evaluation only if all are true against `iter_008 dev`:

```text
mean_binary_reward_per_turn >= 0.8840
mean_reward_sum >= 4.2920
repeat_only_turns <= 27
late_repeat_only_turns <= 20
no_evidence_turns <= 2
late_no_evidence_turns <= 2
mean_output_evidence_coverage >= 0.4900
```

- [ ] **Step 3: If dev passes, prepare test-only GPU command**

Overwrite `docs/gpu_commands_current.md` with:

```bash
python3 scripts/generate_rollout_batch.py --input data/ppo_test.stratified.askable.jsonl --output-dir data/test_rollouts_contrastive_v4_v3state_drop_broad_mixed --iteration 9 --policy qwen --model-path checkpoints/pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_update/iter_009 --oracle local-model --oracle-model-path models/Qwen2.5-72B-Instruct --max-turns 5 --reward-mode shaped --reward-evidence-scope all --output-evidence-mode askable --policy-state-mode covered-evidence-v3 --resume
python3 scripts/summarize_rollouts.py data/test_rollouts_contrastive_v4_v3state_drop_broad_mixed/iter_009.jsonl --examples 3
python3 scripts/audit_rollouts.py data/test_rollouts_contrastive_v4_v3state_drop_broad_mixed/iter_009.jsonl --env data/ppo_test.stratified.askable.jsonl
```

- [ ] **Step 4: If dev fails, reject the checkpoint and clear GPU commands**

Overwrite `docs/gpu_commands_current.md` with:

```markdown
# GPU Commands Current

No GPU action is currently required.

Current best checkpoint remains:

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
```
```

- [ ] **Step 5: Record final decision**

Append the result and decision to `docs/training/experiment_log.md`:

```markdown
### 25.1 drop_broad_mixed single-update result

Configuration:

```text
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
training rows: data/verl_contrastive_v4_v3state_update_train_400/iter_008.drop_broad_mixed.jsonl
policy_state_mode: covered-evidence-v3
```

Result:

```text
dev metrics copied from summarize/audit output
```

Decision:

```text
accept for test / reject and keep iter_008
```
```

### Task 5: Final Verification

**Files:**
- Verify all touched files.

- [ ] **Step 1: Run focused tests**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_filter_training_rows.py' -v
python3 -m unittest discover -s tests -p 'test_gpu_current_job_script.py' -v
```

Expected: all focused tests pass.

- [ ] **Step 2: Run full tests**

Run:

```bash
python3 -m unittest discover -s tests -v
```

Expected: all tests pass.

- [ ] **Step 3: Compile changed scripts**

Run:

```bash
python3 -m py_compile scripts/filter_training_rows.py scripts/compare_rollout_regressions.py
bash -n scripts/run_current_gpu_job.sh
```

Expected: all commands exit successfully.

- [ ] **Step 4: Confirm documentation links**

Run:

```bash
rg -n "drop_broad_mixed|iter008_train_row_filter|GPU Commands Current" docs/README.md docs/training/experiment_log.md docs/training/archive/iter008_train_row_filter_candidate_analysis.md docs/gpu_commands_current.md
```

Expected: the plan's analysis and current GPU command state are discoverable from the docs.

