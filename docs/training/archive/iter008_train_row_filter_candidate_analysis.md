# iter_008 Train Row Filter Candidate Analysis

This note records the CPU-only filtering/reweighting experiment for the 400-record `iter_008 + covered-evidence-v3` train rollout rows. No GPU training was started.

## Input

```text
training rows: data/verl_contrastive_v4_v3state_update_train_400/iter_008.jsonl
train env: data/ppo_train.stratified.askable.jsonl
report: data/analysis/iter008_train_row_filter_candidates.json
script: scripts/filter_training_rows.py
```

Command:

```bash
python3 scripts/filter_training_rows.py --input data/verl_contrastive_v4_v3state_update_train_400/iter_008.jsonl --env data/ppo_train.stratified.askable.jsonl --mixed-reward 0.5 --output-report data/analysis/iter008_train_row_filter_candidates.json --json
```

Risk labels were fixed to the two broad profile slots that dominated the `iter_009` regression:

```text
学习偏好
学习目标
```

## Candidate Strategies

### baseline

Original 2000 rows used for the rejected second update.

```text
rows=2000
reward_counts: 1.0=1801, -0.2=179, -0.5=20
category_counts: clean=1587, mixed=214, repeat_only=179, no_evidence=20
late_positive_rows=657
late_negative_rows=143
risky_mixed_positive_rows=133
positive_new_output_labels:
  plan_granularity=266
  evaluation_preference=224
  format_preference=130
  practice_output=71
  deliverable_preference=39
  exam_tracking=28
  remediation_report=18
mixed_positive_repeated_labels:
  学习偏好=71
  学习目标=69
  可投入时间=25
  学习限制=24
```

### drop_broad_mixed

Drop positive mixed rows whose repeated labels include `学习偏好` or `学习目标`.

```text
rows=1867
reward_counts: 1.0=1668, -0.2=179, -0.5=20
category_counts: clean=1587, mixed=81, repeat_only=179, no_evidence=20
late_positive_rows=586
late_negative_rows=143
risky_mixed_positive_rows=0
positive_new_output_labels:
  plan_granularity=251
  evaluation_preference=205
  format_preference=121
  practice_output=57
  deliverable_preference=29
  exam_tracking=25
  remediation_report=17
```

This removes the suspected harmful signal while preserving most rows and most direct output-preference positives. Output-positive counts drop modestly but remain high.

### clean_only_positive

Keep clean-new positive rows and all negative rows; remove all mixed positives.

```text
rows=1786
reward_counts: 1.0=1587, -0.2=179, -0.5=20
category_counts: clean=1587, repeat_only=179, no_evidence=20
late_positive_rows=523
late_negative_rows=143
risky_mixed_positive_rows=0
positive_new_output_labels:
  plan_granularity=241
  evaluation_preference=190
  format_preference=119
  practice_output=54
  deliverable_preference=28
  exam_tracking=25
  remediation_report=17
```

This is cleaner than `drop_broad_mixed`, but it also removes safe mixed positives and cuts late positives more aggressively. It is useful as an ablation, not the first recommended update candidate.

### downweight_mixed

Keep all rows, but set all mixed positive rewards to `0.5`.

```text
rows=2000
reward_counts: 1.0=1587, 0.5=214, -0.2=179, -0.5=20
risky_mixed_positive_rows=133
```

This preserves coverage but still leaves risky broad-profile mixed rows as positive-gradient examples under raw advantage. It is not recommended unless combined with centered/custom advantages.

### downweight_broad_mixed

Keep all rows, but set only risky broad-profile mixed positive rewards to `0.5`.

```text
rows=2000
reward_counts: 1.0=1668, 0.5=133, -0.2=179, -0.5=20
risky_mixed_positive_rows=133
```

This is less destructive than dropping rows, but under the current `advantage_mode=raw`, `0.5` still gives positive gradient to exactly the rows that likely caused the regression. It becomes more attractive only if the next trainer uses centered/custom advantages.

## Recommendation

Use `drop_broad_mixed` as the next candidate if a new GPU update is attempted. It is the most direct intervention against the observed `iter_009` failure mode:

1. It removes all 133 risky mixed positive rows.
2. It preserves 1867/2000 rows.
3. It keeps 586 late positive rows versus baseline 657.
4. It keeps substantial output-preference positive evidence.
5. It does not require changing the PPO trainer or advantage semantics.

`clean_only_positive` should be kept as a stricter ablation. `downweight_broad_mixed` should be considered only together with a non-raw advantage transform where reward `0.5` is not necessarily a positive gradient.

## Next Gate Before GPU

Before writing any GPU command, generate the actual `drop_broad_mixed` candidate JSONL and inspect its reward distribution one more time. If accepted, the GPU experiment should be one single conservative update from `iter_008`, followed by dev evaluation first. The reject rule should be immediate if `repeat_only` or `late_repeat_only` rises over `iter_008`.

## CPU Gate Result

`drop_broad_mixed` passes the CPU gate:

```text
rows >= 1800: 1867
risky_mixed_positive_rows == 0: 0
late_positive_rows >= 550: 586
plan_granularity >= 200: 251
evaluation_preference >= 180: 205
format_preference >= 100: 121
```

Gate result from `data/analysis/iter008_drop_broad_mixed_rows_summary.json`:

```text
passed=true
failed_checks=[]
```

This permits preparing one GPU update command, but does not itself prove the update will improve dev/test. The next action should still be a single conservative update from `iter_008`, evaluated on dev before any test rollout.

## Prepared GPU Command

The current GPU command file now points to a dev-only single update:

```text
docs/gpu_commands_current.md
command: bash scripts/run_current_gpu_job.sh
```

The GPU script trains from `iter_008` with the filtered candidate rows and evaluates dev only. Test evaluation must not be run until dev metrics are reviewed against the acceptance gate.



## GPU Dev Result

The `drop_broad_mixed` candidate was trained once from `iter_008` and evaluated on dev only. It failed the predefined dev acceptance gate and is rejected.

Checkpoint:

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_update/iter_009
```

Dev metrics:

```text
mean_binary_reward_per_turn=0.8800
mean_reward_sum=4.2620
mean_coverage=0.5396
mean_output_evidence_coverage=0.5350
repeat_only_turns=27
late_repeat_only_turns=18
no_evidence_turns=3
late_no_evidence_turns=3
```

Gate comparison:

```text
binary reward: fail
reward sum: fail
repeat-only: pass
late repeat-only: pass
no-evidence: fail
late no-evidence: fail
output coverage: pass
```

Interpretation: removing broad mixed positive rows reduced the specific risk targeted by the CPU filter, but it did not produce a better dev checkpoint. It should not be evaluated on test. Keep `checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008` as the current best rollback point.

Current GPU state:

```text
No GPU action is currently required.
```
