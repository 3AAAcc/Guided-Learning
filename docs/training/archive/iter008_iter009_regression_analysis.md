# iter_008 vs iter_009 Regression Analysis

This note analyzes why the second `covered-evidence-v3` precomputed PPO-style update regressed.

## Compared Artifacts

```text
before dev: data/eval_rollouts_contrastive_v4_v3state_update_dev/iter_008.jsonl
after dev:  data/eval_rollouts_contrastive_v4_v3state_update2_dev/iter_009.jsonl
before test: data/test_rollouts_contrastive_v4_v3state_update/iter_008.jsonl
after test:  data/test_rollouts_contrastive_v4_v3state_update2/iter_009.jsonl
training rows for iter_009: data/verl_contrastive_v4_v3state_update_train_400/iter_008.jsonl
training env: data/ppo_train.stratified.askable.jsonl
```

Analysis command shape:

```bash
python3 scripts/compare_rollout_regressions.py --before BEFORE.jsonl --after AFTER.jsonl --env EVAL_ENV.jsonl --training-rows data/verl_contrastive_v4_v3state_update_train_400/iter_008.jsonl --training-env data/ppo_train.stratified.askable.jsonl --examples 5
```

## Rollout Regression Summary

Dev:

```text
worsened_pos_to_neg: 24
improved_neg_to_pos: 17
same_negative: 12
worsened_by_turn: {2: 1, 3: 5, 4: 6, 5: 12}
worsened repeated labels: 学习偏好=12, 学习目标=9, 学习限制=3, no_evidence=3
worsened repeated kinds: profile_field=27, askable_output_preference=3, no_evidence=3
```

Test:

```text
worsened_pos_to_neg: 21
improved_neg_to_pos: 16
same_negative: 8
worsened_by_turn: {3: 3, 4: 8, 5: 10}
worsened repeated labels: 学习偏好=12, 学习目标=6, 学习限制=2, no_evidence=1
worsened repeated kinds: profile_field=21, askable_output_preference=3, no_evidence=1
```

The regression is concentrated in late turns, especially turns 4-5. It is not caused by oracle fallback or prompt-state overlap. The failing slots are mostly broad profile slots, especially `学习偏好` and `学习目标`.

## Training Row Reinforcement Audit

The second update used 2000 rows from the 400-record train rollout. Reward distribution:

```text
reward_counts: 1.0=1801, -0.2=179, -0.5=20
turn 4: 1.0=336, -0.2=57, -0.5=7
turn 5: 1.0=321, -0.2=72, -0.5=7
```

The critical issue is that `mixed_new_repeated` rows still receive `reward_score=1.0`. In the iter_009 training rows, mixed positive rows repeated these labels most often:

```text
学习偏好: 71
学习目标: 69
可投入时间: 25
学习限制: 24
已有基础: 14
```

Those same broad profile labels are the dominant regression labels on dev/test. This strongly suggests that the second update reinforced questions that captured one new evidence item while still leaning on already-covered broad profile semantics.

## Qualitative Pattern

The prompt state did expose uncovered output-preference labels, but iter_009 often phrased output-related questions through profile language:

```text
希望通过哪些具体活动来实现这些目标？
希望通过哪种形式的练习来提高能力？
希望达到什么具体沟通水平？
```

These questions can look useful to a human, but the oracle/reward schema often maps them back to already-covered `学习偏好` or `学习目标`. By contrast, stronger iter_008 questions more directly asked for output format, self-test/evaluation standard, or practice deliverable/check method.

## Root Cause

`iter_009` did not fail because `covered-evidence-v3` stopped working. It failed because the second update used a reward/row-selection signal that was too coarse:

1. `raw` advantage directly treats `reward_score=1.0` as positive gradient.
2. Mixed positive rows with repeated broad profile slots receive the same positive reward as clean-new rows.
3. Repeat-only rows are much fewer and only carry `-0.2`, so they are too weak to counter the positive mixed-row pressure.
4. The resulting policy asks more questions with ambiguous output/profile wording, causing dev/test turns to move from clean or mixed positive into repeat-only.

## Decision

Keep `iter_008` as the current best checkpoint and reject `iter_009`. Do not continue GPU training until the next update changes the row selection or reward transformation.

Current best configuration remains:

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v3
reward_evidence_scope: all
profile_granularity: field
output_evidence_mode: askable
```

## Recommended Next CPU Work

Before any new GPU update, build a filtered training-row audit or dry-run dataset that removes or downweights risky rows:

1. Drop `mixed_new_repeated` rows when the repeated label is `学习偏好` or `学习目标`.
2. Compare remaining positive output-preference coverage against the original 2000 rows.
3. Consider `centered` or custom advantages so repeat-only rows have stronger relative pressure than `-0.2` under raw reward.
4. Only issue a GPU command after the candidate row set has enough direct output-preference positives and fewer broad-profile mixed positives.
