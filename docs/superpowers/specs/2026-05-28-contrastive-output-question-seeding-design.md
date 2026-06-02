# Contrastive Output Question Seeding Design

## Problem

The first behavior-seeding update used only positive template rows. It raised askable output coverage slightly on dev but not test, and it degraded main reward. The likely issue is that all-positive template data does not teach the policy what to avoid: late-turn repeated profile questions remain likely, and the output-spec behavior is too narrow.

## Goal

Build a mixed contrastive dataset that preserves profile-question ability while explicitly discouraging late repeated profile questions and encouraging diverse output-specification questions.

## Approach

Generate precomputed training rows with three row types:

- `positive_profile`: good profile questions in early turns, preferably from existing real policy rollouts when available, otherwise from rule templates.
- `positive_output_spec`: diverse questions about plan granularity, output format, deliverable form, practice outputs, exam tracking, or evaluation criteria in late turns.
- `negative_repeat_profile`: late-turn prompts paired with repeated profile questions that should be pushed down using negative raw rewards.

Rows are compatible with `scripts/train_precomputed_ppo.py`. Training should use `--advantage-mode raw`, so positive rows increase response probability and negative rows decrease it.

## Data Inputs

Primary environment input:

```text
data/ppo_train.stratified.askable.jsonl
```

Optional real rollout source for profile positives:

```text
data/rollouts_state_256/iter_005.jsonl
```

Only clean new profile turns are reused from real rollout files.

## Evaluation

After one conservative update, evaluate on askable dev/test. Success requires askable output coverage to improve on both dev and test without lowering binary reward or increasing late repeat/no-evidence metrics.
