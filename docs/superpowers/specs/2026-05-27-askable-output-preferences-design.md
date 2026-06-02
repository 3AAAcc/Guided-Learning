# Askable Output Preferences Design

## Problem

The current proactive-information-gathering environment treats `output_requirements` as hidden evidence for the question-asking policy. Many `output_requirements` are actually final-answer checklist items, such as including a weekly schedule or a self-test section. These are not naturally answerable user preferences. As a result, the policy receives strong reward from profile questions and almost no reward from output-specification questions.

## Goal

Separate final-answer checklist requirements from user-answerable output preferences. The question-asking policy should be rewarded for asking about output format, granularity, deliverable, and evaluation preferences when those preferences are hidden and answerable by the user.

## Non-Goals

This change does not start PPO training, overwrite `data/tasks.jsonl`, or remove legacy `output_requirements`. It does not implement final-answer generation. It only creates a cleaner environment target for future SFT/RL experiments.

## Data Semantics

`output_requirements` remains the final-answer checklist. It is used to evaluate whether the final generated learning plan contains required sections.

`askable_output_preferences` is a new list of hidden user-answerable preferences. Each item is a small object:

```json
{"key": "plan_granularity", "text": "希望学习计划细化到每日任务。"}
```

These preferences are plausible user-side constraints that affect final output form, not content that the assistant should invent alone.

## Environment Modes

PPO environment building gains `output_evidence_mode`:

- `requirements`: legacy behavior; use `output_requirements` as evidence.
- `askable`: use `askable_output_preferences` as evidence.
- `both`: include both legacy requirements and askable preferences.
- `none`: include no output-side evidence.

The main new experiment should use `askable`.

## Evaluation

Rollout summaries and audits should report askable output preference coverage separately from legacy output requirement coverage. Existing `output_evidence_coverage` should include all output-side evidence in the actual environment, so current summarization remains useful for the active environment.

## First Experiment

Build stratified askable PPO splits from `data/tasks.stratified.jsonl` without changing the original task file. Evaluate the current main candidate on the new dev/test environment before training. If output-side coverage remains low, the next step is targeted SFT trajectory generation. If it rises, the next step is conservative RL with late-turn output preference reward shaping.
