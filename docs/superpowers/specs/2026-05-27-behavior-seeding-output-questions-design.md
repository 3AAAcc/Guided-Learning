# Behavior Seeding For Output Questions Design

## Problem

The askable output preference environment confirmed that the current Qwen 7B policy almost never asks output-specification questions. Askable output preference coverage stayed at 1.5% on dev and 3.0% on test. This means the desired behavior is not reliably present in the policy's current action distribution, so direct RL has little positive signal to amplify.

## Goal

Create a targeted behavior-seeding dataset that teaches the policy a narrow multi-turn pattern: gather core learner profile information in early turns, then switch to output specification questions in late turns. The immediate goal is not to prove final quality; it is to inject the missing behavior into the policy support set so later RL can optimize it.

## Approach

Generate deterministic demonstration trajectories from `data/ppo_train.stratified.askable.jsonl`. For each environment, construct five turns using existing policy prompts and evidence state:

1. ask one useful profile question;
2. ask another profile question;
3. ask another profile question;
4. ask an askable output preference question;
5. ask another askable output preference question.

The generated assistant questions are templates keyed by evidence type. Oracle answers are the hidden evidence texts. Rewards are computed with the existing `EvidenceRewardState`, so the output can be audited and formatted like normal rollouts.

## Data Products

The generator writes:

- rollout-like JSONL with prompts, questions, answers, evidence indices, rewards, and episode summaries;
- per-turn training rows compatible with `scripts/train_precomputed_ppo.py`.

Training should use `--advantage-mode raw` because all seed rows are positive demonstrations. Normalized advantages would collapse if rewards are constant.

## Safety Boundaries

The prompts seen by the policy must not contain hidden evidence values. Hidden evidence appears only in simulated user answers, as it does in normal rollout histories after the assistant asks a question.

No full training run is launched automatically. GPU commands are written separately for one conservative behavior-seeding update and dev/test evaluation.
