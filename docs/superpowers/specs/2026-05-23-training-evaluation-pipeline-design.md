# Training and Evaluation Pipeline Design

Date: 2026-05-23

## Goal

Build the second-stage pipeline needed before model fine-tuning: convert the existing education DOLOMITES-style task records into explicit/implicit RL environments, generate or ingest proactive clarification dialogues, label evidence-sentence rewards, and evaluate final educational answers against checklist requirements.

## Current Input

The source dataset is `data/tasks.jsonl`. Each record already includes:

- visible information: `o` and `i`
- hidden information: `p`, `s`, `profile_fields`, and `output_requirements`
- split metadata: `metadata.split` with `train`, `dev`, or `test`

The existing split should be preserved. `train` is for training data generation and model updates, `dev` is for prompt and reward tuning, and `test` is reserved for final evaluation.

## Artifacts

The pipeline will produce three JSONL artifacts:

- `data/rl_environments.jsonl`: one environment per task, with `visible`, `hidden`, and evidence items.
- `data/dialogues.jsonl`: simulated multi-turn clarification trajectories.
- `data/rewards.jsonl`: per-turn evidence indices, binary rewards, and coverage labels.

Evaluation can be run against a JSONL file of final answers and emits a JSON summary with checklist coverage metrics.

## Components

### `scripts/prepare_rl_data.py`

Reads task records and writes RL environment records. Each output record contains:

- `id`, `task_type`, `domain`, `difficulty`, `split`
- `visible`: `{ "objective": o, "user_input": i }`
- `hidden`: `{ "profile": p, "output_spec": s }`
- `evidence_items`: indexed evidence units from `profile_fields` and `output_requirements`

Evidence items keep `index`, `kind`, `key`, and `text`. The index is stable within each environment and is used by reward labeling.

### `scripts/simulate_dialogues.py`

Generates a simple deterministic local dialogue by default, and leaves room for an OpenAI-compatible API mode later. Local mode asks targeted questions based on hidden profile fields and lets the oracle answer with the exact hidden field value. This is sufficient for validating downstream reward and evaluation code without spending API calls.

Each dialogue record contains:

- task metadata
- `visible`
- `turns`, each with `question`, `answer`, and `source_evidence_indices`
- `stopped`

### `scripts/label_rewards.py`

Labels each dialogue turn against the environment evidence items. The default rule is exact substring matching between the oracle answer and evidence text, plus use of any existing `source_evidence_indices` emitted by the simulator. A turn receives reward `1` if at least one evidence index is covered; otherwise `0`.

The script also computes covered profile fields and output requirements for each dialogue.

### `scripts/evaluate_outputs.py`

Evaluates final answers against `output_requirements`. The first implementation is deterministic and local: a requirement is covered when either the exact requirement text or a normalized core phrase appears in the final answer. This provides a cheap baseline metric before adding an LLM judge.

## Testing

Unit tests will cover pure helper behavior:

- environment construction preserves visibility and creates indexed evidence
- local dialogue generation respects turn limits and references hidden fields
- reward labeling assigns binary rewards and coverage
- answer evaluation computes per-record and aggregate checklist coverage

Existing dataset validation remains unchanged and should still pass.
