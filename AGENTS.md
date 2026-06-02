# AGENTS.md

## Project Overview

This project builds a first-stage Chinese education-domain dataset inspired by the DOLOMITES benchmark structure. The research goal is proactive information gathering in educational assistance: when a learner gives an underspecified request, a model should learn to ask for missing learner context before producing a personalized learning plan, exam strategy, project roadmap, or remediation plan.

The base task dataset is complete. The project also contains an offline local-model PPO/RFT prototype for proactive information gathering. Qwen2.5-7B-Instruct is the trainable question-asking policy, and Qwen2.5-72B-Instruct is the fixed local User Oracle on the GPU machine.

## Machine Boundary

The CPU machine and GPU machine are separate. The GPU machine cannot access the internet. All GPU commands must use local models, local data, and offline environment variables when needed.

User-facing GPU command rule:

- Put every command that the user must run on the GPU machine in `docs/gpu_commands_current.md`.
- Keep each command on one line.
- When a new GPU action is needed, overwrite the file so it contains only the current round of commands.
- If no GPU action is needed, the file should say that no command is currently required.

GPU result handoff rule:

- After the user reports a GPU run is finished, first read the produced gate report, rollout summaries, checkpoint metadata, and `logs/gpu_current_run.log`; do not assume success from the user's message alone.
- Present the result in a compact side-by-side metric table using the format `metric: candidate vs baseline  direction`, for example `binary: 0.8693 vs 0.8920  下降`.
- Interpret the metrics in plain language: state whether the candidate is accepted or rejected, which dimensions improved or regressed, and what the result implies for the current branch.
- Then propose the next plan. If a new GPU action is appropriate, update `docs/gpu_commands_current.md` and `scripts/run_current_gpu_job.sh`, but do not imply that it has been run.
- User approval is implicit only when the user later says they ran it, for example `跑完了`. If the user disagrees, pauses, or asks for explanation, do not continue to the next GPU experiment.
- If the result suggests stopping a branch, set `docs/gpu_commands_current.md` to `No GPU action is currently required.` and explain the CPU-side analysis/design needed before more GPU work.

GPU job wrapper rule:

- Prefer a single entry command: `bash scripts/run_current_gpu_job.sh`.
- At the start of every GPU job script, kill the background keep-alive processes with `pkill -f keep_gpu.py || true` before loading training/evaluation models.
- At script exit, including failure or interruption, restart keep-alive processes for all four GPUs using a shell `trap`:
  - `CUDA_VISIBLE_DEVICES=0 python keep_gpu.py --gpu 0 --sleep 0.005 &`
  - `CUDA_VISIBLE_DEVICES=1 python keep_gpu.py --gpu 0 --sleep 0.005 &`
  - `CUDA_VISIBLE_DEVICES=2 python keep_gpu.py --gpu 0 --sleep 0.005 &`
  - `CUDA_VISIBLE_DEVICES=3 python keep_gpu.py --gpu 0 --sleep 0.005 &`
- Redirect all stdout/stderr from the GPU job to `logs/gpu_current_run.log`. Each new run must overwrite this log, not append, to avoid unbounded logs.
- The GPU command document must mention the log path and keep-alive stop/restart behavior whenever a GPU action is active.

## Current Dataset Status

Main dataset:

```text
data/tasks.jsonl
```

Validated status:

- 500 records
- `skill_learning`: 200
- `exam_preparation`: 100
- `project_based`: 100
- `diagnosis_remediation`: 100
- train/dev/test split: 400/50/50
- all `domain` values are English snake_case slugs
- all `i` values are unique
- schema validation passes

## Core Schema

Each JSONL record contains:

- `id`: stable id such as `edu_000001`
- `task_type`: one of `skill_learning`, `exam_preparation`, `project_based`, `diagnosis_remediation`
- `domain`: English snake_case subject/domain slug
- `difficulty`: one of `beginner`, `intermediate`, `advanced`
- `o`: task objective
- `i`: explicit underspecified user request
- `p`: hidden learner profile and context
- `s`: hidden output specification
- `profile_fields`: structured learner profile fields derived from `p`
- `output_requirements`: checklist derived from `s`
- `metadata`: includes `language`, `source`, and `split`

For proactive-information-gathering experiments:

- visible information to policy: `o + i`
- hidden information for oracle/reward: `p + s`
- helper fields: `profile_fields + output_requirements`; current askable experiments also use `askable_output_preferences` derived from `s` as user-answerable output-preference evidence.

## Document Layout

Use `docs/README.md` as the document index.

Current structure:

```text
docs/dataset/                 dataset schema and pipeline docs
docs/training/                current PPO/RFT training docs
docs/training/archive/        historical method notes and focused analyses
docs/gpu_commands_current.md  only current GPU commands for the user
```

Important training docs:

- `docs/training/README.md`: current training status, objective, readiness criteria, and next-loop design.
- `docs/training/experiment_log.md`: unified record of attempted methods, metrics, decisions, and likely failure reasons.
- `docs/training/issues_and_solutions.md`: narrative problem/solution history.
- `docs/training/serial_training_plan.md`: detailed serial rollout/update command plan.
- `docs/training/archive/late_turn_failure_analysis.md`: focused late-turn failure analysis.
- `docs/training/archive/stop_finish_design.md`: STOP/finish attempt design and findings.
- `docs/training/archive/rft_method_legacy.md`: earlier method notes, kept for history.

Important dataset docs:

- `docs/dataset/schema.md`: dataset schema and expected distribution.
- `docs/dataset/pipeline.md`: proactive-information-gathering pipeline notes.

## Important Code And Artifacts

- `scripts/generate_tasks.py`: local generator, LLM API generator, LLM repair mode, normalization logic.
- `scripts/validate_tasks.py`: schema and quality validator.
- `tests/test_validate_tasks.py`: validator unit tests.
- `scripts/build_ppo_dataset.py`: builds PPO/RFT environment splits from `tasks.jsonl`.
- `scripts/prepare_rl_data.py`: prepares indexed evidence environments; supports profile subslot granularity.
- `scripts/rollout_qwen_episode.py`: single/batch episode rollout control flow.
- `scripts/generate_rollout_batch.py`: checkpointed rollout batch generation with resume.
- `scripts/local_model_oracle.py`: local Qwen 72B User Oracle.
- `scripts/reward_model.py`: binary and shaped evidence reward logic.
- `scripts/format_verl_dataset.py`: rollout JSONL to per-turn PPO rows, JSONL/parquet.
- `scripts/train_precomputed_ppo.py`: precomputed-response PPO-style policy update.
- `scripts/run_serial_training.py`: automation for rollout -> summarize -> format -> update loops.
- `scripts/summarize_rollouts.py`: rollout metrics and sampled failure inspection.
- `scripts/audit_rollouts.py`: joins rollouts to environments and reports profile/output coverage, prompt-state use, repeated/no-evidence categories, and repeated slot counts.
- `scripts/output_preferences.py`: derives askable output-preference slots from hidden output specs.
- `scripts/build_behavior_seed_data.py`: builds behavior seed rows with positive profile/output-preference turns.
- `scripts/build_contrastive_behavior_data.py`: builds contrastive positive/negative rows, including rotated no-evidence negatives.

Model/data artifacts:

- `data/ppo_train.jsonl`, `data/ppo_dev.jsonl`, `data/ppo_test.jsonl`: train/dev/test PPO splits.
- `data/rollouts*`: generated policy/oracle trajectories by iteration.
- `data/verl*`: per-turn training rows converted from rollouts.
- `models/Qwen2.5-7B-Instruct`: local trainable policy checkpoint.
- `models/Qwen2.5-72B-Instruct`: local fixed oracle checkpoint.
- `checkpoints/pig_qwen7b_*`: local PPO/RFT checkpoints and experiment branches.

## Current PPO/RFT Training Status

The intended loop is:

```text
checkpoint_k
-> Qwen 7B policy generates clarification questions
-> local Qwen 72B oracle answers using hidden evidence
-> reward code assigns per-turn reward
-> precomputed PPO-style update produces checkpoint_{k+1}
-> next rollout uses checkpoint_{k+1}
-> dev/test rollout evaluates the new checkpoint
```

Important boundary: API/DeepSeek-generated assistant questions must not be used as Qwen PPO trajectories. API/DeepSeek can be an oracle or judge only. Because the GPU machine has no network, the current oracle is local `Qwen2.5-72B-Instruct`.

Validated environment from user GPU node:

```text
torch: 2.6.0+cu124
CUDA available: True
GPU count: 4
GPU type reported by user: 4 x H200
```

Current split files:

```text
data/ppo_train.jsonl: 400
data/ppo_dev.jsonl: 50
data/ppo_test.jsonl: 50
data/ppo_train.stratified.askable.jsonl: 400
data/ppo_dev.stratified.askable.jsonl: 50
data/ppo_test.stratified.askable.jsonl: 50
```

The local oracle prompt was tightened so it must role-play the user, answer facts only, and avoid giving advice or drafting the final plan. Oracle parse fallback is implemented so empty/malformed oracle answers do not crash the whole batch; fallback turns are marked.

## Training Objective

The immediate objective is not to run many iterations blindly. It is to establish a stable training loop that improves proactive question asking.

Desired behavior:

```text
Given visible o+i and previous dialogue history, the 7B policy should ask one useful clarification question per turn, avoid repeated or low-value questions, and cover more hidden learner evidence within the 5-turn budget.
```

Primary evaluation dimensions:

- `mean_binary_reward_per_turn`: comparable success rate with older binary runs.
- `mean_reward_sum` and `mean_reward_per_turn`: shaped reward quality.
- `mean_coverage`: hidden evidence coverage.
- `repeat_only_turns` and `late_repeat_only_turns`: pure repeated-question failures.
- `no_evidence_turns` and `late_no_evidence_turns`: off-target or unhelpful questions.
- sampled low-score trajectories: qualitative failure inspection.

## Current Main Candidate

Current best checkpoint and inference configuration:

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v3
reward_evidence_scope: all
profile_granularity: field
output_evidence_mode: askable
```

This is the current strongest candidate because it substantially improves dev/test reward, output-preference coverage, repeat-only failures, and no-evidence failures on the stratified askable splits.

Key results:

```text
iter_008 + covered-evidence-v3 dev:
binary=0.8840
reward_sum=4.2920
coverage=0.5175
output_coverage=0.4900
repeated_turns=50
no_evidence_turns=2
repeat_only_turns=27
late_repeat_only_turns=20
late_no_evidence_turns=2

iter_008 + covered-evidence-v3 test:
binary=0.9040
reward_sum=4.4180
coverage=0.5271
output_coverage=0.5000
repeated_turns=52
no_evidence_turns=1
repeat_only_turns=23
late_repeat_only_turns=16
late_no_evidence_turns=1
```

Interpretation:

- `covered-evidence-v3` is the decisive prompt/state change. It still tells the policy which evidence slots were already covered, but also lists still-uncovered askable output-preference slot labels such as plan granularity, output format, deliverable/check criteria, and evaluation/self-test standard. It does not expose hidden answer values.
- The earlier failure to ask about output specs was mostly a state/schema visibility problem, not proof that RL cannot learn the behavior.
- One conservative precomputed PPO-style update from v3 train rollouts produced `iter_008` and improved dev/test.
- A second conservative update produced `iter_009`, but dev/test regressed. Do not continue GPU training from `iter_009`; rollback point is `iter_008`.
- `docs/gpu_commands_current.md` currently says no GPU action is required.

## Experiments Already Tried

Keep full details in `docs/training/experiment_log.md`. High-level decisions:

- Binary reward smoke: stable pipeline, no clear improvement.
- Shaped reward: exposed repeated/no-evidence failures, but small-batch updates degraded later checkpoints.
- 256-sample shaped update: dev slightly improved, test degraded; not a main branch.
- Positive-only RFT and clean single-evidence RFT: both underperformed.
- Original `covered-evidence`: first stable improvement over repeated-question behavior, but still weak on output preference.
- STOP/finish: reduced repeated/no-evidence in some cases, but hurt test reward/coverage; not adopted.
- `covered-evidence-v2`: improved repeat behavior but over-focused profile slots and collapsed askable output coverage on test; not adopted directly.
- `reward_evidence_scope=profile`: failed; output-requirement mixing was not the main bottleneck.
- `profile_granularity=subslot`: increased coverage/new evidence mentions, but worsened repeated/late-repeat metrics on test; not adopted.
- Askable output-preference schema: converted final output requirements into user-answerable evidence slots. This was necessary because pure RL cannot reward behavior for slots that are neither visible in state nor answerable by the oracle.
- Contrastive behavior seeding:
  - v1 unshuffled looked strong but had first-N row-order bias.
  - deterministic `--shuffle-seed` in `train_precomputed_ppo.py` fixed limit-row bias.
  - rotated no-evidence negative templates fixed first-template bias.
  - v4 rotated no-evidence became the strongest robust shuffled seed checkpoint before v3 prompting.
  - v5 repeat-heavy was rejected because increasing repeat negatives worsened dev/test and did not reduce repeat.
- `covered-evidence-v3` prompt/state: adopted. It lists uncovered output-preference slot labels without leaking values and sharply improved dev/test.
- v3 train rollout 256: quality passed; used for one conservative update.
- `iter_008`: adopted. One conservative update from 256 v3 train rollouts improved dev/test.
- v3 train rollout 400 from `iter_008`: quality passed, but only as a check.
- `iter_009`: rejected. Second update with lower LR regressed dev/test, especially repeat-only and late-repeat metrics. Stop further GPU training until offline failure analysis is done.

## Current Experimental Diagnosis

The main lesson from the latest experiments is that the policy needed explicit state visibility for askable output preferences. The hidden final checklist alone was not enough: reinforcement learning can reward good behavior only when the behavior is reachable from the policy state and represented in oracle/reward evidence. `covered-evidence-v3` fixed this by exposing slot labels, not hidden values.

The remaining bottleneck is no longer no-evidence turns. It is late-turn repetition around broad slots such as `学习偏好` and `学习目标`, especially after repeated precomputed updates. Future work should analyze `iter_008` vs `iter_009` failure cases before designing another update.

## Full Training Readiness Criteria

Do not start full multi-iteration training until the main loop satisfies these conditions:

1. A fixed inference/training configuration is chosen and not changing every round.
2. The configuration beats the baseline on both dev and test, or at least improves the primary metric without worsening repeated/no-evidence metrics.
3. At least two consecutive single-update iterations do not show clear dev/test degradation.
4. Train rollout quality is better than old rollout quality before training.
5. Every iteration automatically records checkpoint, config, train rollout metrics, dev metrics, and periodic test metrics.
6. There is a stop/rollback rule when dev reward declines or late-repeat/no-evidence rises.

Current readiness assessment:

- Fixed inference configuration exists: `iter_008 + covered-evidence-v3`.
- Train rollout quality is good for 256 and 400 train rollouts.
- The first single update was positive, but the second update regressed.
- Therefore full multi-iteration training is still not ready. Stop at `iter_008` and analyze why `iter_009` increased repeat-only and late-repeat behavior.

## Proposed Full Training Loop

When ready, full training should look like:

```text
for iteration k:
  use checkpoint_k to generate train rollout batch
  summarize train rollout
  format rollout into per-turn rows
  run one conservative policy update
  save checkpoint_{k+1}
  generate dev rollout with checkpoint_{k+1}
  summarize dev metrics
  periodically generate test rollout
  append all metrics to a machine-readable log
  stop or rollback if dev/test metrics degrade
```

Recommended starting point after offline analysis:

```text
rollback checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v3
reward_mode: shaped
reward_evidence_scope: all
profile_granularity: field
output_evidence_mode: askable
rollout batch: do not start a new GPU run until iter_008 vs iter_009 failures are analyzed
learning rate: no recommendation for a next update yet; the previous 5e-9 second update regressed
```

Current safe GPU state:

```text
docs/gpu_commands_current.md: No GPU action is currently required.
```

## Evaluation Notes

For every candidate checkpoint, compare at least:

- `mean_binary_reward_per_turn`
- `mean_reward_sum`
- `mean_coverage`
- `reward_negative_turns`
- `binary_reward_zero_turns`
- `repeated_turns`
- `repeat_only_turns`
- `late_repeat_only_turns`
- `no_evidence_turns`
- sampled low-score trajectories

Useful summary command:

```bash
python3 scripts/summarize_rollouts.py path/to/iter_xxx.jsonl --examples 3
```

## Dataset Commands

Validate the dataset:

```bash
python3 scripts/validate_tasks.py data/tasks.jsonl
```

Run validator tests:

```bash
python3 -m unittest tests/test_validate_tasks.py -v
```

Generate deterministic local data without API:

```bash
python3 scripts/generate_tasks.py --output data/tasks.jsonl
```

Run a small LLM smoke test:

```bash
python3 scripts/generate_tasks.py --mode llm --api-config config/api_config.json --output data/tasks.llm_smoke.jsonl --batch-size 1 --max-records 2
```

Run full LLM generation with checkpoint/resume:

```bash
python3 scripts/generate_tasks.py --mode llm --api-config config/api_config.json --output data/tasks.jsonl --batch-size 5 --max-records 500 --resume --retries 3
```

Run targeted LLM repair:

```bash
python3 scripts/generate_tasks.py --mode repair --input data/tasks.jsonl --output data/tasks.jsonl --ids-file data/suspicious_ids.txt --api-config config/api_config.json --sleep-seconds 0.2 --retries 3
```

## API Notes

The API path is provider-neutral and expects an OpenAI-compatible chat completions endpoint.

The real local config should be stored in:

```text
config/api_config.json
```

Never expose or commit the API key. This file is ignored by `.gitignore`.

The DeepSeek endpoint used during the dataset run was the chat-completions endpoint shape:

```text
https://api.deepseek.com/chat/completions
```

Do not assume a bare host URL is enough. A bare host such as `https://api.deepseek.com` caused a 404 during testing.

## Known Quality Controls

The dataset went through:

- schema validation
- distribution validation
- split validation
- hidden-information consistency checks
- duplicate user-input detection
- domain normalization
- task-type consistency filtering
- targeted LLM repair
- stricter project-based deliverable filtering
- manual sampled review

## Task-Type Semantics

Use these boundaries when generating or repairing data:

- `skill_learning`: general subject/skill learning or capability acquisition
- `exam_preparation`: exam, certification, competition, score, mock-test, or assessment preparation
- `project_based`: project-driven learning with a concrete deliverable, such as a tool, report, prototype, website, app, visualization, exhibition board, demo video, or course project
- `diagnosis_remediation`: diagnosis and remediation of weak points, knowledge gaps, recurring errors, low confidence, or learning bottlenecks

## Development Notes

- Prefer editing with `apply_patch` when the sandbox permits it. If sandbox bwrap prevents `apply_patch`, use a controlled script and verify the resulting diff/content.
- Do not print `config/api_config.json` contents in full, because it may contain an API key.
- After any data change, run `python3 scripts/validate_tasks.py data/tasks.jsonl`.
- After any script change, run `python3 -m unittest discover -s tests -v`.
- The current CPU shell may fail sandboxed commands with `bwrap: Failed to make / slave`; in that case rerun necessary read/write commands with escalation.

## Current Limitations

The base synthetic task dataset is ready, and an offline PPO/RFT prototype exists. Current best proactive-questioning checkpoint is `checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008` with `covered-evidence-v3`. The main unresolved issue is no longer basic output-preference coverage; it is stable improvement across multiple updates. `iter_009` regressed after a second conservative update, so further GPU training should pause until offline failure analysis explains the repeat-only/late-repeat increase. Final-answer generation and final checklist-based evaluation are still not implemented. Human annotation workflow is also not implemented.
