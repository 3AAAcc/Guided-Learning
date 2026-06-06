# Training Status And Plan

This is the current entrypoint for PPO/RFT proactive-information-gathering training.

## Objective

Train a local Qwen2.5-7B-Instruct policy to ask useful clarification questions before producing an educational plan. The policy sees only visible `o+i` and dialogue history. The local Qwen2.5-72B-Instruct oracle answers using hidden `p+s`; reward code scores whether each question obtains new hidden evidence.

The immediate goal is not to run many iterations blindly. The goal is to prove that a fixed training loop improves question quality and does not increase late-turn repeated or off-target questions.

## Current Main Candidate

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v4b
reward_evidence_scope: all
profile_granularity: field
output_evidence_mode: askable
```

This is the current strongest checkpoint plus prompt-state candidate. The adopted prompt-state mode is now `covered-evidence-v4b`, derived from `covered-evidence-v3`: it keeps covered-slot state, adds a late-turn guard against 低价值的资源、平台或泛兴趣问题, and explicitly lists still-uncovered askable output-preference slot labels without exposing hidden answer values.

Reference metrics on stratified askable splits, using same-seed three-run averages against fresh or existing v3 baselines:

```text
iter_008 + covered-evidence-v4b dev:
binary=0.9373 reward_sum=4.6200 coverage=0.5684 output=0.7900 no_evidence=0.67 repeat_only=15.00 late_repeat_only=11.00 late_no_evidence=0.00

iter_008 + covered-evidence-v4b test:
binary=0.9547 reward_sum=4.7220 coverage=0.5862 output=0.8083 no_evidence=1.00 repeat_only=10.33 late_repeat_only=6.67 late_no_evidence=0.67
```

Residual risk: v4b shifts questioning pressure toward output preferences. That improves total evidence coverage and sharply reduces repeat/no-evidence failures, but profile coverage remains lower than v3. Before training from v4b data, review the 400 train rollout quality and confirm the profile tradeoff is acceptable. A second conservative update to iter_009 regressed dev/test, so the checkpoint rollback point remains iter_008.

## Current Decision

`iter_008` plus `covered-evidence-v4b` is frozen as the current handoff result. A stable convenience symlink and manifest now point to it:

```text
checkpoint symlink: checkpoints/best_proactive_questioner
manifest: checkpoints/best_proactive_questioner_manifest.json
handoff summary: docs/training/final_training_summary.md
```

This is the model to preserve for downstream evaluation and project handoff. `iter_008` remains the rollback point. Three filtered-row update variants after `iter_008` were rejected:

```text
shaped-v2 + centered: rejected, lower binary reward and higher repeat-only.
broad_mixed_zero: rejected, preserved binary/repeat but increased no-evidence and reduced output coverage.
drop_broad_mixed_centered: rejected, failed every same-seed dev gate.
```

Latest same-seed test gate for prompt-only `covered-evidence-v4b` from `iter_008`:

```text
binary:          0.9547 vs 0.8827  大幅上升
reward_sum:      4.7220 vs 4.2660  大幅上升
coverage:        0.5862 vs 0.5205  明显上升
output_coverage: 0.8083 vs 0.5317  大幅上升
repeat_only:     10.33  vs 24.33   明显变少
late_repeat:     6.67   vs 18.00   明显变少
no_evidence:     1.00   vs 5.00    明显变少
```

Decision: `covered-evidence-v4b` passed both dev and test prompt-only gates and is now the adopted prompt/state mode. The checkpoint remains `iter_008`; only the inference state prompt changes. The 400-record v4b train rollout quality check passed, but two conservative updates from those rows were rejected on dev: the full centered update lowered binary reward and increased repeat-only / late-repeat-only, while the clean-only centered update tied nearly all gate metrics but introduced one late no-evidence turn. Do not run test for either `iter_009`, and do not continue GPU training from them.

## Final Model Effect Judgment

The current best model has now been evaluated with the final-answer chain on two dev50 sets. The benchmark freezes `checkpoints/best_proactive_questioner`, compares final answers with and without clarification dialogue, uses local Qwen2.5-72B-Instruct as the fixed writer, and uses local Qwen2.5-72B-Instruct as the checklist judge. This score measures whether collected information improves the final generated content, not just whether the question stage hit evidence slots.

Local Chinese education dev50, candidate is `with_best_v4b_clarification`, baseline is `no_clarification`:

```text
final mean_coverage:      0.6415 vs 0.4501  上升
final mean_covered_count: 3.7000 vs 2.5400  上升
record direction:         21 improved / 10 regressed / 19 unchanged
```

DOLOMITES dev50, candidate is `with_best_v4b_clarification`, baseline is `no_clarification`:

```text
final mean_coverage:      0.6959 vs 0.7146  下降
final mean_covered_count: 2.0600 vs 2.1800  下降
record direction:         7 improved / 11 regressed / 32 unchanged
```

Decision: accept the local education final-answer result as the current staged final model effect; reject any claim that the model has passed official DOLOMITES final-answer generalization. Saved details are in `docs/training/final_dev50_benchmark_results.md` and `data/final_benchmark/staged_final_dev50_benchmark_summary.json`.

## Final-Answer Chain

The PPO/RFT prototype still keeps question-stage metrics, but final-answer generation and both deterministic/LLM-checklist evaluation plumbing now exist. A paper-style test measures whether information gathering improves the final learning plan, exam strategy, project roadmap, remediation plan, or general DOLOMITES task answer.

Planned final-answer chain:

```text
visible o+i
-> policy asks clarification questions
-> oracle answers from hidden profile/output-preference evidence
-> final-answer generator receives visible context plus collected dialogue
-> generate personalized educational answer
-> evaluate answer against hidden output_requirements checklist
```

Implemented / prepared work:

1. `scripts/generate_final_answers.py` generates final answers from visible context plus optional clarification rollout history.
2. `scripts/evaluate_outputs.py` provides deterministic checklist smoke scoring.
3. `scripts/evaluate_outputs_llm_judge.py` adds a fixed local Qwen checklist judge for paper-style final-answer scoring.
4. `scripts/convert_dolomites_dataset.py` converts the official DOLOMITES tasks/examples into local rollout environments for generalization evaluation.
5. The completed dev50 benchmark compares no-clarification versus best-v4b clarification final answers on both local education and DOLOMITES splits.

Current status: the final-answer dev50 benchmark has completed. The local education dev50 result is positive, while DOLOMITES dev50 does not show a clarification gain. No GPU action is currently required; keep this evaluation separate from PPO/RFT updates because it does not modify the saved best checkpoint.

## GPU Result Review Protocol

When the user says a GPU run is complete, the next assistant turn should follow this sequence:

1. Read the authoritative artifacts: gate report, rollout files or summaries, checkpoint metadata, and `logs/gpu_current_run.log`.
2. Show the core metrics as a compact candidate-vs-baseline table, using directional labels such as `下降`, `上升`, `变多`, `变少`, or `持平`:

```text
binary:          0.8693 vs 0.8920  下降
reward_sum:      4.1980 vs 4.3400  下降
coverage:        0.5093 vs 0.5292  下降
output_coverage: 0.4767 vs 0.5217  明显下降
repeat_only:     29.67  vs 25.00   变多
late_repeat:     22.67  vs 20.33   变多
no_evidence:     3.00   vs 2.00    变多
```

3. Interpret the result before preparing anything new: accept/reject the candidate, identify the main regressions and improvements, and explain what it means for the branch.
4. Only after the interpretation, propose the next plan. If the next plan needs GPU work, update `docs/gpu_commands_current.md` and `scripts/run_current_gpu_job.sh` with that proposed command.
5. The user decides whether to run the updated command. If the next user message says `跑完了`, treat that as approval of the proposed command and continue the experiment by collecting the new results. If the user objects, pauses, or asks for more explanation, do not advance to another GPU run.
6. If no GPU action should be run, keep `docs/gpu_commands_current.md` idle with `No GPU action is currently required.`

This protocol is intended to keep GPU iterations auditable and avoid silently skipping from one failed candidate to the next.

## GPU Job Wrapper Rule

All user-facing GPU actions should be exposed through one command in `docs/gpu_commands_current.md`, usually:

```bash
bash scripts/run_current_gpu_job.sh
```

The wrapper script must:

- overwrite `logs/gpu_current_run.log` at the start of each run and redirect all stdout/stderr there;
- run `pkill -f keep_gpu.py || true` before loading training or evaluation models;
- use `trap` cleanup so success, failure, or interruption restarts keep-alive processes;
- restart keep-alive with one process per GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python keep_gpu.py --gpu 0 --sleep 0.005 &
CUDA_VISIBLE_DEVICES=1 python keep_gpu.py --gpu 0 --sleep 0.005 &
CUDA_VISIBLE_DEVICES=2 python keep_gpu.py --gpu 0 --sleep 0.005 &
CUDA_VISIBLE_DEVICES=3 python keep_gpu.py --gpu 0 --sleep 0.005 &
```

This protects long-running GPU jobs from the machine idle policy while avoiding keep-alive contention during actual training/evaluation.

## Full-Training Readiness Criteria

Start full multi-iteration training only when:

1. The configuration is fixed before the run.
2. Single-update iterations do not degrade dev/test metrics.
3. Train rollout quality is better than old rollout quality.
4. Each iteration logs train/dev metrics and periodic test metrics.
5. There is a clear stop or rollback rule.

## Proposed Controlled Loop

```text
checkpoint_k
-> train rollout batch
-> summarize train rollout
-> format per-turn rows
-> conservative PPO-style update
-> checkpoint_{k+1}
-> dev rollout evaluation
-> periodic test rollout evaluation
-> append metrics to a machine-readable log
-> stop or rollback if dev/test degrade
```

Recommended starting point when the run resumes:

```text
initial checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v4b
reward_mode: shaped
reward_evidence_scope: all
profile_granularity: field
status: no GPU action; analyze v4b centered-update repeat regressions before another update
```

## Backup Method Queue

If the automatic serial run does not improve over the current best, the next methods to consider are:

```text
1. Online PPO / GRPO with fresh rollout after every policy update.
2. DPO / IPO / ORPO preference training on same-context chosen/rejected question pairs.
3. Marginal reward relabeling that penalizes mixed positive broad-slot repeats.
4. Episode/turn baseline or value/critic for cleaner 5-turn credit assignment.
5. Profile subslot state prompts that expose known/unknown subdimensions without hidden values.
6. Generate-N + rerank or rejection sampling for rollout collection.
7. Targeted SFT / behavior seeding as the direct fallback.
```


## Related Documents

- `experiment_log.md`: complete experiment table and decisions.
- `issues_and_solutions.md`: chronological explanation of problems and attempted fixes.
- `serial_training_plan.md`: detailed command-level serial rollout/update plan.
- `archive/`: historical analysis and deprecated method notes.
