# Documentation Index

This directory is organized by purpose.

## Current Entrypoints

- `project_completed_summary.md`: Chinese overview of completed dataset, training, benchmark, Web Demo, artifacts, and current boundaries.
- `training/README.md`: current PPO/RFT training status, objective, readiness criteria, and next controlled full-training loop.
- `training/final_training_summary.md`: compact handoff summary of the current best model, accepted/rejected branches, and next evaluation smoke.
- `training/experiment_log.md`: unified experiment log with attempted methods, metrics, decisions, and likely failure reasons.
- `training/issues_and_solutions.md`: narrative record of encountered training problems and fixes.
- `gpu_commands_current.md`: the only document that should contain commands for the user to run on the offline GPU machine.
- `learning_web/progress.md`: Web Demo product/runtime progress, resolved issues, current architecture, and verification snapshots.
- `learning_web/current_runtime_issue.md`: current Web Demo runtime status and troubleshooting notes.

## Dataset Docs

- `dataset/schema.md`: dataset schema and expected distribution.
- `dataset/pipeline.md`: proactive-information-gathering data/evaluation pipeline.

## Learning Web Docs

- `learning_web/backend_logic.md`: logic-level backend implementation summary for request routing, question generation, information extraction, profile updates, readiness, and finalization.
- `learning_web/progress.md`: chronological Web Demo implementation, bugfixes, solved issues, current state, and remaining limitations.
- `learning_web/current_runtime_issue.md`: current startup/runtime status, active command, resolved runtime problems, and troubleshooting commands.

## Training Archive

- `training/archive/late_turn_failure_analysis.md`: focused late-turn repeated/no-evidence analysis.
- `training/archive/iter008_iter009_regression_analysis.md`: focused regression analysis explaining why the second v3 update was rejected.
- `training/archive/iter008_train_row_filter_candidate_analysis.md`: CPU-only candidate analysis for filtering/reweighting iter_008 train rows before any new GPU update.
- `training/archive/stop_finish_design.md`: STOP/finish design and experimental outcome.
- `training/archive/rft_method_legacy.md`: earlier Qwen-RFT method notes retained for history.

