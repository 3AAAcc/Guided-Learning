# Learning Web Current Runtime Status

Current decision: the Web Demo strong model has been rolled back to `models/Qwen2.5-72B-Instruct`.

Reason:

- The user tested the 72B path and found it much faster than the Qwen3.6 path in the current GPU environment.
- The Qwen3.6-specific runtime added extra environment management and startup complexity that is no longer needed for the active demo.

Current active launch path:

```bash
bash learning_web/run_gpu_web_demo_with_planner.sh
```

Current model roles:

```text
question model: checkpoints/best_proactive_questioner
answer/planner/final model: models/Qwen2.5-72B-Instruct
```

The planner script now starts `learning_web.app` directly with `--planner-use-answer-model`; it no longer runs the Qwen3.6 preflight, bootstraps `learning_web/.qwen36_text_torch26_venv`, installs from `learning_web/wheels-qwen36`, or starts through `learning_web.qwen36_runtime_runner`.

Qwen3.6 cleanup candidates, if deletion is confirmed:

```text
learning_web/.qwen36_text_torch26_venv
learning_web/wheels-qwen36
models/Qwen3.6-35B-A3B
```

Do not delete:

```text
models/Qwen2.5-72B-Instruct
```

That is the active 72B model used by the Web Demo and by other local evaluation/oracle workflows.
