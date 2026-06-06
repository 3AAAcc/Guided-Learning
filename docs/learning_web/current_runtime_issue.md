# Learning Web Current Runtime Status

This document tracks the current runtime/debug status for the personalized-learning Web Demo. It is separate from PPO/RFT training docs.

## Current Status

As of 2026-06-06, the active Web Demo path is:

```bash
bash learning_web/run_gpu_web_demo_with_planner.sh
```

Current active configuration:

```text
Question model: checkpoints/best_proactive_questioner, with iter_008 fallback
Strong model: models/Qwen3.6-35B-A3B
Planner: in-process, reusing the loaded Qwen3.6 answer generator via --planner-use-answer-model
External planner service: none
vLLM/DeepSeek path: removed from active Web Demo path
Default max clarification turns: 5
Runtime log: logs/learning_web_gpu_demo_with_planner.log
```

The latest observed GPU startup log reached:

```text
Uvicorn running on http://127.0.0.1:8081
POST /api/start HTTP/1.1 200 OK
POST /api/answer HTTP/1.1 200 OK
POST /api/finalize HTTP/1.1 200 OK
```

So the old Qwen3.6 startup failure is no longer the active issue once the script uses the managed text-only venv.

## Resolved Runtime Problems

### Qwen3.6 Transformers Mismatch

Old symptom:

```text
transformers.__version__: 4.51.1
qwen3_5_moe supported: False
ERROR: this Python environment cannot load Qwen3.6-35B-A3B
```

Resolution:

- `learning_web/run_gpu_web_demo_with_planner.sh` runs a preflight before model loading.
- If `/usr/bin/python3` lacks Qwen3.6 support, the script uses `learning_web/.qwen36_text_torch26_venv`.
- The venv is reused after it passes preflight; package installation is skipped.
- The script no longer runs `pip install --upgrade` on every launch.

### Torch / Transformers Compatibility

Resolution:

- Keep system `torch==2.6.0+cu124`.
- Do not install the local `torch==2.12.0+cu130` wheel because the GPU driver reports CUDA driver 12.8. The obsolete torch/CUDA/triton wheels have been removed from `learning_web/wheels-qwen36`; the wheelhouse now keeps only text-runtime dependencies used by the launcher.
- Use `learning_web/qwen36_runtime.py` to patch the missing `torch.float8_e8m0fnu` symbol expected by the Transformers dev wheel.

### Text-Only Qwen3.6 Loading

Resolution:

- For `model_type == qwen3_5_moe`, the Web Demo uses `AutoTokenizer + AutoModelForImageTextToText`.
- It avoids `AutoProcessor`, video processor paths, and incompatible `torchvision` imports for this text-only demo.
- Startup runs through `learning_web.qwen36_runtime_runner` so the runtime shim is applied before app imports.

## Resolved Product/Behavior Problems

The following issues are resolved in code and documented in `docs/learning_web/progress.md`:

- Frontend showing no response when backend is stopped or slow: added wait status and request timeout.
- Beginner dialogues asking too many unanswerable questions: forced readiness now runs before planner, max turns default to 5, and novice/time/progress conditions can mark ready around the 4th answer.
- `你好 -> 想学CV` routing: follow-up learning intent restarts the session as `education_plan`.
- Weak model asking novices to choose technical concepts: prompts now forbid asking beginners to choose `基础概念` or `技术概念`.
- Final answer in English: all model prompts constrain user-facing output to Simplified Chinese, with English-output rewrite fallback.
- Leaked thinking process in final answer: deterministic backend cleanup strips prefixes such as `Here's a thinking process`, `Analyze User Input`, `Role/Constraint`, and `Draft Generation`, keeping only the real plan body.
- Enter-to-send / Shift+Enter newline: implemented in `learning_web/static/app.js`.
- Duplicate submit causing `no pending question to answer`: frontend now uses a synchronous `messageSubmitting` guard.

## Current Verification Snapshot

Latest local verification after the Web Demo fixes:

```text
python3 -m py_compile learning_web/model_clients.py learning_web/prompts.py: OK
python3 -m unittest discover -s tests -p 'test_learning_web_static_ui.py' -v: 10 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_model_clients.py' -v: 8 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 78 tests OK
```

## Operational Notes

Use the normal active launcher:

```bash
bash learning_web/run_gpu_web_demo_with_planner.sh
```

If a Python/backend file changed, restart the Web Demo process.

If only `learning_web/static/app.js` or CSS changed, refresh the browser page. If stale behavior remains, force-refresh because the browser may cache `app.js`.

To inspect runtime slowness, search the backend log for duration lines:

```bash
rg "duration_ms|max clarification|Uvicorn running|POST /api" logs/learning_web_gpu_demo_with_planner.log
```

Expected duration labels:

```text
learning_web planner duration_ms=...
learning_web question duration_ms=...
learning_web readiness duration_ms=...
learning_web final_answer duration_ms=...
```

## Boundaries

- This Web Demo is independent from PPO/RFT training commands.
- Do not put Web Demo startup commands into `docs/gpu_commands_current.md` unless the task is explicitly a current GPU training/evaluation action.
- `learning_web/run_gpu_web_demo_with_planner.sh` does not stop/restart `keep_gpu.py` and does not touch `scripts/run_current_gpu_job.sh`.
- The app is still single-session and in-memory; it is a demo/prototype, not a multi-user service.
