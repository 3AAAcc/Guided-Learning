# Learning Web System Progress

This document tracks product-system work for the personalized learning Web Demo. It is intentionally separate from `docs/training/` and does not record PPO/RFT experiment history.

## Current Product Direction

Build a practical personalized-learning assistant around the trained proactive questioner:

- `checkpoints/best_proactive_questioner`: asks clarification questions.
- `models/Qwen3.6-35B-A3B`: acts as the strong Planner, judges whether enough information has been collected, and generates the final plan.
- `learning_web/`: product/demo application code, separate from training scripts.

## 2026-06-02 Baseline

Implemented first usable Web Demo:

- FastAPI backend with mock and real local-model modes.
- Static chat UI.
- Natural dialogue flow with early finalization.
- Single-session in-memory state.
- Tests for dialogue state, prompts, service flow, and API.

Verification:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 23 tests OK
mock HTTP smoke: GET /, POST /api/start, POST /api/answer, POST /api/finalize OK
```

## 2026-06-02 Product Enhancement Round 1

Approved scope:

- [x] Add a structured collected-information panel for user-visible profile/progress state.
- [x] Feed readiness `missing` fields into the next 7B question prompt so the next question is guided by what remains missing.
- [x] Add an independent GPU Web Demo launch script that does not replace `scripts/run_current_gpu_job.sh` and does not stop `keep_gpu.py`.
- [x] Keep documentation for this system under `docs/learning_web/`.

Design notes:

- Keep the app single-session for now.
- Do not add accounts or a database yet.
- Use lightweight local heuristics for the information panel first; do not add another model call.
- Keep `scripts/run_current_gpu_job.sh` reserved for current GPU experiment/evaluation actions.


### Round 1 Implementation Notes

Added:

- `learning_web/info_summary.py`: lightweight local collected-information summary for goal, prior knowledge, time budget, constraints, learning preference, and output preference.
- Service responses now include `info_summary`.
- `build_question_prompt()` now includes the previous readiness reason and missing fields, so the next question can focus on unresolved information.
- The browser UI now shows a collected-information panel and supports copying/downloading the final plan.
- `learning_web/run_gpu_web_demo.sh`: independent GPU launch script. It does not call `pkill -f keep_gpu.py` and does not replace `scripts/run_current_gpu_job.sh`.

Verification:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 27 tests OK
python3 -m unittest discover -s tests -v: 184 tests OK
enhanced mock HTTP smoke: GET /, POST /api/start, POST /api/answer, POST /api/finalize OK
```


## 2026-06-02 Product Enhancement Round 2

User feedback after real/manual testing:

- When the assistant says information is enough, the UI should automatically generate the final plan instead of waiting for another click.
- Final answers are Markdown text and should be rendered with Markdown-like structure rather than shown as raw Markdown.

Implemented:

- `status: "ready"` responses now trigger automatic `/api/finalize` from the browser.
- Final answer rendering changed from `<pre>` plain text to a safe lightweight Markdown renderer for headings, ordered/unordered lists, paragraphs, and bold text.
- Copy/download actions still use the original Markdown source.

Verification:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_static_ui.py' -v: 2 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 29 tests OK
mock HTTP smoke for ready -> finalize path OK
```

## 2026-06-02 Product Bugfix Round 3

User feedback after browser testing:

- Messages could not be sent from the page.
- The collected-information panel stayed blank.

Root cause:

- `learning_web/static/app.js` contained malformed JavaScript in the lightweight Markdown renderer: the intended `split(/\r?\n/)` regex and `join("\n")` string had been written as literal line breaks. Browsers aborted the entire script, so event handlers and the initial information-panel render never ran.

Implemented:

- Rewrote the affected frontend source so Markdown line splitting and HTML joining keep valid JavaScript escape sequences.
- Replaced `replaceAll()` usage in HTML escaping with regex `.replace(..., "g")` calls for broader browser compatibility.
- Added a static regression test that checks the JavaScript source keeps the Markdown renderer's newline escapes intact.

Verification:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_static_ui.py' -v: 3 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 30 tests OK
python3 -m unittest discover -s tests -v: 187 tests OK
mock HTTP smoke: GET /, GET /static/app.js, POST /api/start, POST /api/answer, POST /api/finalize OK
node --check learning_web/static/app.js: not run because node is not installed in this environment
```

## 2026-06-02 Product Bugfix Round 4

User feedback after browser testing:

- When the user asked a question outside the learning-planning domain, the assistant kept asking repeated clarification questions instead of stopping.
- Final Markdown plans with headings such as `#### 1. ...` displayed the leading hash marks as plain text.

Implemented:

- Added `learning_web/scope_guard.py`, a local pre-model stop guard for clearly non-learning requests and requests that should not receive an operational learning plan.
- `LearningDemoService.start()` now checks the initial request before calling the question model and returns `status: "stopped"` when the request is out of scope.
- `LearningDemoService.answer()` can also stop if the user redirects the active session to a non-learning topic.
- The browser handles `status: "stopped"` without triggering automatic finalization and resets the client-side active-session flag so the next user message can start a fresh request.
- The lightweight Markdown renderer now recognizes `#` through `######` headings, and final-answer CSS includes styles for `h4` through `h6`.

Verification:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_scope_guard.py' -v: 3 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_static_ui.py' -v: 5 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 35 tests OK
python3 -m unittest discover -s tests -v: 192 tests OK
mock HTTP smoke: non-learning POST /api/start returns status=stopped; normal learning flow POST /api/start -> POST /api/answer -> POST /api/finalize OK
```

## 2026-06-03 Product Enhancement Round 5

User feedback after browser testing:

- Clarification questions felt too rigid and slot-filling-like.
- The collected-information panel should not always use education fields. Education requests should keep the stable learning schema, while non-education requests should adapt to the task and let the model decide what information is needed.

Implemented:

- Added mode-aware session state: `education_plan`, `general_adaptive`, and `blocked`.
- Updated routing so education requests keep the fixed education information panel, general requests enter adaptive collection, and blocked requests still stop before question generation.
- Added adaptive schema generation through the model client. In real mode, Qwen 72B receives a JSON-only schema prompt and decides `task_label`, `final_output_label`, and 4-6 information fields for the current request. Mock mode uses deterministic fallback schemas for tests and local smoke checks.
- Updated the collected-information panel so `general_adaptive` requests render dynamic fields, such as travel purpose, time, budget, companions, and preferences.
- Rewrote the question prompt to use a natural continuation style: ask one short follow-up that connects to the user's last message, avoid form-like slot interrogation, and avoid forcing education wording onto general tasks.
- Updated readiness and final-answer prompts so general tasks produce an appropriate personalized plan instead of a learning plan.
- Updated frontend ready/final title text to use `final_output_label`, so a travel request says `个性化旅行方案` instead of `个性化学习方案`.

Verification:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 42 tests OK
python3 -m unittest discover -s tests -v: 199 tests OK
mock HTTP smoke: education POST /api/start returns mode=education_plan and education fields
mock HTTP smoke: travel POST /api/start returns mode=general_adaptive, task_label=旅行规划, dynamic travel fields, and natural travel follow-up
mock HTTP smoke: travel POST /api/answer -> POST /api/finalize keeps final_output_label=个性化旅行方案
mock HTTP smoke: disallowed adult-technique request returns status=stopped and mode=blocked
```

## 2026-06-03 Product Bugfix Round 6

User feedback after browser testing:

- In a CV beginner dialogue, the assistant kept asking the user to choose directions, project outcomes, ability levels, or practical problems even after the user repeatedly said they did not know.
- For true beginners, not knowing the domain, directions, or possible outcomes is itself important learner context and should not be treated as a missing field to chase indefinitely.

Implemented:

- Added a deterministic no-progress stop rule in `LearningDemoService`: for education requests, if the user has a novice signal and repeatedly answers with uncertainty such as `不知道`, `不清楚`, `不了解`, or `看不懂`, the session is marked `ready` instead of asking another question.
- The forced readiness reason tells the final-answer generator to treat the case as a beginner exploration plan rather than a fully specified goal plan.
- Updated the question prompt so `不知道` is treated as valid information. For novices, the questioner must not keep asking for professional direction, project outcome, ability level, or real-world problem selection. It may only ask answerable constraints such as time, device/environment, or willingness to do small exercises.
- Updated the final-answer prompt so if the user is a beginner and does not know direction/outcome, it should generate an entry-level exploration path with low-barrier examples.
- Fixed a collected-information bug where `我想学CV` was incorrectly counted as `已有基础` because the old regex matched the letter `C` inside `CV`.

Verification:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_service.py' -v: 13 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_prompts.py' -v: 9 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_info_summary.py' -v: 4 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 46 tests OK
python3 -m unittest discover -s tests -v: 203 tests OK
```

## 2026-06-03 Product Bugfix Round 7

User feedback after browser testing:

- The request `我想学做爱` was routed into the education flow because the router matched the learning intent word `学` before blocking explicit sexual-act learning requests.
- The left collected-information panel still showed the fixed education fields even for stopped/blocked requests.

Implemented:

- Tightened `learning_web/scope_guard.py`: explicit sexual-act terms such as `做爱`, `性爱`, `性交`, `口交`, and `手淫` combined with learning/practice intent now route directly to `blocked` before question generation.
- Kept non-explicit sexual-health education requests, such as learning about sexual health, consent, boundaries, and safety, eligible for the normal education flow.
- Updated `learning_web/info_summary.py` so `blocked` mode returns a single request-status item instead of the fixed education schema. The left panel now shows `请求状态: 已停止：不生成操作性方案` for blocked requests.

Verification:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_scope_guard.py' -v: 6 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_info_summary.py' -v: 4 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 48 tests OK
python3 -m unittest discover -s tests -v: 205 tests OK
mock HTTP smoke: POST /api/start with `我想学做爱` returns status=stopped, mode=blocked, and info_summary only contains 请求状态
```

## 2026-06-05 Product Enhancement Round 8

User direction:

- Use a stronger model as the dialogue planner and state judge.
- Keep the weaker/local question model focused on wording the next question.
- Make the collection process adaptive: education requests can use the stable education schema, but each user reply must be interpreted intelligently; non-education requests should not be forced into the education flow.
- Add DeepSeek V4-Flash support without mixing Web Demo scripts into the PPO/RFT training scripts.

Implemented:

- Added `learning_web/planner_clients.py` with a `PlannerClient` protocol, mock planner, JSON parser/normalizer, and OpenAI-compatible planner client.
- Added `build_planner_prompt()` so the strong planner outputs strict JSON containing `slot_updates`, `inferred_updates`, `do_not_ask`, `next_action`, `next_question_goal`, `ready_reason`, and `final_plan_mode`.
- Extended `DialogueState` with planner state: collected slot states, inferred slot states, banned follow-up directions, next-question goal, question style, and final-plan mode.
- Updated `LearningDemoService.answer()` so Planner decisions can directly stop, mark ready, or guide one more question before falling back to the previous readiness flow when no planner is configured.
- Updated question prompting so the weak question model sees the Planner goal, already collected/inferred information, and explicit do-not-ask constraints.
- Added app CLI options for Planner mode: `--planner-base-url`, `--planner-model`, `--planner-timeout-seconds`, `--planner-temperature`, and `--mock-planner`.
- Added independent scripts for the DeepSeek Planner path:
  - `learning_web/download_deepseek_v4_flash.sh`
  - `learning_web/run_deepseek_planner_server.sh`
  - `learning_web/run_gpu_web_demo_with_deepseek_planner.sh`

Operational notes:

- The DeepSeek download was not executed in this implementation pass; the script is ready for a networked machine.
- The new Web Demo scripts do not call `pkill -f keep_gpu.py`, do not restart keep-alive processes, and do not replace `scripts/run_current_gpu_job.sh`.
- Training docs and current GPU training command files were intentionally left untouched.

Verification so far:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_planner.py' -v: 3 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_service.py' -v: 15 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_app.py' -v: 4 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_gpu_script.py' -v: 2 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 55 tests OK
python3 -m unittest discover -s tests -v: 212 tests OK
```

## 2026-06-05 Product Enhancement Round 9

Implemented after follow-up request to continue until the requested modifications are complete:

- Updated `learning_web/info_summary.py` so the left collected-information panel prefers Planner `slot_states` whenever available.
- Planner-provided collected, inferred, and missing slots now drive the visible panel instead of relying only on the older education regex/adaptive-schema fallback.
- Updated the browser renderer so `status: inferred` shows the inferred value and receives a distinct panel style.
- Added regression coverage for Planner-driven `info_summary` in both summary-level and service-level tests.
- Improved `learning_web/download_deepseek_v4_flash.sh` after the first download attempt stalled on the Xet client path: default `HF_HUB_DISABLE_XET=1`, removed the deprecated `--resume-download`, and kept Hugging Face's normal resumable local-dir behavior.

DeepSeek V4-Flash download status:

```text
models/DeepSeek-V4-Flash: downloaded
safetensors shards: 46/46
size: about 149G
key files present: config.json, tokenizer.json, model.safetensors.index.json
```

Runtime status:

```text
Current Codex execution environment: no CUDA, no nvidia-smi
DeepSeek vLLM Planner server: not started here
Next runtime action: start `bash learning_web/run_deepseek_planner_server.sh` on the GPU machine, then start `bash learning_web/run_gpu_web_demo_with_deepseek_planner.sh`
```

Verification:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_info_summary.py' -v: 5 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_service.py' -v: 16 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_static_ui.py' -v: 7 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_gpu_script.py' -v: 2 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 58 tests OK
python3 -m unittest discover -s tests -v: 215 tests OK
mock Planner smoke: dynamic info_summary contains 已有基础, 可投入时间, 学习阶段, 设备环境
```

## 2026-06-05 Product Bugfix Round 10

User feedback:

- Starting the DeepSeek Planner service and then starting the Web Demo as two separate commands is unnecessarily awkward. The GPU-side demo should run with one command.

Implemented:

- Updated `learning_web/run_gpu_web_demo_with_deepseek_planner.sh` into a single entrypoint.
- The script now checks `PLANNER_BASE_URL` first; if a Planner service is already running, it reuses it.
- If no Planner is available, the script starts DeepSeek V4-Flash through vLLM in the background, writes Planner logs to `logs/deepseek_v4_flash_planner_server.log`, waits for `/v1/models` readiness, then starts the FastAPI Web Demo.
- On exit or Ctrl-C, the script stops only the Planner process it started itself. It still does not call `pkill -f keep_gpu.py`, does not restart keep-alive processes, and does not touch `scripts/run_current_gpu_job.sh`.

Current GPU-side command:

```bash
bash learning_web/run_gpu_web_demo_with_deepseek_planner.sh
```

Useful defaults:

```text
Web: http://127.0.0.1:8081
Planner: http://127.0.0.1:18001/v1
Planner model dir: models/DeepSeek-V4-Flash
Planner readiness timeout: 1800 seconds
```

Verification:

```text
bash -n learning_web/run_gpu_web_demo_with_deepseek_planner.sh: OK
python3 -m unittest discover -s tests -p 'test_learning_web_gpu_script.py' -v: 2 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 58 tests OK
python3 -m unittest discover -s tests -v: 215 tests OK
```

## 2026-06-05 Runtime Bugfix Round 11

User reported one-command startup failed and pointed to `logs/deepseek_v4_flash_planner_server.log`.

Observed failure:

```text
ImportError: vllm/activation_ops... undefined symbol: torchCheckFail
```

Diagnosis:

- The environment had `torch==2.6.0` but `vllm==0.1.2`.
- That old vLLM binary extension is ABI-incompatible with torch 2.6.
- SGLang was installed, but its import path also touched `vllm._custom_ops`, so the old vLLM package broke both vLLM and SGLang startup.

Implemented:

- Upgraded the current Python environment to `vllm==0.8.5.post1` and `xgrammar==0.1.18`, matching torch 2.6 requirements.
- Added local offline repair wheels under `learning_web/wheels/` so the GPU machine can repair the same old-vLLM problem without internet.
- Updated `learning_web/run_gpu_web_demo_with_deepseek_planner.sh` and `learning_web/run_deepseek_planner_server.sh` so they automatically check vLLM before launching the Planner.
- If vLLM is too old and `REPAIR_PLANNER_RUNTIME=1` (default), the script installs `vllm==0.8.5.post1` and `xgrammar==0.1.18` from `learning_web/wheels/`, then rechecks.
- Reduced default Planner `MAX_MODEL_LEN` from `131072` to `32768` and `GPU_MEMORY_UTILIZATION` from `0.90` to `0.88` to lower startup KV-cache pressure. Planner prompts do not need 128K context.
- Added `--dtype bfloat16` to the Planner vLLM launch.

Verification:

```text
python3 import vllm: OK, vllm=0.8.5.post1
python3 import sglang: OK
bash -n learning_web/run_gpu_web_demo_with_deepseek_planner.sh: OK
bash -n learning_web/run_deepseek_planner_server.sh: OK
python3 -m unittest discover -s tests -p 'test_learning_web_gpu_script.py' -v: 3 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 59 tests OK
python3 -m unittest discover -s tests -v: 216 tests OK
```

Remaining runtime note:

- The current Codex execution environment does not expose CUDA (`libcuda.so.1` missing), so full DeepSeek model loading cannot be verified here. The original ABI import error is fixed; the next verification is to rerun the one-command script on the GPU machine and inspect the same Planner log if model loading fails for a later reason.

## 2026-06-05 Runtime Design Correction Round 12

User feedback:

- The one-command script still failed, and the user recalled previous vLLM version issues.
- The user asked why DeepSeek was being run as a separate service and whether it could be integrated like the local Qwen 72B backend call.

Findings:

- The script was still starting DeepSeek V4-Flash as an OpenAI-compatible vLLM service on port `18001`.
- After fixing the old vLLM ABI issue, vLLM failed at model config loading because `deepseek_v4` is not recognized by the installed Transformers/vLLM path.
- Installing `transformers==4.57.1` still did not make `AutoConfig.from_pretrained(models/DeepSeek-V4-Flash)` recognize `deepseek_v4` in this environment.
- The local DeepSeek README confirms the supported local path is `inference/convert.py` followed by `torchrun inference/generate.py`, not the same standard `AutoModelForCausalLM` path used by Qwen 72B.

Implemented:

- Added `TextGeneratorPlannerClient`, a Planner wrapper around any existing local text generator.
- Added app flag `--planner-use-answer-model`, which reuses the already-loaded Qwen 72B answer generator as the strong Planner inside the backend process.
- Changed `learning_web/run_gpu_web_demo_with_deepseek_planner.sh` default `PLANNER_BACKEND` from DeepSeek direct/vLLM to `qwen`.
- Default one-command startup now uses no separate Planner service and no port `18001`; it runs Planner decisions in the backend process via Qwen 72B.
- Kept `PLANNER_BACKEND=vllm` and `PLANNER_BACKEND=direct` as explicit advanced/debug options only.

Current default command:

```bash
bash learning_web/run_gpu_web_demo_with_deepseek_planner.sh
```

Current default behavior:

```text
PLANNER_BACKEND=qwen
Planner runtime: backend process, reusing Qwen2.5-72B-Instruct answer generator
No vLLM Planner service is started by default
No DeepSeek direct load is attempted by default
```

Verification:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_planner.py' -v: 4 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_app.py' -v: 5 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_gpu_script.py' -v: 3 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 61 tests OK
python3 -m unittest discover -s tests -v: 218 tests OK
```

## 2026-06-05 Runtime Model Replacement Round 13

User decision:

- Stop pursuing the DeepSeek V4-Flash path for this Web Demo.
- Replace the previous Web Demo strong-model default with `models/Qwen3.6-35B-A3B`.
- Clean DeepSeek/vLLM-specific Web Demo code after the user manually removed the model weights.

Implemented:

- Changed `learning_web/app.py` and `learning_web/model_clients.py` defaults from `models/Qwen2.5-72B-Instruct` to `models/Qwen3.6-35B-A3B` for the Web Demo strong model.
- Added the generic one-command script `learning_web/run_gpu_web_demo_with_planner.sh`.
- Simplified the Planner startup: it now only uses `--planner-use-answer-model`, reusing the loaded Qwen3 answer generator inside the backend process.
- Removed the DeepSeek-specific helper scripts:
  - `learning_web/download_deepseek_v4_flash.sh`
  - `learning_web/run_deepseek_planner_server.sh`
  - `learning_web/run_gpu_web_demo_with_deepseek_planner.sh`
- Removed the vLLM/direct/OpenAI-compatible planner launch paths from the Web Demo app entrypoint.
- Removed the direct local planner loader code that depended on DeepSeek-specific encoding helpers.
- Removed offline vLLM repair wheels from `learning_web/wheels/` because the active Web Demo path no longer uses vLLM.
- Updated `learning_web/README.md` with the new Qwen3 command and runtime behavior.

Current default command:

```bash
bash learning_web/run_gpu_web_demo_with_planner.sh
```

Current default behavior:

```text
Question model: checkpoints/best_proactive_questioner, with iter_008 fallback
Strong model: models/Qwen3.6-35B-A3B
Planner runtime: backend process, reusing the loaded Qwen3 answer generator
External planner service: none
vLLM dependency: none
```

Verification:

```text
bash -n learning_web/run_gpu_web_demo.sh: OK
bash -n learning_web/run_gpu_web_demo_with_planner.sh: OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 61 tests OK
python3 -m unittest discover -s tests -v: 218 tests OK
```

Runtime note:

- The current CPU-side workspace does not contain `models/Qwen3.6-35B-A3B`; the GPU run requires that local model directory to exist.

## 2026-06-05 Qwen3.6 Runtime Fix Round 14

User feedback:

- `Qwen3.6-35B-A3B` was downloaded, but startup still failed with `model type qwen3_5_moe` not recognized by Transformers.

Root cause:

- The previous runtime had `transformers==4.57.1`, which does not register `qwen3_5_moe`.
- Installing Transformers from `main` made `qwen3_5_moe` visible, but that dev snapshot referenced a newer torch float8 dtype not present in the existing `torch==2.6.0` environment.
- The correct local compromise is to keep torch unchanged and use a released Transformers 5.x version that supports Qwen3.6.
- Qwen3.6 is not loaded through the same plain `AutoModelForCausalLM + AutoTokenizer` path as older text-only Qwen models; its local Transformers path uses `AutoProcessor + AutoModelForImageTextToText`.

Implemented:

- Changed `HuggingFaceTextGenerator.from_pretrained()` so it reads local `config.json` and routes `model_type == qwen3_5_moe` to `AutoProcessor + AutoModelForImageTextToText`.
- Kept the existing `AutoTokenizer + AutoModelForCausalLM` path for the 7B proactive question model and other text-only checkpoints.
- Added `tests/test_learning_web_model_clients.py` to verify this loader split without loading real model weights.
- Configured the current Python environment:
  - `transformers==5.2.0`
  - `huggingface-hub==1.17.0`
  - `regex==2026.5.9`
  - `mistral-common==1.11.3`
  - `pydantic-extra-types==2.11.1`
  - kept `torch==2.6.0`

Verification:

```text
support qwen3_5_moe: True
AutoModelForImageTextToText: OK
AutoProcessor: OK
AutoConfig local Qwen3.6 model_type: qwen3_5_moe
AutoProcessor local Qwen3.6 processor: Qwen3VLProcessor
AutoModelForImageTextToText local model class: Qwen3_5MoeForConditionalGeneration
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 63 tests OK
python3 -m unittest discover -s tests -v: 220 tests OK
bash -n learning_web/run_gpu_web_demo_with_planner.sh: OK
timeout startup smoke: reached `Uvicorn running on http://127.0.0.1:8081`, then process was stopped manually
```

## 2026-06-05 Runtime Mismatch Round 15

User feedback:

- Startup still fails after the Qwen3.6 loader and environment changes.

Observed latest log:

```text
logs/learning_web_gpu_demo_with_planner.log
ValueError: The checkpoint you are trying to load has model type `qwen3_5_moe` but Transformers does not recognize this architecture.
```

Current diagnosis:

- The current shell previously verified `transformers==5.2.0` and `support qwen3_5_moe: True`.
- The latest failed run behaves like it is still using an older Transformers runtime.
- Most likely issue: the user-run script is resolving a different Python environment than the repaired one, or the log is from a stale/older run.

Documentation update:

- Added `docs/learning_web/current_runtime_issue.md` with:
  - current symptom,
  - existing code changes,
  - environment changes already tried,
  - diagnosis,
  - next implementation plan.

Next planned code change:

- Add a startup preflight check to `learning_web/run_gpu_web_demo_with_planner.sh` that prints and validates the exact Python/Transformers runtime before loading models.
- Add `PYTHON_BIN` override support so the repaired interpreter can be selected explicitly.

## 2026-06-06 Runtime Stabilization Round 16

User feedback:

- The Qwen3.6 Web Demo still failed on the GPU machine even after the model was downloaded.
- The user wanted the runtime environment to be reusable after it had been configured once, instead of reinstalling or upgrading packages on every launch.

Final diagnosis:

- `/usr/bin/python3` on the GPU machine still loads an older `transformers==4.51.1`, which does not support `qwen3_5_moe`.
- The local Qwen3.6-capable Transformers wheel can run with system `torch==2.6.0+cu124` only after a small import-time float8 compatibility shim.
- Loading Qwen3.6 through `AutoProcessor` pulls in video/torchvision paths that are unnecessary for this text-only Web Demo and can fail in the current environment.
- Installing the local torch wheel was rejected because the available wheel was `torch==2.12.0+cu130`, incompatible with the GPU driver that reports CUDA driver version 12.8. The obsolete torch/CUDA/triton wheels were later removed from `learning_web/wheels-qwen36`, leaving only the text-runtime dependencies installed by the launcher.

Implemented:

- Added `learning_web/qwen36_runtime.py` and `learning_web/qwen36_runtime_runner.py`.
- Qwen3.6 runtime now:
  - keeps system `torch==2.6.0+cu124`;
  - patches the missing `torch.float8_e8m0fnu` symbol expected by the Transformers dev wheel;
  - hides incompatible `torchvision` imports for the text-only path;
  - uses `AutoTokenizer + AutoModelForImageTextToText` for `qwen3_5_moe`, avoiding `AutoProcessor` and the video processor path.
- Updated `learning_web/run_gpu_web_demo_with_planner.sh`:
  - runs preflight before model loading;
  - creates/reuses `learning_web/.qwen36_text_torch26_venv` only when needed;
  - installs from `learning_web/wheels-qwen36` only if the venv is missing or fails preflight;
  - removed `--upgrade`, so a working venv is not updated on every launch;
  - starts through `python -m learning_web.qwen36_runtime_runner`.

Current command:

```bash
bash learning_web/run_gpu_web_demo_with_planner.sh
```

Expected current behavior:

```text
1. `/usr/bin/python3` preflight may fail because it has old Transformers.
2. The script reuses `learning_web/.qwen36_text_torch26_venv`.
3. If the venv passes preflight, package installation is skipped.
4. The app loads the 7B question model and Qwen3.6 answer/planner model.
5. Uvicorn serves the app at http://127.0.0.1:8081.
```

Verification:

```text
bash -n learning_web/run_gpu_web_demo_with_planner.sh: OK
python3 -m unittest discover -s tests -p 'test_learning_web_gpu_script.py' -v: 3 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_model_clients.py' -v: 3+ tests OK during this round
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: passed
```

## 2026-06-06 Product Behavior Round 17

User feedback:

- The frontend could show the page but sending messages sometimes appeared to have no response.
- In beginner CV dialogues, the assistant asked too many questions and failed to switch to final plan generation.
- The assistant asked beginners to choose technical concepts even after they said they did not understand the domain.
- Per-message response felt slow.

Findings:

- A log inspection showed the backend had previously started and served the page, but later `curl` found the server was not running, so stale pages could appear to send without backend processing.
- With `--planner-use-answer-model`, every answered turn can call the Qwen3.6 planner and then the 7B question model. This is the main latency source.
- The existing forced-readiness/no-progress rule ran before the old readiness judge, but needed to run before planner-driven `ask` decisions and needed broader beginner conditions.
- Starting with `你好` could route the session as a general request; the later message `想学CV` needed to restart the session as an education plan.

Implemented:

- Frontend request UX:
  - added `AbortController` timeout handling;
  - status now changes to `正在等待模型响应...` immediately after submit;
  - failures now show `请求失败，请检查后端服务是否仍在运行。` and append the error message.
- Dialogue behavior:
  - forced readiness now runs before planner decisions;
  - default max clarification turns is now `5`;
  - `run_gpu_web_demo_with_planner.sh` passes `--max-turns "$MAX_TURNS"` with default `MAX_TURNS=5`;
  - follow-up learning intent such as `想学CV` can restart a greeting/general session into `education_plan`;
  - for beginner scenarios with goal/progress expectation, time budget, and uncertainty, the service marks `ready` around the 4th answer instead of continuing to chase technical direction;
  - prompts explicitly forbid asking novices to choose `基础概念` or `技术概念`; the assistant should choose a reasonable beginner entry point in the final plan.
- Latency diagnosis:
  - added backend timing logs for `planner duration_ms`, `question duration_ms`, `readiness duration_ms`, and `final_answer duration_ms`.

Current behavior target:

```text
Example: 想学CV -> 想从事相关工作 -> 一个月 -> 1h左右 -> 没有，不太了解
Expected: status=ready, then automatic final plan generation.
Do not ask: “你希望先从哪些基础概念开始学习？”
```

Verification:

```text
python3 -m py_compile learning_web/service.py learning_web/prompts.py learning_web/scope_guard.py learning_web/model_clients.py learning_web/app.py: OK
bash -n learning_web/run_gpu_web_demo_with_planner.sh: OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 70 tests OK at that checkpoint
```

## 2026-06-06 Output Safety Round 18

User feedback:

- Final plans sometimes appeared in English.
- Later final plans leaked model-facing analysis such as `Here's a thinking process`, `Analyze User Input`, `Role/Constraint`, and `Draft Generation` before the actual Chinese plan.

Findings:

- The browser does not generate this content. `learning_web/static/app.js` only renders whatever the backend returns in `final_answer`.
- The leakage comes from the Qwen3.6 final-answer generation path.
- The first mitigation only detected mostly-English output and asked the model to rewrite. That did not cover mixed output containing an English reasoning prefix followed by a Chinese plan, and still relied on the model to obey the cleanup instruction.

Implemented:

- Prompt hardening in `learning_web/prompts.py`:
  - all user-facing output must be Simplified Chinese;
  - final answer prompt forbids English paragraphs/titles/explanations;
  - final answer prompt forbids thinking process, analysis process, drafts, role analysis, constraint analysis, and meta-comments.
- Model-client post-processing in `learning_web/model_clients.py`:
  - `_looks_mostly_english_user_output()` detects mostly-English user-facing output and triggers Chinese rewrite;
  - `_leaks_reasoning_trace()` detects reasoning markers such as `thinking process`, `Analyze User Input`, `Role:`, `Constraint:`, `Draft Generation`, and Chinese equivalents;
  - `_strip_leaked_reasoning_prefix()` deterministically removes leaked reasoning prefixes by truncating to the first real plan section, such as `一、学习目标...` or Markdown headings;
  - post-processing runs before returning the final answer to the frontend;
  - if model rewrite still leaks reasoning, the deterministic stripped plan body is used instead.

Important boundary:

```text
Thinking-process leakage is a backend/model-output problem, not a frontend rendering problem.
Frontend static refresh cannot fix old backend code. Backend restart is required after Python changes.
```

Verification:

```text
python3 -m py_compile learning_web/model_clients.py learning_web/prompts.py: OK
python3 -m unittest discover -s tests -p 'test_learning_web_model_clients.py' -v: 8 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_prompts.py' -v: 12 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 77 tests OK at that checkpoint
```

## 2026-06-06 Frontend Interaction Round 19

User feedback:

- Pressing Enter in the textarea should send the message.
- Shift+Enter should insert a newline.
- Rapid double-clicking the send button or rapidly submitting could send two messages at once, causing backend errors such as `no pending question to answer`.

Findings:

- Enter/Shift+Enter is a pure frontend behavior.
- The duplicate-submit bug is also frontend-side: disabling the button is not a reliable synchronous guard against double-clicks or repeated Enter submits.
- The backend error is correct for the second request: after the first answer is accepted, there is temporarily no pending question for the duplicate second answer.

Implemented:

- `learning_web/static/app.js`:
  - textarea `keydown` handler submits on Enter;
  - Shift+Enter is left as the browser default newline behavior;
  - Enter submit uses `form.requestSubmit()` so existing submit validation and error handling are reused;
  - added synchronous `messageSubmitting` in-flight guard;
  - duplicate submits return before reading/clearing input or calling `/api/start` or `/api/answer`;
  - reset clears the in-flight guard.

Verification:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_static_ui.py' -v: 10 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 78 tests OK
```

Browser note:

```text
Static frontend changes require a browser refresh. If the browser cached `app.js`, force-refresh the page.
Python/backend changes require restarting the Web Demo process.
```

## Current Learning Web Status as of 2026-06-06

Current active command:

```bash
bash learning_web/run_gpu_web_demo_with_planner.sh
```

Current active architecture:

```text
Frontend: learning_web/static/index.html, app.js, styles.css
Backend: FastAPI single-session app in learning_web/app.py and learning_web/service.py
Question model: checkpoints/best_proactive_questioner, fallback iter_008
Strong model: models/Qwen3.6-35B-A3B
Planner: Qwen3.6 answer generator reused in-process through --planner-use-answer-model
External planner service: none
vLLM/DeepSeek path: removed from active Web Demo path
Runtime venv: learning_web/.qwen36_text_torch26_venv, reused after successful preflight
Default max clarification turns: 5
```

Current solved issues:

- Qwen3.6 `qwen3_5_moe` runtime mismatch on GPU Python.
- Avoiding per-run package upgrades once the Qwen3.6 text runtime is configured.
- Frontend no-response confusion when backend is down or slow.
- Beginner dialogues asking too many unanswerable expert-direction questions.
- `你好 -> 想学CV` routing into the wrong mode.
- Weak question model asking novices to choose technical concepts.
- Final answers in English.
- Leaked model reasoning / thinking process in final answers.
- Enter-to-send and Shift+Enter-newline behavior.
- Duplicate frontend submits causing `no pending question to answer`.

Current limitations / open notes:

- The app is still single-session and in-memory; refresh/reset semantics are simple and not multi-user safe.
- Full model latency is expected because each answered turn can invoke Qwen3.6 planner and the 7B question model; use `duration_ms` log lines to localize slow steps.
- Backend Python changes require process restart. Static JS/CSS changes require browser refresh or force-refresh.
- This Web Demo is independent from PPO/RFT training scripts and does not modify `scripts/run_current_gpu_job.sh` or GPU keep-alive behavior.

Latest local verification snapshot:

```text
python3 -m unittest discover -s tests -p 'test_learning_web_static_ui.py' -v: 10 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_model_clients.py' -v: 8 tests OK
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v: 78 tests OK
```

