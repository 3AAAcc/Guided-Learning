# Dynamic Learning Profile Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a single-page dynamic learning-profile workspace that shows per-turn profile updates, safe explanation summaries, and a visual final roadmap without adding a database or changing PPO/RFT training code.

**Architecture:** Keep the current FastAPI single-session architecture. Add focused backend helpers for explanation events and roadmap parsing, store timeline data in `DialogueState`, extend existing service responses, and enhance the static HTML/CSS/JS app to render a three-column desktop workspace with mobile fallback. The main flow must continue working even if explanation or roadmap parsing falls back.

**Tech Stack:** Python dataclasses/unittest, FastAPI existing endpoints, static HTML/CSS/vanilla JavaScript, existing mock/local model abstractions, Playwright manual QA after implementation.

---

## File Structure

Create:

- `learning_web/explainers.py`: Convert current `DialogueState`, latest planner/readiness data, and info summary into safe explanation events and assistant explanation text.
- `learning_web/roadmap.py`: Parse model-produced roadmap JSON, provide deterministic fallback roadmap extraction from Markdown final answers, and normalize roadmap nodes.
- `tests/test_learning_web_explainers.py`: Unit tests for safe explanation event generation and status normalization.
- `tests/test_learning_web_roadmap.py`: Unit tests for roadmap parsing and fallback extraction.

Modify:

- `learning_web/dialogue_state.py`: Add `timeline` storage, reset/restart behavior, and public serialization for timeline.
- `learning_web/service.py`: Append timeline events to `/api/start`, `/api/answer`, stopped/ready responses, and add roadmap output to `/api/finalize`.
- `learning_web/info_summary.py`: Normalize planner statuses from `collected` to UI-facing `confirmed`, add `do_not_ask` status support while preserving existing tests through deliberate updates.
- `learning_web/static/index.html`: Add top status metrics, explanation/timeline panel, and roadmap container.
- `learning_web/static/app.js`: Render timeline, roadmap, assistant explanation, busy animation, and typewriter output while preserving duplicate-submit guard.
- `learning_web/static/styles.css`: Redesign the app as a restrained workspace with three columns, profile statuses, timeline nodes, roadmap nodes, and responsive mobile layout.
- `tests/test_learning_web_service.py`: Assert API responses include explanation/timeline/roadmap fields and beginner do-not-ask behavior.
- `tests/test_learning_web_static_ui.py`: Assert UI source contains the new containers/renderers/typewriter/busy states.
- `tests/test_learning_web_app.py`: Assert API flow still works with the new response fields.

Do not modify:

- `scripts/run_current_gpu_job.sh`
- `docs/gpu_commands_current.md`
- PPO/RFT training scripts
- Checkpoints or model files

Note on existing dirty files:

- `learning_web/model_clients.py` and `tests/test_learning_web_model_clients.py` already have unrelated uncommitted changes. Do not revert them. If implementation needs to touch `model_clients.py`, first re-read the current diff and preserve the existing changes.

---

### Task 1: Dialogue State Timeline

**Files:**
- Modify: `learning_web/dialogue_state.py`
- Test: `tests/test_learning_web_service.py`

- [ ] **Step 1: Write failing service test for timeline presence**

Append this test method to `LearningWebServiceTest` in `tests/test_learning_web_service.py`:

```python
    def test_start_response_includes_initial_timeline(self):
        service = LearningDemoService(models=MockLearningModels(questions=["你有什么基础？"]))

        result = service.start("我想学 CV")

        self.assertIn("timeline", result)
        self.assertEqual(len(result["timeline"]), 1)
        self.assertEqual(result["timeline"][0]["turn"], 0)
        self.assertEqual(result["timeline"][0]["event_type"], "session_start")
```

- [ ] **Step 2: Run the failing test**

Run:

```bash
python3 -m unittest tests.test_learning_web_service.LearningWebServiceTest.test_start_response_includes_initial_timeline -v
```

Expected: FAIL because `timeline` is not returned yet.

- [ ] **Step 3: Add timeline state fields and methods**

In `learning_web/dialogue_state.py`, add a new field to `DialogueState`:

```python
    timeline: list[dict[str, object]] = field(default_factory=list)
```

Add methods:

```python
    def add_timeline_event(self, event: dict[str, object]) -> None:
        if not isinstance(event, dict):
            return
        normalized = dict(event)
        normalized.setdefault("turn", self.turn_count)
        normalized.setdefault("event_type", "profile_update")
        self.timeline.append(normalized)

    def latest_timeline_event(self) -> dict[str, object] | None:
        return self.timeline[-1] if self.timeline else None
```

In `restart()`, reset:

```python
        self.timeline = []
```

In `to_public_dict()`, include:

```python
            "timeline": self.timeline,
```

- [ ] **Step 4: Run the same test**

Run:

```bash
python3 -m unittest tests.test_learning_web_service.LearningWebServiceTest.test_start_response_includes_initial_timeline -v
```

Expected: still FAIL until service responses create and return the timeline.

- [ ] **Step 5: Commit state-only change only after Task 2 passes**

Do not commit yet. Task 2 completes the first test.

---

### Task 2: Safe Explanation Events

**Files:**
- Create: `learning_web/explainers.py`
- Modify: `learning_web/service.py`
- Test: `tests/test_learning_web_explainers.py`
- Test: `tests/test_learning_web_service.py`

- [ ] **Step 1: Write explainer unit tests**

Create `tests/test_learning_web_explainers.py`:

```python
import unittest

from learning_web.dialogue_state import DialogueState
from learning_web.explainers import build_assistant_explanation, build_explanation_event, normalize_profile_status


class LearningWebExplainersTest(unittest.TestCase):
    def test_normalize_profile_status_maps_planner_statuses(self):
        self.assertEqual(normalize_profile_status("collected"), "confirmed")
        self.assertEqual(normalize_profile_status("inferred"), "inferred")
        self.assertEqual(normalize_profile_status("missing"), "missing")
        self.assertEqual(normalize_profile_status("do_not_ask"), "do_not_ask")
        self.assertEqual(normalize_profile_status("unknown"), "missing")

    def test_build_explanation_event_uses_safe_summary_not_chain_of_thought(self):
        state = DialogueState(user_input="我想学CV")
        state.add_question("你有什么目标？")
        state.add_answer("想以后从事相关工作，但现在不了解")
        state.slot_states = {
            "学习目标": {"status": "collected", "value": "从事相关工作", "source": "用户回答", "reason": "明确目标"},
            "学习阶段": {"status": "inferred", "value": "入门探索", "reason": "用户不了解方向"},
        }
        state.do_not_ask = ["不要再问专业技术方向"]
        state.next_question_goal = "确认每天可投入时间"

        event = build_explanation_event(state, event_type="profile_update")

        self.assertEqual(event["turn"], 1)
        self.assertEqual(event["event_type"], "profile_update")
        self.assertIn("学习目标", event["confirmed"])
        self.assertIn("学习阶段", event["inferred"])
        self.assertIn("不要再问专业技术方向", event["do_not_ask"])
        self.assertEqual(event["next_question_goal"], "确认每天可投入时间")
        serialized = str(event).lower()
        self.assertNotIn("thinking process", serialized)
        self.assertNotIn("chain-of-thought", serialized)

    def test_build_assistant_explanation_prefers_next_question_goal(self):
        event = {
            "summary": "已记录目标偏就业。",
            "missing": ["可投入时间"],
            "next_question_goal": "确认学习节奏",
        }

        text = build_assistant_explanation(event, status="asking")

        self.assertIn("已记录目标偏就业", text)
        self.assertIn("确认学习节奏", text)
        self.assertNotIn("思维链", text)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run explainer tests to verify failure**

Run:

```bash
python3 -m unittest tests.test_learning_web_explainers -v
```

Expected: FAIL because `learning_web.explainers` does not exist.

- [ ] **Step 3: Implement `learning_web/explainers.py`**

Create `learning_web/explainers.py`:

```python
from __future__ import annotations

from typing import Any

from learning_web.dialogue_state import DialogueState


STATUS_MAP = {
    "collected": "confirmed",
    "confirmed": "confirmed",
    "inferred": "inferred",
    "missing": "missing",
    "unknown": "missing",
    "do_not_ask": "do_not_ask",
    "stopped": "do_not_ask",
}


def normalize_profile_status(status: str) -> str:
    return STATUS_MAP.get(str(status or "").strip(), "missing")


def _slot_names_by_status(state: DialogueState, target: str) -> list[str]:
    slot_states = getattr(state, "slot_states", {})
    if not isinstance(slot_states, dict):
        return []
    names: list[str] = []
    for slot, info in slot_states.items():
        if not isinstance(info, dict):
            continue
        if normalize_profile_status(str(info.get("status", ""))) == target:
            label = str(slot).strip()
            if label:
                names.append(label)
    return names


def _missing_from_readiness(state: DialogueState) -> list[str]:
    readiness = state.readiness if isinstance(state.readiness, dict) else {}
    missing = readiness.get("missing", []) if isinstance(readiness, dict) else []
    if not isinstance(missing, list):
        return []
    return [str(item).strip() for item in missing if str(item).strip()]


def _last_answer(state: DialogueState) -> str:
    if not state.history:
        return ""
    return state.history[-1].answer.strip()


def build_explanation_event(state: DialogueState, event_type: str = "profile_update") -> dict[str, Any]:
    confirmed = _slot_names_by_status(state, "confirmed")
    inferred = _slot_names_by_status(state, "inferred")
    missing = _missing_from_readiness(state)
    for slot in _slot_names_by_status(state, "missing"):
        if slot not in missing:
            missing.append(slot)
    do_not_ask = [str(item).strip() for item in getattr(state, "do_not_ask", []) if str(item).strip()]
    next_goal = str(getattr(state, "next_question_goal", "")).strip()

    if event_type == "session_start":
        title = "开始构建学习画像"
        summary = "已识别用户的初始需求，接下来会通过澄清问题补全画像。"
    elif confirmed or inferred:
        title = "更新学习画像"
        pieces = []
        if confirmed:
            pieces.append("确认：" + "、".join(confirmed[:3]))
        if inferred:
            pieces.append("推断：" + "、".join(inferred[:3]))
        summary = "；".join(pieces) + "。"
    elif do_not_ask:
        title = "调整追问边界"
        summary = "已记录不适合继续追问的方向，后续会避免重复或过难的问题。"
    else:
        title = "记录本轮回答"
        summary = "已记录用户回答，并继续判断还需要补充哪些信息。"

    event: dict[str, Any] = {
        "turn": state.turn_count,
        "event_type": event_type,
        "title": title,
        "summary": summary,
        "confirmed": confirmed,
        "inferred": inferred,
        "missing": missing,
        "do_not_ask": do_not_ask,
        "next_question_goal": next_goal,
        "evidence_quotes": [_last_answer(state)] if _last_answer(state) else [],
    }
    return event


def build_assistant_explanation(event: dict[str, Any], status: str = "asking") -> str:
    summary = str(event.get("summary", "")).strip() or "已更新当前画像。"
    missing = [str(item).strip() for item in event.get("missing", []) if str(item).strip()] if isinstance(event.get("missing", []), list) else []
    next_goal = str(event.get("next_question_goal", "")).strip()
    if status == "ready":
        return f"{summary} 信息已经足够，我会基于当前画像生成方案。"
    if next_goal:
        return f"{summary} 下一步我会先{next_goal}。"
    if missing:
        return f"{summary} 目前还缺少：{'、'.join(missing[:3])}。"
    return summary
```

- [ ] **Step 4: Wire explanation events into service responses**

In `learning_web/service.py`, import:

```python
from learning_web.explainers import build_assistant_explanation, build_explanation_event
```

Add helper methods to `LearningDemoService`:

```python
    def _append_timeline_event(self, event_type: str = "profile_update") -> dict[str, object]:
        state = self._require_state()
        event = build_explanation_event(state, event_type=event_type)
        state.add_timeline_event(event)
        return event

    def _timeline_payload(self, event: dict[str, object] | None = None) -> dict[str, object]:
        state = self._require_state()
        current = event if event is not None else state.latest_timeline_event()
        return {
            "timeline_event": current,
            "timeline": state.timeline,
        }
```

In `start()`, after `state.add_question(question)`, add:

```python
        event = self._append_timeline_event("session_start")
        return self._asking_response(question, event)
```

Change `_asking_response` signature:

```python
    def _asking_response(self, question: str, event: dict[str, object] | None = None) -> dict[str, object]:
```

Inside `_asking_response`, compute:

```python
        timeline_payload = self._timeline_payload(event)
        assistant_explanation = build_assistant_explanation(timeline_payload["timeline_event"] or {}, status="asking")
```

and include in the returned dict:

```python
            "assistant_explanation": assistant_explanation,
            **timeline_payload,
```

In `_ready_response()`, before return:

```python
        event = self._append_timeline_event("ready")
        timeline_payload = self._timeline_payload(event)
        assistant_explanation = build_assistant_explanation(event, status="ready")
```

and include:

```python
            "assistant_explanation": assistant_explanation,
            **timeline_payload,
```

In `_stopped_response()`, append a stopped event and include the same fields:

```python
        event = self._append_timeline_event("stopped")
        timeline_payload = self._timeline_payload(event)
```

For asking responses after planner/readiness, pass no explicit event. Because planner decisions have just updated state, call `_append_timeline_event("profile_update")` immediately before `_asking_response(question)` in `answer()` branches that ask another question.

- [ ] **Step 5: Run tests for Tasks 1-2**

Run:

```bash
python3 -m unittest tests.test_learning_web_explainers tests.test_learning_web_service.LearningWebServiceTest.test_start_response_includes_initial_timeline -v
```

Expected: PASS.

- [ ] **Step 6: Commit backend timeline/explainer changes**

Commit only these files:

```bash
git add learning_web/dialogue_state.py learning_web/explainers.py learning_web/service.py tests/test_learning_web_explainers.py tests/test_learning_web_service.py
git commit -m "feat: add dynamic profile explanation timeline"
```

---

### Task 3: Profile Summary Status Normalization

**Files:**
- Modify: `learning_web/info_summary.py`
- Test: `tests/test_learning_web_info_summary.py`
- Test: `tests/test_learning_web_service.py`

- [ ] **Step 1: Update info summary tests for UI-facing statuses**

In `tests/test_learning_web_info_summary.py`, update expected statuses:

```python
self.assertEqual(by_key["learning_goal"]["status"], "confirmed")
self.assertEqual(by_key["prior_knowledge"]["status"], "confirmed")
self.assertEqual(by_key["time_budget"]["status"], "confirmed")
```

For adaptive collected fields, expect `confirmed` instead of `collected`.

Add:

```python
    def test_summary_adds_do_not_ask_items(self):
        state = DialogueState(user_input="我想学 CV")
        state.do_not_ask = ["不要再问专业技术方向"]

        summary = summarize_collected_info(state)

        self.assertTrue(any(item["status"] == "do_not_ask" for item in summary))
        self.assertTrue(any("专业技术方向" in item["value"] for item in summary))
```

- [ ] **Step 2: Run updated tests to verify failure**

Run:

```bash
python3 -m unittest tests.test_learning_web_info_summary -v
```

Expected: FAIL because current code still emits `collected` and no `do_not_ask` rows.

- [ ] **Step 3: Normalize statuses in `info_summary.py`**

Import:

```python
from learning_web.explainers import normalize_profile_status
```

Add helper:

```python
def _with_do_not_ask(state: DialogueState, summary: list[dict[str, str]]) -> list[dict[str, str]]:
    items = [str(item).strip() for item in getattr(state, "do_not_ask", []) if str(item).strip()]
    for index, value in enumerate(items, start=1):
        summary.append({
            "key": f"do_not_ask_{index}",
            "label": "不再追问",
            "status": "do_not_ask",
            "value": value,
        })
    return summary
```

Whenever adding a collected/inferred/missing/unknown status, pass it through `normalize_profile_status()`. For example:

```python
summary.append({"key": category.key, "label": category.label, "status": normalize_profile_status(status), "value": value})
```

At each non-blocked return path, wrap with:

```python
return _with_do_not_ask(state, summary)
```

- [ ] **Step 4: Run info summary and service tests**

Run:

```bash
python3 -m unittest tests.test_learning_web_info_summary tests.test_learning_web_service -v
```

Expected: PASS after updating service tests that expected `collected` to now expect `confirmed`.

- [ ] **Step 5: Commit status normalization**

```bash
git add learning_web/info_summary.py tests/test_learning_web_info_summary.py tests/test_learning_web_service.py
git commit -m "feat: normalize learning profile statuses"
```

---

### Task 4: Roadmap Parser and Finalize Output

**Files:**
- Create: `learning_web/roadmap.py`
- Modify: `learning_web/service.py`
- Test: `tests/test_learning_web_roadmap.py`
- Test: `tests/test_learning_web_service.py`
- Test: `tests/test_learning_web_app.py`

- [ ] **Step 1: Write roadmap tests**

Create `tests/test_learning_web_roadmap.py`:

```python
import unittest

from learning_web.roadmap import fallback_extract_roadmap, normalize_roadmap, parse_roadmap_json


class LearningWebRoadmapTest(unittest.TestCase):
    def test_parse_roadmap_json_accepts_fenced_json(self):
        parsed = parse_roadmap_json('```json\n{"roadmap":[{"stage":"阶段 1","title":"建立直觉","duration":"第1周","tasks":["看案例"],"rationale":["零基础"],"checkpoints":["能说清任务"]}]}\n```')

        self.assertEqual(parsed[0]["title"], "建立直觉")
        self.assertEqual(parsed[0]["tasks"], ["看案例"])
        self.assertEqual(parsed[0]["rationale"], ["零基础"])

    def test_fallback_extract_roadmap_from_markdown_headings(self):
        markdown = "# 个性化学习方案\n## 阶段 1：建立 CV 直觉\n- 看两个案例\n## 阶段 2：Python 图像基础\n- 完成小练习"

        roadmap = fallback_extract_roadmap(markdown)

        self.assertEqual([item["title"] for item in roadmap], ["建立 CV 直觉", "Python 图像基础"])
        self.assertEqual(roadmap[0]["stage"], "阶段 1")

    def test_normalize_roadmap_limits_empty_fields(self):
        roadmap = normalize_roadmap([{"title": "入门", "tasks": "看案例", "rationale": ["零基础"]}])

        self.assertEqual(roadmap[0]["stage"], "阶段 1")
        self.assertEqual(roadmap[0]["tasks"], ["看案例"])
        self.assertEqual(roadmap[0]["checkpoints"], [])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run roadmap tests to verify failure**

Run:

```bash
python3 -m unittest tests.test_learning_web_roadmap -v
```

Expected: FAIL because `learning_web.roadmap` does not exist.

- [ ] **Step 3: Implement `learning_web/roadmap.py`**

Create `learning_web/roadmap.py`:

```python
from __future__ import annotations

import json
import re
from typing import Any

from learning_web.model_clients import strip_markdown_fence


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def normalize_roadmap(raw: Any) -> list[dict[str, object]]:
    items = raw.get("roadmap", raw) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    normalized: list[dict[str, object]] = []
    for index, item in enumerate(items[:6], start=1):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        stage = str(item.get("stage", "")).strip() or f"阶段 {index}"
        normalized.append({
            "stage": stage,
            "title": title,
            "duration": str(item.get("duration", "")).strip(),
            "tasks": _as_str_list(item.get("tasks", [])),
            "rationale": _as_str_list(item.get("rationale", [])),
            "checkpoints": _as_str_list(item.get("checkpoints", [])),
        })
    return normalized


def parse_roadmap_json(text: str) -> list[dict[str, object]]:
    try:
        return normalize_roadmap(json.loads(strip_markdown_fence(text)))
    except Exception:
        return []


def fallback_extract_roadmap(markdown: str) -> list[dict[str, object]]:
    lines = str(markdown or "").splitlines()
    nodes: list[dict[str, object]] = []
    heading_pattern = re.compile(r"^\s*#{1,3}\s*(?:阶段\s*([0-9一二三四五六七八九十]+)[：:、.\s]*)?(.+?)\s*$")
    for line in lines:
        match = heading_pattern.match(line)
        if not match:
            continue
        title = match.group(2).strip()
        if not title or "方案" in title and not nodes:
            continue
        stage_num = match.group(1)
        stage = f"阶段 {stage_num}" if stage_num else f"阶段 {len(nodes) + 1}"
        nodes.append({
            "stage": stage,
            "title": title,
            "duration": "",
            "tasks": [],
            "rationale": [],
            "checkpoints": [],
        })
        if len(nodes) >= 6:
            break
    if nodes:
        return nodes
    return [{
        "stage": "阶段 1",
        "title": "执行当前个性化方案",
        "duration": "",
        "tasks": [],
        "rationale": [],
        "checkpoints": [],
    }]
```

- [ ] **Step 4: Add roadmap to finalize response**

In `learning_web/service.py`, import:

```python
from learning_web.roadmap import fallback_extract_roadmap
```

In `finalize()`, after `final_answer`:

```python
        roadmap = fallback_extract_roadmap(final_answer)
```

Add to returned dict:

```python
            "roadmap": roadmap,
            "timeline": state.timeline,
            "timeline_event": state.latest_timeline_event(),
```

- [ ] **Step 5: Add service/API tests for roadmap**

In `tests/test_learning_web_service.py`, update `test_finalize_generates_final_answer`:

```python
self.assertIn("roadmap", result)
self.assertTrue(result["roadmap"])
```

In `tests/test_learning_web_app.py`, update `test_start_answer_finalize_flow`:

```python
self.assertIn("roadmap", final.json())
```

- [ ] **Step 6: Run roadmap/API tests**

Run:

```bash
python3 -m unittest tests.test_learning_web_roadmap tests.test_learning_web_service tests.test_learning_web_app -v
```

Expected: PASS.

- [ ] **Step 7: Commit roadmap changes**

```bash
git add learning_web/roadmap.py learning_web/service.py tests/test_learning_web_roadmap.py tests/test_learning_web_service.py tests/test_learning_web_app.py
git commit -m "feat: add final plan roadmap output"
```

---

### Task 5: Static HTML Structure

**Files:**
- Modify: `learning_web/static/index.html`
- Test: `tests/test_learning_web_static_ui.py`

- [ ] **Step 1: Write static UI structure test**

Add to `LearningWebStaticUiTest`:

```python
    def test_dynamic_profile_workspace_regions_exist(self):
        html = INDEX.read_text(encoding="utf-8")

        self.assertIn('class="app-status"', html)
        self.assertIn('id="profileCount"', html)
        self.assertIn('id="missingCount"', html)
        self.assertIn('id="timeline"', html)
        self.assertIn('id="roadmapPanel"', html)
        self.assertIn('id="roadmap"', html)
```

- [ ] **Step 2: Run static test to verify failure**

Run:

```bash
python3 -m unittest tests.test_learning_web_static_ui.LearningWebStaticUiTest.test_dynamic_profile_workspace_regions_exist -v
```

Expected: FAIL because new containers do not exist.

- [ ] **Step 3: Update `index.html` structure**

Inside `.topbar`, add a compact status meter block:

```html
<div class="app-status" aria-label="画像状态">
  <span>已确认 <strong id="profileCount">0</strong></span>
  <span>缺失 <strong id="missingCount">0</strong></span>
  <span id="phaseText">澄清中</span>
</div>
```

Inside `.workspace`, keep the existing `aside.info-panel`, keep `.conversation`, and add:

```html
<aside class="timeline-panel" aria-label="画像构建时序">
  <h2>画像构建轨迹</h2>
  <div id="timeline" class="timeline"></div>
</aside>
```

Inside `#finalPanel`, after `#finalAnswer`, add:

```html
<section id="roadmapPanel" class="roadmap-panel hidden" aria-label="学习路线图">
  <h3>可视化学习路线</h3>
  <div id="roadmap" class="roadmap"></div>
</section>
```

- [ ] **Step 4: Run static structure test**

Run:

```bash
python3 -m unittest tests.test_learning_web_static_ui.LearningWebStaticUiTest.test_dynamic_profile_workspace_regions_exist -v
```

Expected: PASS.

- [ ] **Step 5: Commit HTML structure**

```bash
git add learning_web/static/index.html tests/test_learning_web_static_ui.py
git commit -m "feat: add dynamic profile workspace markup"
```

---

### Task 6: Frontend Renderers and Typewriter

**Files:**
- Modify: `learning_web/static/app.js`
- Test: `tests/test_learning_web_static_ui.py`

- [ ] **Step 1: Add static tests for frontend renderers**

Add to `LearningWebStaticUiTest`:

```python
    def test_dynamic_profile_frontend_renderers_exist(self):
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn("function renderTimeline", js)
        self.assertIn("function renderRoadmap", js)
        self.assertIn("function typeAssistantText", js)
        self.assertIn("assistant_explanation", js)
        self.assertIn("profileCount", js)
        self.assertIn("missingCount", js)
```

- [ ] **Step 2: Run static renderer test to verify failure**

Run:

```bash
python3 -m unittest tests.test_learning_web_static_ui.LearningWebStaticUiTest.test_dynamic_profile_frontend_renderers_exist -v
```

Expected: FAIL because renderers do not exist.

- [ ] **Step 3: Add DOM bindings**

At the top of `learning_web/static/app.js`, add:

```javascript
const timeline = document.getElementById("timeline");
const roadmapPanel = document.getElementById("roadmapPanel");
const roadmap = document.getElementById("roadmap");
const profileCount = document.getElementById("profileCount");
const missingCount = document.getElementById("missingCount");
const phaseText = document.getElementById("phaseText");
const TYPE_DELAY_MS = 12;
```

- [ ] **Step 4: Add typewriter helper**

Add:

```javascript
function sleep(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

async function typeAssistantText(element, text) {
  const content = String(text || "");
  element.textContent = "";
  for (const char of content) {
    element.textContent += char;
    messages.scrollTop = messages.scrollHeight;
    await sleep(TYPE_DELAY_MS);
  }
}

async function appendAssistantMessage(text) {
  const div = document.createElement("div");
  div.className = "message assistant";
  messages.appendChild(div);
  await typeAssistantText(div, text);
}
```

Keep `appendMessage()` for user/error messages.

- [ ] **Step 5: Add status counters and timeline renderer**

Add:

```javascript
function updateProfileCounters(items) {
  const rows = Array.isArray(items) ? items : [];
  const confirmed = rows.filter((item) => item.status === "confirmed" || item.status === "collected").length;
  const missing = rows.filter((item) => item.status === "missing").length;
  profileCount.textContent = String(confirmed);
  missingCount.textContent = String(missing);
}

function renderTimeline(events) {
  timeline.innerHTML = "";
  const rows = Array.isArray(events) ? events : [];
  if (!rows.length) {
    const empty = document.createElement("p");
    empty.className = "timeline-empty";
    empty.textContent = "对话开始后会显示画像构建过程。";
    timeline.appendChild(empty);
    return;
  }
  for (const event of rows) {
    const node = document.createElement("details");
    node.className = "timeline-node";
    node.open = rows.indexOf(event) === rows.length - 1;
    const summary = document.createElement("summary");
    summary.textContent = `Turn ${event.turn ?? 0} ${event.title || "画像更新"}`;
    const body = document.createElement("div");
    body.className = "timeline-body";
    body.innerHTML = `
      <p>${escapeHtml(event.summary || "已更新画像。")}</p>
      <dl>
        <dt>已确认</dt><dd>${escapeHtml((event.confirmed || []).join("、") || "无")}</dd>
        <dt>模型推断</dt><dd>${escapeHtml((event.inferred || []).join("、") || "无")}</dd>
        <dt>仍缺少</dt><dd>${escapeHtml((event.missing || []).join("、") || "无")}</dd>
        <dt>不再追问</dt><dd>${escapeHtml((event.do_not_ask || []).join("、") || "无")}</dd>
      </dl>
    `;
    node.appendChild(summary);
    node.appendChild(body);
    timeline.appendChild(node);
  }
}
```

- [ ] **Step 6: Add roadmap renderer**

Add:

```javascript
function renderRoadmap(items) {
  roadmap.innerHTML = "";
  const rows = Array.isArray(items) ? items : [];
  if (!rows.length) {
    roadmapPanel.classList.add("hidden");
    return;
  }
  roadmapPanel.classList.remove("hidden");
  for (const item of rows) {
    const node = document.createElement("article");
    node.className = "roadmap-node";
    const tasks = (item.tasks || []).map((task) => `<li>${escapeHtml(task)}</li>`).join("");
    const rationale = (item.rationale || []).map((text) => `<li>${escapeHtml(text)}</li>`).join("");
    const checkpoints = (item.checkpoints || []).map((text) => `<li>${escapeHtml(text)}</li>`).join("");
    node.innerHTML = `
      <div class="roadmap-stage">${escapeHtml(item.stage || "")}</div>
      <h4>${escapeHtml(item.title || "学习阶段")}</h4>
      ${item.duration ? `<p class="roadmap-duration">${escapeHtml(item.duration)}</p>` : ""}
      ${tasks ? `<h5>任务</h5><ul>${tasks}</ul>` : ""}
      ${rationale ? `<h5>个性化依据</h5><ul>${rationale}</ul>` : ""}
      ${checkpoints ? `<h5>检查点</h5><ul>${checkpoints}</ul>` : ""}
    `;
    roadmap.appendChild(node);
  }
}
```

- [ ] **Step 7: Use renderers in response handling**

In `renderInfoSummary(items)`, call:

```javascript
updateProfileCounters(rows);
```

Add `do_not_ask` handling:

```javascript
    } else if (item.status === "do_not_ask") {
      value.textContent = item.value || "不再追问";
```

In `handleAssistantResponse(data)`, replace direct assistant append with:

```javascript
  if (data.assistant_explanation) {
    await appendAssistantMessage(data.assistant_explanation);
  }
  if (data.assistant_message) {
    await appendAssistantMessage(data.assistant_message);
  }
```

Then call:

```javascript
  renderTimeline(data.timeline);
  phaseText.textContent = data.status === "ready" ? "生成中" : data.status === "stopped" ? "已停止" : "澄清中";
```

In `finalizePlan()`, after rendering final answer:

```javascript
    renderTimeline(data.timeline);
    renderRoadmap(data.roadmap);
    phaseText.textContent = "已完成";
```

In reset handler, clear:

```javascript
    renderTimeline([]);
    renderRoadmap([]);
    profileCount.textContent = "0";
    missingCount.textContent = "0";
    phaseText.textContent = "澄清中";
```

- [ ] **Step 8: Run static UI tests**

Run:

```bash
python3 -m unittest tests.test_learning_web_static_ui -v
```

Expected: PASS.

- [ ] **Step 9: Commit frontend behavior**

```bash
git add learning_web/static/app.js tests/test_learning_web_static_ui.py
git commit -m "feat: render profile timeline and roadmap"
```

---

### Task 7: Workspace Styling

**Files:**
- Modify: `learning_web/static/styles.css`
- Test: `tests/test_learning_web_static_ui.py`

- [ ] **Step 1: Add static CSS test**

Add to `LearningWebStaticUiTest`:

```python
    def test_dynamic_profile_workspace_styles_exist(self):
        css = CSS.read_text(encoding="utf-8")

        self.assertIn(".timeline-panel", css)
        self.assertIn(".timeline-node", css)
        self.assertIn(".roadmap-node", css)
        self.assertIn(".info-item.do_not_ask", css)
        self.assertIn("@media (max-width: 900px)", css)
        self.assertIn("@media (prefers-reduced-motion: reduce)", css)
```

- [ ] **Step 2: Run CSS test to verify failure**

Run:

```bash
python3 -m unittest tests.test_learning_web_static_ui.LearningWebStaticUiTest.test_dynamic_profile_workspace_styles_exist -v
```

Expected: FAIL because CSS is not added.

- [ ] **Step 3: Update workspace CSS**

In `learning_web/static/styles.css`, adjust root/page layout:

```css
.chat-panel {
  width: min(1440px, 100%);
}

.workspace {
  grid-template-columns: 280px minmax(420px, 1fr) 320px;
}
```

Add status bar styles:

```css
.app-status {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  color: var(--muted);
  font-size: 13px;
}

.app-status span {
  padding: 6px 8px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: #f8fafc;
}
```

Add do-not-ask style:

```css
.info-item.do_not_ask {
  border-color: #d4b5ff;
  background: #f8f3ff;
}
```

Add timeline styles:

```css
.timeline-panel {
  min-height: 0;
  padding: 16px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow: auto;
}

.timeline-panel h2 {
  font-size: 16px;
  margin-bottom: 12px;
}

.timeline {
  display: grid;
  gap: 10px;
}

.timeline-empty {
  color: var(--muted);
  font-size: 14px;
}

.timeline-node {
  border-left: 3px solid var(--accent);
  padding: 10px 10px 10px 12px;
  background: #f8fafc;
  border-radius: 6px;
}

.timeline-node summary {
  cursor: pointer;
  font-weight: 700;
  font-size: 13px;
}

.timeline-body {
  margin-top: 8px;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.55;
}

.timeline-body dl {
  display: grid;
  grid-template-columns: 72px 1fr;
  gap: 4px 8px;
}

.timeline-body dt {
  color: var(--text);
  font-weight: 700;
}
```

Add roadmap styles:

```css
.roadmap-panel {
  margin-top: 20px;
  border-top: 1px solid var(--line);
  padding-top: 16px;
}

.roadmap {
  display: grid;
  gap: 12px;
}

.roadmap-node {
  padding: 14px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #fbfcfe;
}

.roadmap-stage,
.roadmap-duration {
  color: var(--muted);
  font-size: 13px;
}

.roadmap-node h4 {
  margin: 4px 0 8px;
}

.roadmap-node h5 {
  margin: 10px 0 4px;
  font-size: 13px;
}
```

Add responsive and reduced-motion blocks:

```css
@media (max-width: 900px) {
  .workspace {
    grid-template-columns: 1fr;
  }

  .timeline-panel {
    max-height: 360px;
  }
}

@media (prefers-reduced-motion: reduce) {
  *,
  *::before,
  *::after {
    animation-duration: 0.001ms !important;
    transition-duration: 0.001ms !important;
  }
}
```

- [ ] **Step 4: Run static UI tests**

Run:

```bash
python3 -m unittest tests.test_learning_web_static_ui -v
```

Expected: PASS.

- [ ] **Step 5: Commit styling**

```bash
git add learning_web/static/styles.css tests/test_learning_web_static_ui.py
git commit -m "style: add dynamic profile workspace layout"
```

---

### Task 8: Integration Test Pass

**Files:**
- Modify as needed based on failures, preserving existing dirty changes in `model_clients.py`.

- [ ] **Step 1: Run focused Web Demo tests**

Run:

```bash
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v
```

Expected: PASS.

- [ ] **Step 2: Run full test suite**

Run:

```bash
python3 -m unittest discover -s tests -v
```

Expected: PASS. If non-Web tests fail due unrelated local environment constraints, record the exact failing tests and error.

- [ ] **Step 3: Run mock server smoke**

Start:

```bash
python3 -m learning_web.app --mock --mock-planner --host 127.0.0.1 --port 8080
```

In a second shell:

```bash
curl -s http://127.0.0.1:8080/api/health
curl -s -X POST http://127.0.0.1:8080/api/start -H 'Content-Type: application/json' -d '{"user_input":"我想学CV"}'
curl -s -X POST http://127.0.0.1:8080/api/answer -H 'Content-Type: application/json' -d '{"answer":"想以后从事相关工作"}'
curl -s -X POST http://127.0.0.1:8080/api/finalize
```

Expected:

```text
/api/start includes assistant_explanation, timeline, info_summary
/api/answer includes timeline_event and timeline
/api/finalize includes final_answer and roadmap
```

- [ ] **Step 4: Commit any integration fixes**

If fixes were needed:

```bash
git add <changed-files>
git commit -m "fix: stabilize dynamic profile demo flow"
```

If no fixes were needed, do not create an empty commit.

---

### Task 9: Playwright Visual QA

**Files:**
- No planned source files unless visual QA finds bugs.

- [ ] **Step 1: Write QA inventory before browser testing**

Create a short checklist in the execution notes:

```text
Claims to verify:
- Desktop shows profile, chat, and timeline without overlap.
- Mobile remains usable in one column.
- Typewriter/busy state appears while waiting/rendering.
- Timeline updates after each answer.
- Roadmap appears after finalization.
- Duplicate submit guard still prevents double sends.

Off-happy-path:
- Backend stopped/timeout error restores input.
- Reset during or after final answer clears timeline and roadmap.
```

- [ ] **Step 2: Start mock dev server**

Run in a persistent session:

```bash
python3 -m learning_web.app --mock --mock-planner --host 127.0.0.1 --port 8080
```

- [ ] **Step 3: Use Playwright interactive if available**

If `js_repl` Playwright tooling is available, follow the `playwright-interactive` skill:

```text
Desktop viewport: 1600x900, URL http://127.0.0.1:8080
Mobile viewport: 390x844, URL http://127.0.0.1:8080
```

Functional script:

```text
1. Submit “我想学CV”
2. Submit “想以后从事相关工作”
3. Submit “每天 1h 左右”
4. Click 生成方案 if auto-finalize has not happened
5. Screenshot final desktop and mobile states
```

Expected:

```text
No overlapping text
Timeline has multiple Turn nodes
Profile counters update
Roadmap is visible in final state
Input and buttons remain usable
```

- [ ] **Step 4: Fallback if Playwright is unavailable**

If Playwright tooling is unavailable in this environment, record that limitation and rely on:

```bash
python3 -m unittest discover -s tests -p 'test_learning_web_*.py' -v
```

plus mock HTTP smoke from Task 8.

- [ ] **Step 5: Commit visual QA fixes**

If visual fixes were needed:

```bash
git add learning_web/static/index.html learning_web/static/app.js learning_web/static/styles.css tests/test_learning_web_static_ui.py
git commit -m "fix: polish dynamic profile workspace UI"
```

---

## Self-Review

Spec coverage:

- Single-page, no database: covered by architecture, non-modified files, and reset/refresh behavior.
- Safe explanation summaries: covered by Tasks 2 and 6.
- Dynamic profile statuses: covered by Task 3 and frontend render updates.
- Timeline visualization: covered by Tasks 1, 2, 5, 6, and 7.
- Final roadmap: covered by Task 4 and frontend Tasks 5-7.
- Frontend quality and responsive layout: covered by Tasks 5-7 and Playwright QA.
- Error fallback: covered by existing app timeout/reset handling plus roadmap/explainer fallbacks.
- Training boundary: explicitly excluded from modified files.

Placeholder scan:

- No TBD/TODO placeholders are used.
- Every new module has concrete functions and tests.
- Commands include expected outcomes.

Type consistency:

- API response fields use `assistant_explanation`, `timeline_event`, `timeline`, and `roadmap` consistently.
- Profile status values are `confirmed`, `inferred`, `missing`, and `do_not_ask`.
- Roadmap nodes use `stage`, `title`, `duration`, `tasks`, `rationale`, and `checkpoints`.
