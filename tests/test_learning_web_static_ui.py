import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "learning_web/static/index.html"
APP_JS = ROOT / "learning_web/static/app.js"
CSS = ROOT / "learning_web/static/styles.css"


class LearningWebStaticUiTest(unittest.TestCase):
    def test_ready_response_auto_finalizes(self):
        text = APP_JS.read_text(encoding="utf-8")

        self.assertIn("async function handleAssistantResponse", text)
        self.assertIn("await finalizePlan()", text)
        self.assertIn('data.status === "ready"', text)

    def test_final_answer_uses_markdown_renderer_not_plain_text(self):
        html = INDEX.read_text(encoding="utf-8")
        js = APP_JS.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")

        self.assertIn('id="finalAnswer" class="final-content"', html)
        self.assertNotIn('<pre id="finalAnswer"', html)
        self.assertIn("function renderMarkdown", js)
        self.assertIn("finalAnswer.innerHTML = renderMarkdown", js)
        self.assertIn(".final-content h1", css)
        self.assertIn(".final-content ul", css)

    def test_markdown_renderer_keeps_regex_and_join_escaped_in_javascript_source(self):
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn(r'String(markdown || "").split(/\r?\n/)', js)
        self.assertIn(r'return html.join("\n");', js)

    def test_final_title_and_status_use_dynamic_output_label(self):
        html = INDEX.read_text(encoding="utf-8")
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn('id="finalTitle"', html)
        self.assertIn('const finalTitle = document.getElementById("finalTitle")', js)
        self.assertIn('data.final_output_label || "方案"', js)
        self.assertIn('finalTitle.textContent = finalOutputLabel', js)

    def test_stopped_response_does_not_finalize_and_resets_started_flag(self):
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn('data.status === "stopped"', js)
        self.assertIn('started = false;', js)
        self.assertIn('当前请求没有进入学习方案生成流程。', js)

    def test_markdown_renderer_supports_fourth_level_headings(self):
        js = APP_JS.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")

        self.assertIn(r"line.match(/^(#{1,6})\s+(.+)$/)", js)
        self.assertIn(".final-content h4", css)

    def test_info_panel_displays_inferred_planner_slots(self):
        js = APP_JS.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")

        self.assertIn('item.status === "inferred"', js)
        self.assertIn('value.textContent = item.value || "已推断"', js)
        self.assertIn(".info-item.inferred", css)

    def test_submit_shows_waiting_status_and_request_timeout(self):
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn("const REQUEST_TIMEOUT_MS", js)
        self.assertIn("AbortController", js)
        self.assertIn("正在等待模型响应", js)
        self.assertIn("请求超时", js)
        self.assertIn("出错了：", js)

    def test_enter_submits_and_shift_enter_keeps_newline(self):
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn('input.addEventListener("keydown"', js)
        self.assertIn('event.key !== "Enter"', js)
        self.assertIn("event.shiftKey", js)
        self.assertIn("event.preventDefault()", js)
        self.assertIn("form.requestSubmit()", js)

    def test_submit_uses_in_flight_guard_to_prevent_duplicate_messages(self):
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn("let messageSubmitting = false", js)
        self.assertIn("if (messageSubmitting) return", js)
        self.assertIn("messageSubmitting = true", js)
        self.assertIn("messageSubmitting = false", js)
        submit_start = js.index('form.addEventListener("submit"')
        self.assertLess(js.index("if (messageSubmitting) return", submit_start), js.index('postJson("/api/', submit_start))

    def test_dynamic_profile_workspace_regions_exist(self):
        html = INDEX.read_text(encoding="utf-8")

        self.assertIn('class="app-status"', html)
        self.assertIn('id="profileCount"', html)
        self.assertIn('id="missingCount"', html)
        self.assertIn('id="timeline"', html)
        self.assertIn('id="roadmapPanel"', html)
        self.assertIn('id="roadmap"', html)

    def test_assistant_response_combines_explanation_and_question_in_one_message_card(self):
        js = APP_JS.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")

        self.assertIn("function appendAssistantResponse", js)
        self.assertIn("assistant-reasoning", js)
        self.assertIn("assistant-question", js)
        self.assertIn("思考摘要", js)
        self.assertIn("继续追问", js)
        self.assertNotIn("await appendAssistantMessage(data.assistant_explanation);", js)
        self.assertIn(".message.assistant.composite", css)
        self.assertIn(".assistant-section-label", css)
        self.assertIn(".assistant-loading", css)

    def test_timeline_panel_has_right_column_card_structure(self):
        css = CSS.read_text(encoding="utf-8")
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn("grid-template-columns: minmax(260px, 300px) minmax(460px, 1fr) minmax(340px, 380px)", css)
        self.assertIn(".timeline-panel::before", css)
        self.assertIn(".timeline-node-index", css)
        self.assertIn(".timeline-node-content", css)
        self.assertIn("timeline-node-index", js)
        self.assertIn("timeline-node-content", js)

    def test_workspace_columns_have_fixed_height_and_internal_scrollbars(self):
        css = CSS.read_text(encoding="utf-8")

        self.assertIn("height: clamp(520px, calc(100vh - 250px), 760px)", css)
        self.assertIn(""".info-panel,
.timeline-panel,
.conversation""", css)
        self.assertIn("height: 100%;", css)
        self.assertIn(".info-summary", css)
        self.assertIn("overflow-y: auto", css)
        self.assertIn(".messages", css)
        self.assertIn("min-height: 0", css)
        self.assertIn(".final-panel", css)
        self.assertIn("max-height: 44%", css)

    def test_dynamic_profile_frontend_renderers_exist(self):
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn("function renderTimeline", js)
        self.assertIn("function renderRoadmap", js)
        self.assertIn("function typeAssistantText", js)
        self.assertIn("assistant_explanation", js)
        self.assertIn("profileCount", js)
        self.assertIn("missingCount", js)

    def test_dynamic_profile_workspace_styles_exist(self):
        css = CSS.read_text(encoding="utf-8")

        self.assertIn(".timeline-panel", css)
        self.assertIn(".timeline-node", css)
        self.assertIn(".roadmap-node", css)
        self.assertIn(".info-item.do_not_ask", css)
        self.assertIn("@media (max-width: 900px)", css)
        self.assertIn("@media (prefers-reduced-motion: reduce)", css)


if __name__ == "__main__":
    unittest.main()
