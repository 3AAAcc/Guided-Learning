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

    def test_static_assets_are_cache_busted_from_index(self):
        html = INDEX.read_text(encoding="utf-8")

        self.assertRegex(html, r'href="/static/styles\.css\?v=[^"]+"')
        self.assertRegex(html, r'src="/static/app\.js\?v=[^"]+"')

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

    def test_final_panel_is_separate_result_region_below_composer(self):
        html = INDEX.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")
        js = APP_JS.read_text(encoding="utf-8")

        composer_index = html.index('<form id="chatForm"')
        final_index = html.index('<section id="finalPanel"')
        self.assertLess(composer_index, final_index)
        self.assertIn('class="final-panel result-panel hidden"', html)
        self.assertNotIn("max-height: 44%", css)
        self.assertIn("finalPanel.scrollIntoView", js)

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

    def test_submit_adds_visible_pending_assistant_message_before_fetch_returns(self):
        js = APP_JS.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")

        self.assertIn("function appendPendingAssistantMessage", js)
        self.assertIn("const pendingAssistant = appendPendingAssistantMessage()", js)
        self.assertIn("await handleAssistantResponse(data, pendingAssistant)", js)
        self.assertIn(".message.assistant.pending", css)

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
        self.assertIn(".timeline-node:not(:last-child)::after", css)
        self.assertIn(".timeline-node:not(:first-child)::before", css)
        self.assertIn("timeline-node-index", js)
        self.assertIn("timeline-node-content", js)

    def test_timeline_renderer_uses_detailed_profile_values_and_reasons(self):
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn("formatTimelineItems(event.confirmed_details", js)
        self.assertIn("formatTimelineItems(event.inferred_details", js)
        self.assertIn("formatTimelineItems(event.do_not_ask_details", js)
        self.assertIn("reasoning_details", js)
        self.assertIn("timeline-reasoning", js)

    def test_empty_timeline_does_not_render_vertical_track(self):
        css = CSS.read_text(encoding="utf-8")
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn(".timeline.has-events::before", css)
        self.assertNotIn(".timeline::before", css)
        self.assertIn('timeline.classList.toggle("has-events", rows.length > 0)', js)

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
        self.assertIn(".result-panel", css)

    def test_dynamic_profile_frontend_renderers_exist(self):
        js = APP_JS.read_text(encoding="utf-8")

        self.assertIn("function renderTimeline", js)
        self.assertIn("function renderRoadmap", js)
        self.assertIn("function typeAssistantText", js)
        self.assertIn("assistant_explanation", js)
        self.assertIn("profileCount", js)
        self.assertIn("missingCount", js)



    def test_visual_learning_route_prefers_semantic_view_over_raw_graph(self):
        js = APP_JS.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")

        self.assertIn("function renderVisualLearningRoute", js)
        self.assertIn("function tidyRouteText", js)
        self.assertIn("用户\\s+画像", js)
        self.assertIn("学习\\s+目标", js)
        self.assertIn("data.visual_view", js)
        self.assertIn("visual_view", js)
        self.assertIn("semantic-route", js)
        self.assertIn("route-profile-panel", js)
        self.assertIn("route-user-node", js)
        self.assertIn("route-prereq-chain", js)
        self.assertIn("route-weakness", js)
        self.assertIn("route-feedback", js)
        self.assertIn("renderRoadmap(data.roadmap, data.learning_graph, data.visual_view)", js)
        self.assertIn(".semantic-route", css)
        self.assertIn(".route-profile-panel", css)
        self.assertIn(".route-user-node", css)
        self.assertIn(".route-weakness", css)
        self.assertIn(".route-feedback", css)

    def test_visual_learning_route_uses_roomier_adaptive_canvas(self):
        css = CSS.read_text(encoding="utf-8")

        self.assertIn("width: max(100%, 1360px)", css)
        self.assertIn("min-height: 470px", css)
        self.assertIn("grid-template-columns: minmax(280px, 360px)", css)
        self.assertIn("gap: 24px 34px", css)
        self.assertIn("min-height: 350px", css)
        self.assertIn("width: 104px", css)
        self.assertIn("grid-template-columns: minmax(260px, 0.9fr) auto minmax(380px, 1.35fr) auto", css)
        self.assertIn("white-space: normal", css)
        self.assertIn("-webkit-line-clamp: 2", css)
        self.assertIn("padding: 12px 14px", css)

    def test_visual_learning_route_separates_weakness_and_feedback_lanes(self):
        css = CSS.read_text(encoding="utf-8")

        self.assertIn('grid-template-areas:', css)
        self.assertIn('"goal recommend tasks expose"', css)
        self.assertIn('"spacer spacer weakness weakness"', css)
        self.assertIn("grid-area: weakness", css)
        self.assertIn("grid-template-columns: minmax(260px, 0.9fr) auto minmax(380px, 1.35fr) auto", css)
        self.assertIn("grid-template-columns: repeat(3, minmax(180px, 1fr)) auto minmax(320px, 0.9fr)", css)
        self.assertIn('"knowledge-a knowledge-b knowledge-c check feedback"', css)
        self.assertIn("grid-area: knowledge-a", css)
        self.assertIn("grid-area: feedback", css)

    def test_roadmap_renderer_builds_graph_when_learning_graph_is_available(self):
        js = APP_JS.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")

        self.assertIn("function renderLearningGraph", js)
        self.assertIn("data.learning_graph", js)
        self.assertIn("graph.nodes", js)
        self.assertIn("graph.edges", js)
        self.assertIn("learning-graph", js)
        self.assertIn("graph-node ${nodeType}", js)
        self.assertIn('node.type === "profile"', js)
        self.assertIn('node.type === "task"', js)
        self.assertIn('node.type === "knowledge"', js)
        self.assertIn("graph-edge-label", js)
        self.assertIn(".learning-graph", css)
        self.assertIn(".graph-node.profile", css)
        self.assertIn(".graph-node.task", css)
        self.assertIn(".graph-node.knowledge", css)
        self.assertIn(".graph-edge-label", css)

    def test_learning_graph_draws_svg_arrow_edges_between_nodes(self):
        js = APP_JS.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")

        self.assertIn("function createGraphEdgeLayer", js)
        self.assertIn("const MAX_VISIBLE_GRAPH_EDGES", js)
        self.assertIn("function selectVisibleGraphEdges", js)
        self.assertIn("function drawGraphEdges", js)
        self.assertIn("graph-edge-svg", js)
        self.assertIn("graph-arrowhead", js)
        self.assertIn("querySelector(`[data-node-id=", js)
        self.assertIn("getBoundingClientRect()", js)
        self.assertIn('createElementNS(SVG_NS, "path")', js)
        self.assertIn("marker-end", js)
        self.assertIn("ResizeObserver", js)
        self.assertIn("drawGraphEdgesNow()", js)
        self.assertIn("const visibleEdges = selectVisibleGraphEdges(nodes, edges)", js)
        self.assertIn("watchGraphEdges(roadmap, edgeLayer, visibleEdges)", js)
        self.assertIn(".graph-edge-svg", css)
        self.assertIn(".graph-edge-path", css)
        self.assertIn(".graph-edge-path.primary", css)
        self.assertIn(".graph-edge-path.secondary", css)
        self.assertIn(".graph-edge-panel.collapsed", css)

    def test_learning_graph_uses_compact_adaptive_layout(self):
        js = APP_JS.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")

        self.assertIn("function compactGraphText", js)
        self.assertIn('div.title = `${node.label || "节点"}', js)
        self.assertIn("nodeMetaById", js)
        self.assertIn('edge.priority || "secondary"', js)
        self.assertIn('roadmap.classList.toggle("dense-graph"', js)
        self.assertIn("graph-column ${className} ${groupNodes.length > 5 ? \"many\" : \"\"}", js)
        self.assertIn('if (label === "画像约束") score -= 120', js)
        self.assertIn("width: max(100%, 920px)", css)
        self.assertIn("grid-template-columns: minmax(138px, 190px)", css)
        self.assertIn("column-gap: clamp(18px, 3.2vw, 54px)", css)
        self.assertIn("min-height: 38px", css)
        self.assertIn("white-space: nowrap", css)
        self.assertIn("text-overflow: ellipsis", css)

    def test_roadmap_renderer_keeps_timeline_fallback(self):
        js = APP_JS.read_text(encoding="utf-8")
        css = CSS.read_text(encoding="utf-8")

        self.assertIn("roadmap-flow", js)
        self.assertIn("roadmap-step", js)
        self.assertIn("roadmap-arrow", js)
        self.assertIn("item.user_state", js)
        self.assertIn("item.next_condition", js)
        self.assertIn("画像依据", js)
        self.assertIn("进入下一步", js)
        self.assertIn(".roadmap-flow", css)
        self.assertIn(".roadmap-step", css)
        self.assertIn(".roadmap-arrow", css)
        self.assertIn(".roadmap-next-condition", css)

    def test_dynamic_profile_workspace_styles_exist(self):
        css = CSS.read_text(encoding="utf-8")

        self.assertIn(".timeline-panel", css)
        self.assertIn(".timeline-node", css)
        self.assertIn(".roadmap-step", css)
        self.assertIn(".info-item.do_not_ask", css)
        self.assertIn("@media (max-width: 900px)", css)
        self.assertIn("@media (prefers-reduced-motion: reduce)", css)


if __name__ == "__main__":
    unittest.main()
