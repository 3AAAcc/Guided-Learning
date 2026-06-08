const messages = document.getElementById("messages");
const form = document.getElementById("chatForm");
const input = document.getElementById("messageInput");
const statusText = document.getElementById("statusText");
const sendButton = document.getElementById("sendButton");
const resetButton = document.getElementById("resetButton");
const finalizeButton = document.getElementById("finalizeButton");
const finalPanel = document.getElementById("finalPanel");
const finalAnswer = document.getElementById("finalAnswer");
const finalTitle = document.getElementById("finalTitle");
const infoSummary = document.getElementById("infoSummary");
const timeline = document.getElementById("timeline");
const roadmapPanel = document.getElementById("roadmapPanel");
const roadmap = document.getElementById("roadmap");
const profileCount = document.getElementById("profileCount");
const missingCount = document.getElementById("missingCount");
const phaseText = document.getElementById("phaseText");
const copyFinalButton = document.getElementById("copyFinalButton");
const downloadFinalButton = document.getElementById("downloadFinalButton");
const REQUEST_TIMEOUT_MS = 180000;
const TYPE_DELAY_MS = 12;
const SVG_NS = "http://www.w3.org/2000/svg";
const MAX_VISIBLE_GRAPH_EDGES = 18;

let started = false;
let readyForFinal = false;
let finalAnswerMarkdown = "";
let finalOutputLabel = "学习方案";
let finalizing = false;
let messageSubmitting = false;
let graphResizeObserver = null;
let graphResizeHandler = null;

function appendMessage(role, text) {
  const div = document.createElement("div");
  div.className = `message ${role}`;
  div.textContent = text;
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
  return div;
}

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
  const div = appendMessage("assistant", "");
  await typeAssistantText(div, text);
}

function createAssistantLoading() {
  const loading = document.createElement("span");
  loading.className = "assistant-loading";
  loading.setAttribute("aria-hidden", "true");
  loading.innerHTML = "<i></i><i></i><i></i>";
  return loading;
}

function appendAssistantSection(parent, className, labelText) {
  const section = document.createElement("div");
  section.className = className;

  const label = document.createElement("div");
  label.className = "assistant-section-label";
  label.textContent = labelText;

  const content = document.createElement("div");
  content.className = "assistant-section-content";

  section.appendChild(label);
  section.appendChild(content);
  parent.appendChild(section);
  return content;
}

function appendPendingAssistantMessage() {
  const div = document.createElement("div");
  div.className = "message assistant composite pending";
  const content = appendAssistantSection(div, "assistant-question", "正在响应");
  content.appendChild(createAssistantLoading());
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
  return div;
}

async function appendAssistantResponse(explanation, question, status, existingMessage = null) {
  const hasExplanation = String(explanation || "").trim();
  const hasQuestion = String(question || "").trim();
  if (!hasExplanation && !hasQuestion) {
    if (existingMessage) existingMessage.remove();
    return;
  }

  const div = existingMessage || document.createElement("div");
  div.className = "message assistant composite";
  div.innerHTML = "";

  let reasoningContent = null;
  if (hasExplanation) {
    reasoningContent = appendAssistantSection(div, "assistant-reasoning", "思考摘要");
  }

  let questionContent = null;
  if (hasQuestion) {
    const label = status === "ready" ? "生成状态" : status === "stopped" ? "提示" : "继续追问";
    questionContent = appendAssistantSection(div, "assistant-question", label);
    questionContent.appendChild(createAssistantLoading());
  }

  if (!existingMessage) {
    messages.appendChild(div);
  }
  messages.scrollTop = messages.scrollHeight;

  if (reasoningContent) {
    reasoningContent.textContent = hasExplanation;
  }
  if (questionContent) {
    await sleep(160);
    questionContent.innerHTML = "";
    await typeAssistantText(questionContent, hasQuestion);
  }
}

async function postJson(url, payload) {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  let response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload ? JSON.stringify(payload) : undefined,
      signal: controller.signal,
    });
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error("请求超时：模型响应时间过长，请确认后端仍在运行。");
    }
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
  }
  const rawText = await response.text();
  let data = {};
  if (rawText) {
    try {
      data = JSON.parse(rawText);
    } catch (error) {
      data = { detail: rawText };
    }
  }
  if (!response.ok) {
    throw new Error(data.detail || "请求失败");
  }
  return data;
}

function setBusy(isBusy) {
  sendButton.disabled = isBusy;
  finalizeButton.disabled = isBusy || !started;
  resetButton.disabled = isBusy;
}

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderInlineMarkdown(text) {
  return escapeHtml(text).replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

function closeList(html, listType) {
  if (!listType) return;
  html.push(`</${listType}>`);
}

function renderMarkdown(markdown) {
  const html = [];
  let listType = null;
  for (const rawLine of String(markdown || "").split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) {
      closeList(html, listType);
      listType = null;
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      closeList(html, listType);
      listType = null;
      const level = heading[1].length;
      html.push(`<h${level}>${renderInlineMarkdown(heading[2])}</h${level}>`);
      continue;
    }
    const unordered = line.match(/^[-*]\s+(.+)$/);
    if (unordered) {
      if (listType !== "ul") {
        closeList(html, listType);
        listType = "ul";
        html.push("<ul>");
      }
      html.push(`<li>${renderInlineMarkdown(unordered[1])}</li>`);
      continue;
    }
    const ordered = line.match(/^\d+[.、]\s+(.+)$/);
    if (ordered) {
      if (listType !== "ol") {
        closeList(html, listType);
        listType = "ol";
        html.push("<ol>");
      }
      html.push(`<li>${renderInlineMarkdown(ordered[1])}</li>`);
      continue;
    }
    closeList(html, listType);
    listType = null;
    html.push(`<p>${renderInlineMarkdown(line)}</p>`);
  }
  closeList(html, listType);
  return html.join("\n");
}

function updateProfileCounters(items) {
  const rows = Array.isArray(items) ? items : [];
  const confirmed = rows.filter((item) => item.status === "confirmed" || item.status === "collected").length;
  const missing = rows.filter((item) => item.status === "missing").length;
  profileCount.textContent = String(confirmed);
  missingCount.textContent = String(missing);
}

function renderInfoSummary(items) {
  infoSummary.innerHTML = "";
  const rows = Array.isArray(items) ? items : [];
  updateProfileCounters(rows);
  if (!rows.length) {
    const empty = document.createElement("p");
    empty.className = "info-empty";
    empty.textContent = "开始对话后会显示。";
    infoSummary.appendChild(empty);
    return;
  }
  for (const item of rows) {
    const row = document.createElement("div");
    row.className = `info-item ${item.status || "unknown"}`;

    const label = document.createElement("div");
    label.className = "info-label";
    label.textContent = item.label || item.key || "信息";

    const value = document.createElement("div");
    value.className = "info-value";
    if (item.status === "confirmed" || item.status === "collected") {
      value.textContent = item.value || "已明确";
    } else if (item.status === "inferred") {
      value.textContent = item.value || "已推断";
    } else if (item.status === "missing") {
      value.textContent = item.value || "待补充";
    } else if (item.status === "do_not_ask") {
      value.textContent = item.value || "不再追问";
    } else {
      value.textContent = item.value || "未明确";
    }

    row.appendChild(label);
    row.appendChild(value);
    infoSummary.appendChild(row);
  }
}

function normalizeTimelineItem(item) {
  if (item && typeof item === "object") {
    return item.text || item.value || item.label || "";
  }
  return String(item || "");
}

function formatTimelineItems(primaryItems, fallbackItems) {
  const primary = Array.isArray(primaryItems) ? primaryItems.map(normalizeTimelineItem).filter(Boolean) : [];
  const fallback = Array.isArray(fallbackItems) ? fallbackItems.map(normalizeTimelineItem).filter(Boolean) : [];
  const rows = primary.length ? primary : fallback;
  return rows.join("、") || "无";
}

function renderTimeline(events) {
  timeline.innerHTML = "";
  const rows = Array.isArray(events) ? events : [];
  timeline.classList.toggle("has-events", rows.length > 0);
  if (!rows.length) {
    const empty = document.createElement("p");
    empty.className = "timeline-empty";
    empty.textContent = "对话开始后会显示画像构建过程。";
    timeline.appendChild(empty);
    return;
  }
  rows.forEach((event, index) => {
    const node = document.createElement("article");
    node.className = `timeline-node ${index === rows.length - 1 ? "current" : ""}`;

    const marker = document.createElement("div");
    marker.className = "timeline-node-index";
    marker.textContent = String(event.turn ?? index);

    const content = document.createElement("div");
    content.className = "timeline-node-content";

    const confirmed = formatTimelineItems(event.confirmed_details, event.confirmed);
    const inferred = formatTimelineItems(event.inferred_details, event.inferred);
    const missing = formatTimelineItems(event.missing_details, event.missing);
    const doNotAsk = formatTimelineItems(event.do_not_ask_details, event.do_not_ask);
    const reasoning = formatTimelineItems(event.reasoning_details, []);
    const goal = event.next_question_goal ? `<p class="timeline-goal">下一问：${escapeHtml(event.next_question_goal)}</p>` : "";
    const reasoningBlock = reasoning !== "无"
      ? `<div class="timeline-reasoning"><strong>推断依据</strong><p>${escapeHtml(reasoning)}</p></div>`
      : "";

    content.innerHTML = `
      <div class="timeline-node-top">
        <span>Turn ${escapeHtml(event.turn ?? index)}</span>
        <strong>${escapeHtml(event.title || "画像更新")}</strong>
      </div>
      <p>${escapeHtml(event.summary || "已更新画像。")}</p>
      ${reasoningBlock}
      ${goal}
      <dl>
        <dt>已确认</dt><dd>${escapeHtml(confirmed)}</dd>
        <dt>模型推断</dt><dd>${escapeHtml(inferred)}</dd>
        <dt>仍缺少</dt><dd>${escapeHtml(missing)}</dd>
        <dt>不再追问</dt><dd>${escapeHtml(doNotAsk)}</dd>
      </dl>
    `;

    node.appendChild(marker);
    node.appendChild(content);
    timeline.appendChild(node);
  });
}

function renderRoadmapList(label, values, className) {
  const rows = Array.isArray(values) ? values.filter(Boolean) : [];
  if (!rows.length) return "";
  const items = rows.map((value) => `<li>${escapeHtml(value)}</li>`).join("");
  return `<section class="roadmap-detail ${className}"><h5>${label}</h5><ul>${items}</ul></section>`;
}

function disconnectGraphResizeObserver() {
  if (graphResizeObserver) {
    graphResizeObserver.disconnect();
    graphResizeObserver = null;
  }
  if (graphResizeHandler) {
    window.removeEventListener("resize", graphResizeHandler);
    graphResizeHandler = null;
  }
}

function createGraphEdgeLayer() {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.classList.add("graph-edge-svg");
  svg.setAttribute("aria-hidden", "true");
  const defs = document.createElementNS(SVG_NS, "defs");
  const marker = document.createElementNS(SVG_NS, "marker");
  marker.id = "graph-arrowhead";
  marker.setAttribute("viewBox", "0 0 10 10");
  marker.setAttribute("refX", "9");
  marker.setAttribute("refY", "5");
  marker.setAttribute("markerWidth", "7");
  marker.setAttribute("markerHeight", "7");
  marker.setAttribute("orient", "auto-start-reverse");
  const arrow = document.createElementNS(SVG_NS, "path");
  arrow.setAttribute("d", "M 0 0 L 10 5 L 0 10 z");
  arrow.classList.add("graph-arrowhead");
  marker.appendChild(arrow);
  defs.appendChild(marker);
  svg.appendChild(defs);
  return svg;
}

function graphPoint(rect, containerRect, side) {
  const x = side === "left" ? rect.left : side === "right" ? rect.right : rect.left + rect.width / 2;
  return {
    x: x - containerRect.left,
    y: rect.top + rect.height / 2 - containerRect.top,
  };
}

function graphEdgeScore(edge, nodeMetaById) {
  const label = String(edge.label || "");
  const sourceType = nodeMetaById.get(String(edge.source || ""))?.type || "";
  const targetType = nodeMetaById.get(String(edge.target || ""))?.type || "";
  let score = 0;
  if (label === "反馈更新") score += 110;
  if (label === "目标驱动") score += 105;
  if (label === "对应练习") score += 96;
  if (label === "检查达成") score += 92;
  if (label === "阶段推进") score += 86;
  if (label === "画像约束") score -= 120;
  if (label === "先修后续") score += 68;
  if (sourceType === "user" && targetType === "task") score += 35;
  if (sourceType === "task" && ["knowledge", "checkpoint"].includes(targetType)) score += 25;
  if (sourceType === "knowledge" && targetType === "checkpoint") score += 18;
  if (sourceType === "feedback" && targetType === "task") score += 24;
  if (label === "画像字段") score -= 120;
  return score;
}

function selectVisibleGraphEdges(nodes, edges) {
  const nodeMetaById = new Map(nodes.map((node) => [String(node.id || ""), node]));
  const sorted = (Array.isArray(edges) ? edges : [])
    .map((edge, index) => ({ ...edge, score: graphEdgeScore(edge, nodeMetaById), index }))
    .filter((edge) => edge.score > 0)
    .sort((a, b) => b.score - a.score || a.index - b.index);
  const selected = [];
  const seen = new Set();
  const outgoingCounts = new Map();
  const incomingCounts = new Map();

  for (const edge of sorted) {
    const sourceId = String(edge.source || "");
    const targetId = String(edge.target || "");
    const key = `${sourceId}->${targetId}:${edge.label || ""}`;
    if (!sourceId || !targetId || seen.has(key)) continue;
    const sourceType = nodeMetaById.get(sourceId)?.type || "";
    const targetType = nodeMetaById.get(targetId)?.type || "";
    const sourceLimit = sourceType === "profile" ? 0 : sourceType === "task" ? 3 : 2;
    const targetLimit = targetType === "task" ? 5 : targetType === "knowledge" ? 2 : 3;
    if ((outgoingCounts.get(sourceId) || 0) >= sourceLimit) continue;
    if ((incomingCounts.get(targetId) || 0) >= targetLimit) continue;

    seen.add(key);
    outgoingCounts.set(sourceId, (outgoingCounts.get(sourceId) || 0) + 1);
    incomingCounts.set(targetId, (incomingCounts.get(targetId) || 0) + 1);
    selected.push({ ...edge, priority: edge.score >= 96 ? "primary" : "secondary" });
    if (selected.length >= MAX_VISIBLE_GRAPH_EDGES) break;
  }

  if (selected.length) return selected;
  return (Array.isArray(edges) ? edges : []).slice(0, MAX_VISIBLE_GRAPH_EDGES).map((edge) => ({
    ...edge,
    priority: "secondary",
  }));
}

function drawGraphEdges(container, svg, edges) {
  for (const item of Array.from(svg.querySelectorAll(".graph-edge-path"))) {
    item.remove();
  }
  const containerRect = container.getBoundingClientRect();
  for (const edge of edges) {
    const sourceId = String(edge.source || "");
    const targetId = String(edge.target || "");
    if (!sourceId || !targetId) continue;
    const sourceEl = container.querySelector(`[data-node-id="${sourceId}"]`);
    const targetEl = container.querySelector(`[data-node-id="${targetId}"]`);
    if (!sourceEl || !targetEl) continue;
    const sourceRect = sourceEl.getBoundingClientRect();
    const targetRect = targetEl.getBoundingClientRect();
    const forward = sourceRect.left <= targetRect.left;
    const source = graphPoint(sourceRect, containerRect, forward ? "right" : "left");
    const target = graphPoint(targetRect, containerRect, forward ? "left" : "right");
    const distance = Math.max(52, Math.abs(target.x - source.x));
    const bend = Math.min(120, distance * 0.36);
    const c1x = source.x + (forward ? bend : -bend);
    const c2x = target.x - (forward ? bend : -bend);

    const path = document.createElementNS(SVG_NS, "path");
    path.classList.add("graph-edge-path", edge.priority || "secondary");
    path.setAttribute("d", `M ${source.x} ${source.y} C ${c1x} ${source.y}, ${c2x} ${target.y}, ${target.x} ${target.y}`);
    path.setAttribute("marker-end", "url(#graph-arrowhead)");
    const title = document.createElementNS(SVG_NS, "title");
    title.textContent = String(edge.label || "关联");
    path.appendChild(title);
    svg.appendChild(path);
  }
}

function watchGraphEdges(container, svg, edges) {
  const drawGraphEdgesNow = () => drawGraphEdges(container, svg, edges);
  requestAnimationFrame(drawGraphEdgesNow);
  if (typeof ResizeObserver !== "undefined") {
    graphResizeObserver = new ResizeObserver(() => drawGraphEdgesNow());
    graphResizeObserver.observe(container);
    for (const node of container.querySelectorAll("[data-node-id]")) {
      graphResizeObserver.observe(node);
    }
  }
  graphResizeHandler = drawGraphEdgesNow;
  window.addEventListener("resize", graphResizeHandler);
}

function graphNodeDetail(node) {
  const detail = String(node.detail || "").trim();
  const status = String(node.status || "").trim();
  if (detail && status) return `${detail} · ${status}`;
  return detail || status;
}

function compactGraphText(text, maxLength = 64) {
  const value = String(text || "").replace(/\s+/g, " ").trim();
  if (value.length <= maxLength) return value;
  return `${value.slice(0, Math.max(0, maxLength - 1))}…`;
}

function renderGraphNode(node) {
  const div = document.createElement("article");
  const nodeType = String(node.type || "unknown");
  div.className = `graph-node ${nodeType}`;
  div.dataset.nodeId = String(node.id || "");
  const detail = graphNodeDetail(node);
  const detailLimit = ["knowledge", "checkpoint"].includes(nodeType) ? 54 : 34;
  div.title = `${node.label || "节点"}${detail ? `\n${detail}` : ""}`;
  div.innerHTML = `
    <div class="graph-node-type">${escapeHtml(nodeType)}</div>
    <h4>${escapeHtml(compactGraphText(node.label || "节点", 24))}</h4>
    ${detail ? `<p>${escapeHtml(compactGraphText(detail, detailLimit))}</p>` : ""}
  `;
  return div;
}

function tidyRouteText(text) {
  return String(text || "")
    .replace(/用户\s+画像/g, "用户画像")
    .replace(/学习\s+目标/g, "学习目标")
    .replace(/知识\s+点/g, "知识点")
    .replace(/\s+/g, " ")
    .trim();
}

function semanticCard(item, className, labelText) {
  const card = document.createElement("article");
  card.className = `route-card ${className}`;
  const title = tidyRouteText(item && typeof item === "object" ? item.title || "节点" : String(item || "节点"));
  const detail = tidyRouteText(item && typeof item === "object" ? item.detail || "" : "");
  card.title = `${title}${detail ? `\n${detail}` : ""}`;
  card.innerHTML = `
    <div class="route-card-type">${escapeHtml(labelText)}</div>
    <h4>${escapeHtml(title)}</h4>
    ${detail ? `<p>${escapeHtml(detail)}</p>` : ""}
  `;
  return card;
}

function renderRouteArrow(label, className = "") {
  return `<span class="route-arrow ${className}">${escapeHtml(label)}</span>`;
}

function renderVisualLearningRoute(visual_view) {
  disconnectGraphResizeObserver();
  roadmap.innerHTML = "";
  roadmap.className = "roadmap semantic-route";

  const profile = visual_view.profile || {};
  const profileFields = Array.isArray(profile.fields) ? profile.fields.slice(0, 6) : [];
  const profilePanel = document.createElement("section");
  profilePanel.className = "route-profile-panel";
  profilePanel.innerHTML = `<h4>${escapeHtml(tidyRouteText(profile.title || "用户画像"))}</h4>`;
  const profileList = document.createElement("dl");
  for (const field of profileFields) {
    const label = field && typeof field === "object" ? tidyRouteText(field.label || "信息") : "信息";
    const value = field && typeof field === "object" ? tidyRouteText(field.value || "已确认") : tidyRouteText(field || "已确认");
    profileList.innerHTML += `<dt>${escapeHtml(label)}</dt><dd>${escapeHtml(value)}</dd>`;
  }
  profilePanel.appendChild(profileList);

  const center = document.createElement("section");
  center.className = "route-center";
  center.innerHTML = `
    <div class="route-user-node">
      <span>USER</span>
      <strong>${escapeHtml(tidyRouteText(visual_view.user?.title || "用户A"))}</strong>
      <small>${escapeHtml(tidyRouteText(visual_view.user?.detail || "当前学习者"))}</small>
    </div>
  `;

  const prereq = document.createElement("section");
  prereq.className = "route-prereq-chain";
  prereq.innerHTML = `<h4>知识先修链</h4>`;
  const prereqNodes = document.createElement("div");
  prereqNodes.className = "route-chain-nodes";
  const chain = Array.isArray(visual_view.prerequisite_chain) ? visual_view.prerequisite_chain.slice(0, 4) : [];
  chain.forEach((item, index) => {
    prereqNodes.appendChild(semanticCard(item, "route-knowledge", "知识点"));
    if (index < chain.length - 1) {
      const arrow = document.createElement("span");
      arrow.className = "route-chain-arrow";
      arrow.textContent = "先修于";
      prereqNodes.appendChild(arrow);
    }
  });
  prereq.appendChild(prereqNodes);

  const main = document.createElement("section");
  main.className = "route-main-flow";
  main.appendChild(semanticCard(visual_view.learning_goal || {}, "route-goal", "学习目标"));
  main.insertAdjacentHTML("beforeend", renderRouteArrow("推荐"));
  const taskGroup = document.createElement("div");
  taskGroup.className = "route-task-group";
  const tasks = Array.isArray(visual_view.recommended_tasks) ? visual_view.recommended_tasks.slice(0, 2) : [];
  for (const task of tasks) taskGroup.appendChild(semanticCard(task, "route-task", "学习任务"));
  main.appendChild(taskGroup);
  main.insertAdjacentHTML("beforeend", renderRouteArrow("暴露", "alert"));
  main.appendChild(semanticCard(visual_view.weakness || {}, "route-weakness", "薄弱点"));

  const lower = document.createElement("section");
  lower.className = "route-lower-flow";
  const knowledgeGroup = document.createElement("div");
  knowledgeGroup.className = "route-knowledge-group";
  const knowledge = Array.isArray(visual_view.related_knowledge) ? visual_view.related_knowledge.slice(0, 3) : [];
  for (const item of knowledge) knowledgeGroup.appendChild(semanticCard(item, "route-knowledge", "对应知识"));
  lower.appendChild(knowledgeGroup);
  lower.insertAdjacentHTML("beforeend", renderRouteArrow("检查"));
  lower.appendChild(semanticCard(visual_view.feedback || {}, "route-feedback", "反馈"));

  const relation = document.createElement("section");
  relation.className = "route-relation-note";
  relation.innerHTML = `
    <span>画像汇聚</span>
    ${renderRouteArrow("目标是")}
    <span>目标驱动任务</span>
    ${renderRouteArrow("对应练习")}
    <span>反馈更新</span>
  `;

  roadmap.appendChild(profilePanel);
  roadmap.appendChild(center);
  roadmap.appendChild(prereq);
  roadmap.appendChild(main);
  roadmap.appendChild(lower);
  roadmap.appendChild(relation);
}

function renderLearningGraph(graph) {
  disconnectGraphResizeObserver();
  roadmap.innerHTML = "";
  roadmap.className = "roadmap learning-graph";
  const nodes = Array.isArray(graph.nodes) ? graph.nodes : [];
  const edges = Array.isArray(graph.edges) ? graph.edges : [];
  const visibleEdges = selectVisibleGraphEdges(nodes, edges);
  roadmap.classList.toggle("dense-graph", nodes.length > 18 || edges.length > 28);
  const edgeLayer = createGraphEdgeLayer();
  roadmap.appendChild(edgeLayer);
  const groups = {
    profile: nodes.filter((node) => node.type === "profile"),
    user: nodes.filter((node) => node.type === "user"),
    task: nodes.filter((node) => node.type === "task"),
    knowledge: nodes.filter((node) => node.type === "knowledge"),
    checkpoint: nodes.filter((node) => node.type === "checkpoint"),
    feedback: nodes.filter((node) => node.type === "feedback"),
  };

  const columnDefs = [
    ["用户画像", groups.profile, "profile"],
    ["用户与目标", groups.user, "user"],
    ["学习目标 / 任务", groups.task, "task"],
    ["知识点 / 练习", groups.knowledge, "knowledge"],
    ["检查与反馈", [...groups.checkpoint, ...groups.feedback], "checkpoint"],
  ];

  for (const [label, groupNodes, className] of columnDefs) {
    const column = document.createElement("section");
    column.className = `graph-column ${className} ${groupNodes.length > 5 ? "many" : ""}`;
    column.innerHTML = `<h4>${escapeHtml(label)}</h4>`;
    for (const node of groupNodes) {
      column.appendChild(renderGraphNode(node));
    }
    roadmap.appendChild(column);
  }

  watchGraphEdges(roadmap, edgeLayer, visibleEdges);

  const edgePanel = document.createElement("section");
  edgePanel.className = "graph-edge-panel collapsed";
  edgePanel.innerHTML = "<h4>关系明细</h4>";
  const edgeRows = document.createElement("div");
  edgeRows.className = "graph-edge-list";
  const nodeById = new Map(nodes.map((node) => [String(node.id || ""), node]));
  for (const edge of edges.slice(0, 18)) {
    const source = nodeById.get(String(edge.source || ""));
    const target = nodeById.get(String(edge.target || ""));
    const row = document.createElement("div");
    row.className = "graph-edge-row";
    row.innerHTML = `
      <span>${escapeHtml(source?.label || edge.source || "起点")}</span>
      <strong class="graph-edge-label">${escapeHtml(edge.label || "关联")}</strong>
      <span>${escapeHtml(target?.label || edge.target || "终点")}</span>
    `;
    edgeRows.appendChild(row);
  }
  edgePanel.appendChild(edgeRows);
  roadmap.appendChild(edgePanel);
}

function renderRoadmap(items, graph = null, visual_view = null) {
  disconnectGraphResizeObserver();
  roadmap.innerHTML = "";
  const semanticType = visual_view && typeof visual_view === "object" ? visual_view.type : "";
  if (semanticType === "semantic_learning_route") {
    roadmapPanel.classList.remove("hidden");
    renderVisualLearningRoute(visual_view);
    return;
  }
  const graphNodes = graph && Array.isArray(graph.nodes) ? graph.nodes : [];
  const graphEdges = graph && Array.isArray(graph.edges) ? graph.edges : [];
  if (graphNodes.length && graphEdges.length) {
    roadmapPanel.classList.remove("hidden");
    renderLearningGraph(graph);
    return;
  }
  roadmap.className = "roadmap roadmap-flow";
  const rows = Array.isArray(items) ? items : [];
  if (!rows.length) {
    roadmapPanel.classList.add("hidden");
    return;
  }
  roadmapPanel.classList.remove("hidden");
  rows.forEach((item, index) => {
    const wrap = document.createElement("div");
    wrap.className = "roadmap-step-wrap";

    const arrow = document.createElement("div");
    arrow.className = "roadmap-arrow";
    arrow.setAttribute("aria-hidden", "true");
    arrow.innerHTML = `<span>${index + 1}</span>`;

    const node = document.createElement("article");
    node.className = "roadmap-step";
    const userState = Array.isArray(item.user_state) ? item.user_state : [];
    const tasks = Array.isArray(item.tasks) ? item.tasks : [];
    const rationale = Array.isArray(item.rationale) ? item.rationale : [];
    const checkpoints = Array.isArray(item.checkpoints) ? item.checkpoints : [];
    const nextCondition = item.next_condition ? `<p class="roadmap-next-condition"><strong>进入下一步</strong>${escapeHtml(item.next_condition)}</p>` : "";
    node.innerHTML = `
      <div class="roadmap-step-top">
        <div>
          <div class="roadmap-stage">${escapeHtml(item.stage || `阶段 ${index + 1}`)}</div>
          <h4>${escapeHtml(item.title || "学习阶段")}</h4>
        </div>
        ${item.duration ? `<span class="roadmap-duration">${escapeHtml(item.duration)}</span>` : ""}
      </div>
      ${renderRoadmapList("画像依据", userState, "roadmap-state")}
      ${renderRoadmapList("执行任务", tasks, "roadmap-tasks")}
      ${renderRoadmapList("安排理由", rationale, "roadmap-rationale")}
      ${renderRoadmapList("检查点", checkpoints, "roadmap-checkpoints")}
      ${nextCondition}
    `;

    wrap.appendChild(arrow);
    wrap.appendChild(node);
    roadmap.appendChild(wrap);
  });
}

async function finalizePlan() {
  if (!started || finalizing) return;
  finalizing = true;
  setBusy(true);
  statusText.textContent = "正在生成学习方案...";
  phaseText.textContent = "生成中";
  try {
    const data = await postJson("/api/finalize");
    renderInfoSummary(data.info_summary);
    renderTimeline(data.timeline);
    renderRoadmap(data.roadmap, data.learning_graph, data.visual_view);
    finalOutputLabel = data.final_output_label || finalOutputLabel || "方案";
    finalTitle.textContent = finalOutputLabel;
    finalAnswerMarkdown = data.final_answer || "";
    finalAnswer.innerHTML = renderMarkdown(finalAnswerMarkdown);
    finalPanel.classList.remove("hidden");
    finalPanel.scrollIntoView({ behavior: "smooth", block: "start" });
    phaseText.textContent = "已完成";
    statusText.textContent = "学习方案已生成。";
  } catch (error) {
    appendMessage("assistant", `生成失败：${error.message}`);
  } finally {
    finalizing = false;
    setBusy(false);
  }
}

async function handleAssistantResponse(data, pendingAssistant = null) {
  await appendAssistantResponse(data.assistant_explanation, data.assistant_message, data.status, pendingAssistant);
  renderInfoSummary(data.info_summary);
  renderTimeline(data.timeline);
  finalOutputLabel = data.final_output_label || "方案";
  if (finalTitle) {
    finalTitle.textContent = finalOutputLabel;
  }
  if (data.status === "stopped") {
    started = false;
    readyForFinal = false;
    phaseText.textContent = "已停止";
    statusText.textContent = "当前请求没有进入学习方案生成流程。";
    return;
  }
  readyForFinal = data.status === "ready";
  phaseText.textContent = readyForFinal ? "生成中" : "澄清中";
  statusText.textContent = readyForFinal ? `信息已基本足够，正在生成${finalOutputLabel}。` : "继续回答助手的问题。";
  if (data.status === "ready") {
    await finalizePlan();
  }
}

input.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey) {
    return;
  }
  event.preventDefault();
  form.requestSubmit();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (messageSubmitting) return;
  const text = input.value.trim();
  if (!text) return;
  messageSubmitting = true;
  input.value = "";
  appendMessage("user", text);
  const pendingAssistant = appendPendingAssistantMessage();
  setBusy(true);
  statusText.textContent = "正在等待模型响应...";
  phaseText.textContent = "分析中";
  try {
    const data = started
      ? await postJson("/api/answer", { answer: text })
      : await postJson("/api/start", { user_input: text });
    started = true;
    await handleAssistantResponse(data, pendingAssistant);
  } catch (error) {
    pendingAssistant.remove();
    statusText.textContent = "请求失败，请检查后端服务是否仍在运行。";
    phaseText.textContent = "异常";
    appendMessage("assistant", `出错了：${error.message}`);
  } finally {
    messageSubmitting = false;
    if (!finalizing) {
      setBusy(false);
    }
  }
});

finalizeButton.addEventListener("click", async () => {
  await finalizePlan();
});

resetButton.addEventListener("click", async () => {
  setBusy(true);
  try {
    await postJson("/api/reset");
    started = false;
    readyForFinal = false;
    finalizing = false;
    messageSubmitting = false;
    finalAnswerMarkdown = "";
    finalOutputLabel = "学习方案";
    messages.innerHTML = "";
    finalTitle.textContent = finalOutputLabel;
    finalAnswer.innerHTML = "";
    finalPanel.classList.add("hidden");
    renderInfoSummary([]);
    renderTimeline([]);
    renderRoadmap([]);
    profileCount.textContent = "0";
    missingCount.textContent = "0";
    phaseText.textContent = "澄清中";
    statusText.textContent = "输入你的学习需求，助手会先问几个澄清问题。";
    input.value = "";
  } catch (error) {
    appendMessage("assistant", `重置失败：${error.message}`);
  } finally {
    setBusy(false);
  }
});

copyFinalButton.addEventListener("click", async () => {
  const text = finalAnswerMarkdown.trim();
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    statusText.textContent = "学习方案已复制。";
  } catch (error) {
    statusText.textContent = "复制失败，请手动选择文本复制。";
  }
});

downloadFinalButton.addEventListener("click", () => {
  const text = finalAnswerMarkdown.trim();
  if (!text) return;
  const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "learning-plan.md";
  link.click();
  URL.revokeObjectURL(url);
});

renderInfoSummary([]);
renderTimeline([]);
renderRoadmap([]);
