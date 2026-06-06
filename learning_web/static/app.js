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
const copyFinalButton = document.getElementById("copyFinalButton");
const downloadFinalButton = document.getElementById("downloadFinalButton");
const REQUEST_TIMEOUT_MS = 180000;

let started = false;
let readyForFinal = false;
let finalAnswerMarkdown = "";
let finalOutputLabel = "学习方案";
let finalizing = false;
let messageSubmitting = false;

function appendMessage(role, text) {
  const div = document.createElement("div");
  div.className = `message ${role}`;
  div.textContent = text;
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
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

function renderInfoSummary(items) {
  infoSummary.innerHTML = "";
  const rows = Array.isArray(items) ? items : [];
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
    if (item.status === "collected") {
      value.textContent = item.value || "已明确";
    } else if (item.status === "inferred") {
      value.textContent = item.value || "已推断";
    } else if (item.status === "missing") {
      value.textContent = "待补充";
    } else {
      value.textContent = "未明确";
    }

    row.appendChild(label);
    row.appendChild(value);
    infoSummary.appendChild(row);
  }
}

async function finalizePlan() {
  if (!started || finalizing) return;
  finalizing = true;
  setBusy(true);
  statusText.textContent = "正在生成学习方案...";
  try {
    const data = await postJson("/api/finalize");
    renderInfoSummary(data.info_summary);
    finalOutputLabel = data.final_output_label || finalOutputLabel || "方案";
    finalTitle.textContent = finalOutputLabel;
    finalAnswerMarkdown = data.final_answer || "";
    finalAnswer.innerHTML = renderMarkdown(finalAnswerMarkdown);
    finalPanel.classList.remove("hidden");
    statusText.textContent = "学习方案已生成。";
  } catch (error) {
    appendMessage("assistant", `生成失败：${error.message}`);
  } finally {
    finalizing = false;
    setBusy(false);
  }
}

async function handleAssistantResponse(data) {
  if (data.assistant_message) {
    appendMessage("assistant", data.assistant_message);
  }
  renderInfoSummary(data.info_summary);
  finalOutputLabel = data.final_output_label || "方案";
  if (finalTitle) {
    finalTitle.textContent = finalOutputLabel;
  }
  if (data.status === "stopped") {
    started = false;
    readyForFinal = false;
    statusText.textContent = "当前请求没有进入学习方案生成流程。";
    return;
  }
  readyForFinal = data.status === "ready";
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
  setBusy(true);
  statusText.textContent = "正在等待模型响应...";
  try {
    const data = started
      ? await postJson("/api/answer", { answer: text })
      : await postJson("/api/start", { user_input: text });
    started = true;
    await handleAssistantResponse(data);
  } catch (error) {
    statusText.textContent = "请求失败，请检查后端服务是否仍在运行。";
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
