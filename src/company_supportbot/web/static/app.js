"use strict";

const $ = (id) => document.getElementById(id);
const make = (tag, className, text) => {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined && text !== null) el.textContent = text;
  return el;
};
const add = (parent, ...children) => children.flat().forEach((child) => {
  if (child !== null && child !== undefined) parent.append(child);
});
const setText = (id, value) => { if ($(id)) $(id).textContent = value ?? ""; };
const showError = (id, message) => {
  const el = $(id);
  if (!el) return;
  el.textContent = message || "";
  el.hidden = !message;
};
const formatMs = (value) => value == null || !Number.isFinite(Number(value))
  ? "—" : Number(value) >= 1000 ? `${(Number(value) / 1000).toFixed(2)} s` : `${Math.round(Number(value))} ms`;
const formatDate = (value) => {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
};
const fmtScore = (value) => value == null || !Number.isFinite(Number(value))
  ? "—" : Number(value).toFixed(3);

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {
      ...(options.body == null ? {} : { "Content-Type": "application/json" }),
      ...(options.headers || {}),
    },
    body: options.body == null ? options.body
      : typeof options.body === "string" ? options.body : JSON.stringify(options.body),
  });
  let data;
  try { data = await response.json(); } catch { data = null; }
  if (!response.ok) {
    const detail = data?.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status})`);
  }
  return data;
}

const state = {
  status: null,
  documents: [],
  evaluationSet: null,
  retrievalRuns: [],
  ragasRuns: [],
  selectedRetrieval: null,
  selectedRagas: null,
  jobTimer: null,
  jobKind: null,
};

const pageTitles = {
  overview: "Overview", chat: "Chat", knowledge: "Knowledge Base",
  retrieval: "Retrieval Evaluation", ragas: "RAGAS Evaluation",
  architecture: "System Architecture", settings: "Settings",
};

function showPage(name) {
  if (!pageTitles[name]) return;
  document.querySelectorAll("[data-page-view]").forEach((page) => {
    const active = page.dataset.pageView === name;
    page.hidden = !active;
    page.classList.toggle("active", active);
  });
  document.querySelectorAll("[data-page]").forEach((link) => {
    const active = link.dataset.page === name;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  setText("page-title", pageTitles[name]);
  if (name === "knowledge") refreshDocuments();
  if (name === "retrieval") refreshRetrieval();
  if (name === "ragas") refreshRagas();
  if (name === "overview") refreshOverviewResults();
}

document.querySelectorAll("[data-page]").forEach((el) => {
  el.addEventListener("click", () => showPage(el.dataset.page));
});
document.querySelectorAll("[data-page-link]").forEach((el) => {
  el.addEventListener("click", (event) => {
    event.preventDefault();
    showPage(el.dataset.pageLink);
  });
});

/* Theme */
const savedTheme = (() => {
  try { return localStorage.getItem("rag-studio-theme"); } catch { return null; }
})();
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const label = theme === "dark" ? "Switch to light theme" : "Switch to dark theme";
  setText("theme-label", label);
  $("mobile-theme-toggle")?.setAttribute("aria-label", label);
  if ($("theme-toggle .theme-icon")) $("theme-toggle .theme-icon").textContent = theme === "dark" ? "☼" : "◐";
  setText("mobile-theme-toggle", theme === "dark" ? "☼" : "◐");
}
applyTheme(savedTheme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
function toggleTheme() {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(theme);
  try { localStorage.setItem("rag-studio-theme", theme); } catch { /* browser storage may be disabled */ }
}
$("theme-toggle")?.addEventListener("click", toggleTheme);
$("mobile-theme-toggle")?.addEventListener("click", toggleTheme);

/* Chat and settings */
const settings = {
  mode: $("s-mode"), provider: $("s-provider"),
  googleKey: $("s-google-key"), groqKey: $("s-groq-key"),
  retrieval: $("s-retrieval"), topk: $("s-topk"), rewrite: $("s-rewrite"),
  evalAnswer: $("ragas-provider"), evalJudge: $("ragas-judge"),
};
const providerName = (provider) => ({
  local: "Local · Qwen3 MLX",
  google: "Cloud · Gemini",
  groq: "Cloud · Groq GPT-OSS 120B",
  groq_qwen: "Cloud · Groq Qwen3.8-27B",
}[provider] || "Local · Qwen3 MLX");
const providerKey = (provider) => provider === "google" ? settings.googleKey.value || null
  : ["groq", "groq_qwen"].includes(provider) ? settings.groqKey.value || null : null;
function loadSettings() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem("rag-studio-settings") || "{}"); } catch { /* use defaults */ }
  settings.mode.value = saved.mode === "chat" ? "chat" : "rag";
  settings.provider.value = ["google", "groq", "groq_qwen"].includes(saved.provider)
    ? saved.provider : "local";
  settings.retrieval.value = ["hybrid", "dense", "bm25", "cross_encoder"].includes(saved.retrieval) ? saved.retrieval : "hybrid";
  settings.topk.value = String(Math.max(1, Math.min(30, Number(saved.topk) || 10)));
  settings.rewrite.checked = saved.rewrite !== false;
  syncSettings();
}
function syncSettings() {
  const selectedProviders = [
    settings.provider.value,
    settings.evalAnswer.value, settings.evalJudge.value,
  ];
  $("google-key-field").hidden = !selectedProviders.includes("google");
  $("groq-key-field").hidden = !selectedProviders.some((provider) =>
    ["groq", "groq_qwen"].includes(provider));
  document.querySelectorAll("[data-rag]").forEach((el) => { el.hidden = settings.mode.value !== "rag"; });
  setText("topk-out", settings.topk.value);
  const modeName = settings.mode.value === "rag" ? "RAG" : "General chat";
  const corpusName = state.status?.corpus_name || "Active corpus";
  const searchName = settings.retrieval.value === "hybrid" ? "Hybrid"
    : settings.retrieval.value === "dense" ? "Dense"
      : settings.retrieval.value === "cross_encoder" ? "MiniLM Cross-Encoder" : "BM25";
  setText("chat-config-summary", settings.mode.value === "rag"
    ? `${modeName} · ${corpusName} · ${searchName} · Top ${settings.topk.value}`
    : `${modeName} · ${providerName(settings.provider.value)}`);
  setText("chat-provider-foot", `${providerName(settings.provider.value)} selected`);
  setText("provider-badge", providerName(settings.provider.value));
}
function saveSettings() {
  syncSettings();
  try {
    localStorage.setItem("rag-studio-settings", JSON.stringify({
      mode: settings.mode.value, provider: settings.provider.value,
      retrieval: settings.retrieval.value, topk: Number(settings.topk.value),
      rewrite: settings.rewrite.checked,
    }));
  } catch { /* settings remain usable for this page session */ }
}
Object.values(settings).filter(Boolean).forEach((el) => {
  el.addEventListener("input", saveSettings);
  el.addEventListener("change", saveSettings);
});

function updateStatusUI(status) {
  const firstStatus = state.status === null;
  state.status = status;
  const online = Boolean(status);
  setText("sidebar-status", online ? (status.rag_loaded ? "Index ready" : "Backend online") : "Disconnected");
  $("sidebar-status-dot").className = `status-dot ${online ? "online" : "offline"}`;
  $("backend-pill").querySelector(".status-dot").className = `status-dot ${online ? "online" : "offline"}`;
  setText("backend-label", online ? "Backend connected" : "Backend unavailable");
  if (!online) {
    setText("settings-local-detail", "Backend unavailable");
    return;
  }
  syncSettings();

  const providerSelects = [settings.provider, settings.evalAnswer, settings.evalJudge];
  providerSelects.forEach((select) => {
    select.querySelector('[value="google"]').disabled = !status.google_available;
    select.querySelector('[value="groq"]').disabled = !status.groq_available;
    select.querySelector('[value="groq_qwen"]').disabled = !status.groq_available;
    if (
      (select.value === "google" && !status.google_available)
      || (["groq", "groq_qwen"].includes(select.value) && !status.groq_available)
    ) select.value = "local";
  });
  saveSettings();
  setText("overview-doc-count", status.indexed_documents ?? 0);
  setText("overview-chunk-count", status.total_chunks ?? 0);
  setText("overview-latency", formatMs(status.recent_query_latency_ms));
  setText("overview-latency-foot", status.recent_query_provider
    ? `Most recent ${status.recent_query_provider} request` : "No completed queries yet");
  setText("overview-topk", status.top_k_default ?? "—");
  setText("overview-local-model", status.local_model || "Local model");
  setText("overview-local-state", status.local_model_loaded ? "Loaded" : status.local_model_available ? "Available" : "Not cached");
  setText("overview-cloud-model", [status.groq_model, status.google_model].filter(Boolean).join(" / ") || "Cloud model");
  const cloudProviders = [
    status.groq_available && (status.groq_configured ? "Groq configured" : "Groq key required"),
    status.google_available && (status.google_configured ? "Gemini configured" : "Gemini key required"),
  ].filter(Boolean);
  setText("overview-cloud-state", cloudProviders.join(" · ") || "No cloud integrations installed");
  setText("overview-embedding", status.embedding_model || "—");
  setText("architecture-embedding-model", status.embedding_model || "—");
  setText("architecture-faiss-name", `Chroma · ${status.chroma_collection || "chunks"}`);
  setText("architecture-models", `${status.local_model || "Local model"} / ${[status.groq_model, status.groq_qwen_model, status.google_model].filter(Boolean).join(" / ") || "No cloud model"}`);
  setText("overview-collection", status.collection || "No collection loaded");
  setText("overview-provider", providerName(settings.provider.value));
  const corpusName = status.corpus_name || "Active corpus";
  setText("overview-active-doc", status.rag_loaded
    ? `${corpusName} · ${status.total_chunks ?? 0} chunks across ${status.indexed_documents ?? 0} PDFs`
    : "Waiting for corpus indexing");
  setText("settings-local-model", status.local_model || "Qwen3 MLX");
  setText("settings-local-detail", `${status.device || "Not loaded"} · ${status.local_model_available ? "model file cached" : "model file not cached"}`);
  setText("settings-local-badge", status.local_model_available ? "Available" : "Not cached");
  $("settings-local-badge").className = `availability-badge ${status.local_model_available ? "available" : "unavailable"}`;
  setText("settings-google-detail", status.google_available
    ? status.google_configured ? "API key configured in environment" : "Requires a request API key or environment key"
    : "Google integration package is unavailable");
  setText("settings-google-badge", status.google_available ? "Supported" : "Unavailable");
  $("settings-google-badge").className = `availability-badge ${status.google_available ? "available" : "unavailable"}`;
  setText("settings-groq-detail", status.groq_available
    ? `${status.groq_configured ? "API key configured in environment" : "Requires a request API key or GROQ_API_KEY"} · GPT-OSS ${status.groq_max_rpm} RPM; Qwen3.8-27B ${status.groq_qwen_max_rpm} RPM`
    : "Install with uv sync --extra groq");
  setText("settings-groq-badge", status.groq_available ? "Supported" : "Unavailable");
  $("settings-groq-badge").className = `availability-badge ${status.groq_available ? "available" : "unavailable"}`;
  setText("settings-model-file", status.local_model || "MLX model is not configured");
  setText("overview-doc-foot", `${corpusName} corpus`);
  setText("kb-corpus-name", corpusName);
  setText("nav-doc-count", status.indexed_documents ?? 0);
  setText("kb-doc-count", status.indexed_documents ?? 0);
  setText("kb-chunk-count", status.total_chunks ?? 0);
  setText("overview-provider", providerName(settings.provider.value));
  if (status.top_k_max) {
    $("retrieval-k").max = status.top_k_max;
    $("ragas-k").max = status.top_k_max;
  }
  if (firstStatus) {
    $("retrieval-k").value = status.top_k_default || 10;
    $("ragas-k").value = status.top_k_default || 10;
    $("retrieval-rewrite").checked = Boolean(status.rewrite_default);
    $("ragas-rewrite").checked = Boolean(status.rewrite_default);
  }
}

async function refreshStatus() {
  try {
    const status = await api("/api/status");
    updateStatusUI(status);
    $("global-error").hidden = true;
    await refreshDocuments(false);
    await loadEvaluationSet();
    await refreshCorpusStatus();
    return status;
  } catch (error) {
    updateStatusUI(null);
    $("global-error").textContent = `Cannot connect to the backend: ${error.message}`;
    $("global-error").hidden = false;
    return null;
  }
}
$("refresh-overview").addEventListener("click", refreshStatus);

/* Fixed corpus document library */
function renderDocuments(documents) {
  const body = $("documents-body");
  body.replaceChildren();
  $("documents-empty").hidden = documents.length > 0;
  documents.forEach((doc) => {
    const row = make("tr");
    const name = make("div", "document-name");
    add(name, make("span", "pdf-mark", "PDF"));
    const nameText = make("div");
    add(nameText, make("strong", "", doc.name), make("small", "", doc.file_size == null ? "Source file unavailable" : `${(doc.file_size / 1024 / 1024).toFixed(1)} MB`));
    add(name, nameText);
    const nameCell = make("td");
    nameCell.append(name);
    const statusCell = make("td");
    const status = make("span", "status-badge ready", "Indexed");
    statusCell.append(status);
    const actions = make("div", "row-actions");
    const actionCell = make("td");
    const view = make("button", "row-action", "View");
    view.type = "button";
    view.title = "Open source PDF";
    view.addEventListener("click", () => window.open(`/api/documents/${encodeURIComponent(doc.id)}/file`, "_blank", "noopener"));
    const reindex = make("button", "row-action", "Re-index");
    reindex.type = "button";
    reindex.addEventListener("click", () => documentAction(doc, "reindex"));
    add(actions, view, reindex);
    actionCell.append(actions);
    add(row,
      nameCell, statusCell, make("td", "", Number(doc.chunks || 0).toLocaleString()),
      make("td", "", formatDate(doc.indexed_at)), actionCell);
    body.append(row);
  });
  setText("nav-doc-count", documents.length);
  setText("kb-doc-count", documents.length);
  setText("kb-chunk-count", documents.reduce((sum, doc) => sum + (Number(doc.chunks) || 0), 0).toLocaleString());
}

async function refreshDocuments(showFailure = true) {
  try {
    const response = await api("/api/documents");
    state.documents = response.documents || [];
    renderDocuments(state.documents);
    return state.documents;
  } catch (error) {
    if (showFailure) showError("global-error", `Could not load corpus documents: ${error.message}`);
    return [];
  }
}
$("refresh-documents").addEventListener("click", () => refreshDocuments());

async function documentAction(doc, action) {
  setText("corpus-status", `Corpus: ${state.status?.corpus_name || "Active corpus"}, reindexing ${doc.name}…`);
  try {
    await api(`/api/documents/${encodeURIComponent(doc.id)}/${action}`, { method: "POST" });
    await refreshDocuments();
    await refreshCorpusStatus();
  } catch (error) {
    showError("global-error", error.message);
  }
}

async function refreshCorpusStatus() {
  try {
    const corpus = await api("/api/corpus");
    setText("corpus-status", `Corpus: ${corpus.name}, ${corpus.documents} documents, ${Number(corpus.chunks || 0).toLocaleString()} chunks`);
  } catch (error) {
    setText("corpus-status", `Corpus status unavailable: ${error.message}`);
  }
}

/* Chat */
const thread = $("thread");
function renderAnswer(text) {
  const result = make("div", "answer");
  const citation = /\((?:p|pp)\.\s*[\d,\s\-–and]+\)/gi;
  let from = 0;
  for (const match of text.matchAll(citation)) {
    const index = match.index ?? 0;
    result.append(document.createTextNode(text.slice(from, index)));
    result.append(make("span", "cite", match[0].slice(1, -1)));
    from = index + match[0].length;
  }
  result.append(document.createTextNode(text.slice(from)));
  return result;
}
function renderTrace(result) {
  const details = make("details", "trace");
  const summary = make("summary");
  add(summary,
    make("span", "", `${result.sources.length} passages`),
    make("span", "", `${result.retrieval || "hybrid"} search`),
    make("span", "", `answered in ${formatMs(result.timing?.total_ms)}`));
  const body = make("div", "trace-body");
  const queries = make("div");
  queries.append(make("h4", "", "Searched for"));
  const queryList = make("ol", "queries");
  (result.queries || []).forEach((query, index) => {
    const item = make("li", index === 0 ? "orig" : "", query);
    queryList.append(item);
  });
  queries.append(queryList);
  const sources = make("div");
  sources.append(make("h4", "", "Passages used, best first"));
  result.sources.forEach((source) => {
    const row = make("div", "trace-source");
    add(row,
      make("strong", "", `${source.document_name || source.source || "Document"} · page ${source.page ?? "—"} · chunk ${source.chunk_id ?? "—"}`),
      make("small", "", `Fused score ${fmtScore(source.score)} · cosine distance ${fmtScore(source.distance)}`));
    const chips = make("span", "trace-chips");
    chips.append(make("span", `trace-chip ${source.dense_rank == null ? "" : "dense"}`, source.dense_rank == null ? "Dense —" : `Dense #${source.dense_rank}`));
    chips.append(make("span", `trace-chip ${source.bm25_rank == null ? "" : "sparse"}`, source.bm25_rank == null ? "BM25 —" : `BM25 #${source.bm25_rank}`));
    row.append(chips);
    sources.append(row);
  });
  const timing = make("div", "trace-timing");
  const retrieval = result.timing?.retrieval || {};
  [
    ["Rewrite", retrieval.rewrite_ms], ["Dense", retrieval.dense_ms],
    ["BM25", retrieval.bm25_ms], ["Retrieval", retrieval.retrieval_ms],
    ["Generation", result.timing?.generation?.generation_ms],
  ].filter(([, value]) => value != null).forEach(([label, value]) => timing.append(make("span", "", `${label} ${formatMs(value)}`)));
  add(body, queries, sources,
    make("p", "muted-copy trace-note", "Dense, BM25, and reranked scores are from the complete active corpus."),
    timing);
  add(details, summary, body);
  return details;
}
function addUserMessage(text) {
  $("ask-empty")?.remove();
  const row = make("div", "msg msg-user");
  row.append(make("div", "bubble", text));
  thread.append(row);
  thread.scrollTop = thread.scrollHeight;
}
function addPending() {
  const pendingText = make("div", "pending", "Thinking…");
  const node = make("div", "msg");
  node.append(pendingText);
  thread.append(node);
  thread.scrollTop = thread.scrollHeight;
  const started = Date.now();
  const timer = setInterval(() => { pendingText.textContent = `Thinking… ${Math.floor((Date.now() - started) / 1000)} s`; }, 1000);
  return { node, stop: () => clearInterval(timer) };
}
$("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  if (settings.mode.value === "rag" && !state.status?.rag_loaded) {
    addUserMessage(question);
    thread.append(make("div", "msg msg-error", "The active corpus is not loaded yet. Check the corpus status and try again."));
    return;
  }
  $("question").value = "";
  addUserMessage(question);
  const pending = addPending();
  $("send-btn").disabled = true;
  try {
    const result = await api("/api/chat", {
      method: "POST",
      body: {
        question, mode: settings.mode.value, provider: settings.provider.value,
        top_k: Number(settings.topk.value), retrieval: settings.retrieval.value,
        rewrite: settings.rewrite.checked,
        api_key: providerKey(settings.provider.value),
      },
    });
    pending.stop();
    const message = make("div", "msg");
    message.append(renderAnswer(result.answer || ""));
    if (result.mode === "rag" && result.sources?.length) message.append(renderTrace(result));
    pending.node.replaceWith(message);
    if (result.timing?.total_ms != null) {
      setText("overview-latency", formatMs(result.timing.total_ms));
      setText("overview-latency-foot", `Most recent ${result.provider || "local"} request`);
    }
  } catch (error) {
    pending.stop();
    pending.node.replaceWith(make("div", "msg msg-error", error.message));
  } finally {
    $("send-btn").disabled = false;
    thread.scrollTop = thread.scrollHeight;
    $("question").focus();
  }
});
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("ask-form").requestSubmit();
  }
});

/* Supplied CSV evaluation queries */
async function loadEvaluationSet() {
  try {
    state.evaluationSet = await api("/api/eval/set");
    const data = state.evaluationSet;
    setText("retrieval-query-count",
      `${data.query_count} usable queries · ${data.excluded_query_count || 0} queries excluded for unmatched facts`);
    showError("retrieval-error", "");
    showError("ragas-error", "");
  } catch (error) {
    state.evaluationSet = null;
    setText("retrieval-query-count", "Supplied evaluation CSV unavailable");
    showError("retrieval-error", error.message);
    showError("ragas-error", error.message);
  }
}

/* Shared evaluation job polling */
function jobElements(kind) {
  const prefix = kind === "retrieval" ? "retrieval" : "ragas";
  return {
    prefix, progress: $(`${prefix}-progress`), phase: $(`${prefix}-progress-phase`),
    count: $(`${prefix}-progress-count`), fill: $(`${prefix}-progress-fill`),
    error: $(`${prefix}-error`),
    buttons: kind === "retrieval" ? [$("retrieval-run")] : [$("ragas-run")],
  };
}
async function pollJob() {
  clearTimeout(state.jobTimer);
  try {
    const job = await api("/api/eval/status");
    const kind = job.kind === "retrieval" ? "retrieval" : "ragas";
    const ui = jobElements(kind);
    if (job.running) {
      state.jobKind = kind;
      ui.progress.hidden = false;
      ui.buttons.forEach((button) => { button.disabled = true; });
      ui.phase.textContent = `${kind === "retrieval" ? "Retrieving CSV queries" : "Running RAGAS"} · ${job.phase || "working"}`;
      ui.count.textContent = job.total ? `${job.done} / ${job.total}` : "";
      ui.fill.style.width = job.total ? `${Math.min(100, (job.done / job.total) * 100)}%` : "5%";
      state.jobTimer = setTimeout(pollJob, 1200);
      return;
    }
    if (state.jobKind) {
      const previous = jobElements(state.jobKind);
      previous.progress.hidden = true;
      previous.buttons.forEach((button) => { button.disabled = false; });
      if (job.error) showError(`${previous.prefix}-error`, job.error);
      else {
        showError(`${previous.prefix}-error`, "");
        if (state.jobKind === "retrieval") {
          await loadRetrievalHistory();
        } else {
          await loadRagasHistory();
        }
      }
      state.jobKind = null;
    }
  } catch (error) {
    if (state.jobKind) {
      const ui = jobElements(state.jobKind);
      ui.buttons.forEach((button) => { button.disabled = false; });
      showError(`${ui.prefix}-error`, `Could not read evaluation status: ${error.message}`);
    }
  }
}
async function startJob(kind, path, body) {
  const ui = jobElements(kind);
  showError(`${ui.prefix}-error`, "");
  try {
    await api(path, { method: "POST", body });
    state.jobKind = kind;
    ui.buttons.forEach((button) => { button.disabled = true; });
    ui.progress.hidden = false;
    ui.phase.textContent = "Starting…";
    ui.count.textContent = "";
    ui.fill.style.width = "5%";
    await pollJob();
  } catch (error) {
    showError(`${ui.prefix}-error`, error.message);
  }
}

/* Retrieval evaluation */
const retrievalMetricLabels = [
  ["recall_at_k", "Recall@K", "Relevant gold chunks retrieved"],
  ["precision_at_k", "Precision@K", "Retrieved results that are relevant"],
  ["mrr", "MRR", "Rank of the first relevant chunk"],
  ["ndcg_at_k", "nDCG@K", "Rank-sensitive relevance score"],
  ["latency_ms", "Retrieval latency", "Mean retrieval pipeline time"],
];
function metricCard(key, label, value, note, colorClass = "") {
  const numeric = value == null ? null : Number(value);
  const isLatency = key === "latency_ms";
  const card = make("article", "metric-card");
  add(card,
    make("span", "metric-card-label", label),
    make("strong", "metric-card-value", numeric == null || !Number.isFinite(numeric)
      ? "—" : isLatency ? formatMs(numeric) : numeric.toFixed(3)),
    make("span", "metric-card-note", note || "No score available"));
  if (!isLatency && numeric != null && Number.isFinite(numeric)) {
    const meter = make("div", `metric-meter ${colorClass}`);
    const fill = make("span");
    fill.style.width = `${Math.max(0, Math.min(1, numeric)) * 100}%`;
    meter.append(fill);
    card.append(meter);
  }
  return card;
}
function renderRetrievalResult(run) {
  state.selectedRetrieval = run;
  const container = $("retrieval-metrics");
  container.replaceChildren();
  const metrics = run?.metrics || {};
  retrievalMetricLabels.forEach(([key, label, note]) => container.append(metricCard(key, label, metrics[key], note)));
  const modeComparison = $("retrieval-mode-comparison");
  const modeBody = $("retrieval-mode-body");
  modeBody.replaceChildren();
  const modeMetrics = run?.metrics_by_mode || {};
  Object.entries(modeMetrics).forEach(([mode, values]) => {
    const row = make("tr");
    [mode, fmtScore(values.recall_at_k), fmtScore(values.precision_at_k),
      fmtScore(values.mrr), fmtScore(values.ndcg_at_k), formatMs(values.latency_ms)]
      .forEach((value) => row.append(make("td", "", value)));
    modeBody.append(row);
  });
  modeComparison.hidden = !Object.keys(modeMetrics).length;
  setText("retrieval-run-meta", run
    ? `${run.config?.n_items ?? run.items?.length ?? 0} CSV queries · ${run.gold_mapping?.unmatched_facts ?? 0} unmatched supporting facts · ${run.config?.retrieval || "hybrid"} · Top ${run.config?.top_k ?? "—"} · ${formatDate(run.created_at)}`
    : "Select a run to inspect its results.");
  const typeBody = $("retrieval-type-body");
  typeBody.replaceChildren();
  Object.entries(run?.by_query_type || {}).forEach(([queryType, summary]) => {
    const metrics = summary.metrics || {};
    const row = make("tr");
    [
      queryType, summary.n_items ?? 0,
      fmtScore(metrics.recall_at_k), fmtScore(metrics.precision_at_k),
      fmtScore(metrics.mrr), fmtScore(metrics.ndcg_at_k),
      formatMs(metrics.latency_ms),
    ].forEach((value) => row.append(make("td", "", value)));
    typeBody.append(row);
  });
  if (!typeBody.children.length) {
    const row = make("tr");
    const cell = make("td", "", "No query-type metrics are available.");
    cell.colSpan = 7;
    row.append(cell);
    typeBody.append(row);
  }
  const samples = $("retrieval-samples");
  samples.replaceChildren();
  if (!run?.items?.length) {
    samples.append(make("p", "history-empty", "No per-query retrieval data is available for this run."));
    return;
  }
  run.items.forEach((item, index) => {
    const detail = make("details", "sample-item");
    const summary = make("summary");
    add(summary,
      make("span", "sample-question", `${index + 1}. ${item.question || "Query"}`),
      make("span", "sample-summary-metric", item.query_type || "Unknown"),
      make("span", "sample-summary-metric", `Recall ${fmtScore(item.metrics?.recall_at_k)}`),
      make("span", "sample-summary-metric", `MRR ${fmtScore(item.metrics?.mrr)}`));
    const content = make("div", "sample-details");
    const searched = make("p", "", `Searched queries: ${(item.queries || []).join(" · ") || "—"}`);
    const relevant = (item.retrieved || []).filter((entry) => entry.relevant).length;
    content.append(make("p", "", `Query type: ${item.query_type || "Unknown"} · Gold chunk rows: ${(item.gold_rows || []).join(", ") || "none matched"} · ${relevant} relevant result(s) in top-K · ${item.unmatched_facts?.length || 0} unmatched supporting fact(s) · latency ${formatMs(item.latency_ms)}`), searched);
    const retrieved = make("div", "retrieved-list");
    (item.retrieved || []).forEach((entry) => {
      const row = make("div", `retrieved-item ${entry.relevant ? "relevant" : ""}`);
      add(row,
        make("strong", "", `#${entry.rank} · chunk ${entry.chunk_id ?? entry.row} · page ${entry.page ?? "—"}${entry.relevant ? " · relevant" : ""}`),
        make("p", "", entry.text || ""));
      retrieved.append(row);
    });
    content.append(retrieved);
    add(detail, summary, content);
    samples.append(detail);
  });
}
function renderRetrievalHistory() {
  const body = $("retrieval-history-body");
  const current = $("retrieval-history");
  const compare = $("retrieval-compare");
  current.replaceChildren();
  compare.replaceChildren();
  if (!state.retrievalRuns.length) {
    $("retrieval-metrics").replaceChildren();
    $("retrieval-samples").replaceChildren(make("p", "history-empty", "No retrieval evaluation runs yet."));
    $("retrieval-type-body").replaceChildren();
    body.replaceChildren(make("tr", "", ""));
    const row = body.firstElementChild;
    row.append(make("td", "", "No retrieval runs yet."));
    $("retrieval-comparison").hidden = true;
    return;
  }
  state.retrievalRuns.forEach((run) => {
    const label = `${formatDate(run.created_at)} · Top ${run.config?.top_k ?? "—"}`;
    current.add(new Option(label, run.run_id));
    compare.add(new Option(label, run.run_id));
    const row = make("tr");
    [
      formatDate(run.created_at), run.dataset_id || "—", run.config?.top_k ?? "—",
      fmtScore(run.metrics?.recall_at_k), fmtScore(run.metrics?.mrr),
      formatMs(run.metrics?.latency_ms),
    ].forEach((value) => row.append(make("td", "", value)));
    body.append(row);
  });
  const selected = state.retrievalRuns.find((run) => run.run_id === state.selectedRetrieval?.run_id) || state.retrievalRuns[0];
  current.value = selected.run_id;
  compare.value = state.retrievalRuns[1]?.run_id || state.retrievalRuns[0].run_id;
  renderRetrievalResult(selected);
  renderRetrievalComparison();
}
function renderRetrievalComparison() {
  const selectedId = $("retrieval-history").value;
  const compareId = $("retrieval-compare").value;
  const current = state.retrievalRuns.find((run) => run.run_id === selectedId);
  const baseline = state.retrievalRuns.find((run) => run.run_id === compareId);
  const box = $("retrieval-comparison");
  if (!current || !baseline || current.run_id === baseline.run_id) {
    box.hidden = true;
    return;
  }
  const changes = retrievalMetricLabels.filter(([key]) => current.metrics?.[key] != null && baseline.metrics?.[key] != null)
    .map(([key, label]) => {
      const delta = Number(current.metrics[key]) - Number(baseline.metrics[key]);
      return `${label}: ${delta > 0 ? "+" : ""}${key === "latency_ms" ? formatMs(delta) : delta.toFixed(3)}`;
    });
  box.textContent = `Selected run vs comparison run: ${changes.join(" · ") || "No common metrics"}`;
  box.hidden = false;
}
async function loadRetrievalHistory() {
  try {
    const response = await api("/api/eval/retrieval/history");
    state.retrievalRuns = response.runs || [];
    if (state.retrievalRuns.length) {
      const id = state.retrievalRuns[0].run_id;
      const run = await api(`/api/eval/retrieval/history/${encodeURIComponent(id)}`);
      state.retrievalRuns[0] = run;
      state.retrievalRuns[0].metrics ||= response.runs[0].metrics;
      state.retrievalRuns[0].config ||= response.runs[0].config;
    }
    renderRetrievalHistory();
  } catch (error) {
    showError("retrieval-error", error.message);
  }
}
async function refreshRetrieval() {
  await loadEvaluationSet();
  await loadRetrievalHistory();
  await pollJob();
}
$("retrieval-history").addEventListener("change", async () => {
  const id = $("retrieval-history").value;
  try {
    const run = await api(`/api/eval/retrieval/history/${encodeURIComponent(id)}`);
    renderRetrievalResult(run);
    renderRetrievalComparison();
  } catch (error) { showError("retrieval-error", error.message); }
});
$("retrieval-compare").addEventListener("change", renderRetrievalComparison);
$("retrieval-run").addEventListener("click", () => {
  const topK = Number($("retrieval-k").value);
  if (!Number.isInteger(topK) || topK < 1) return showError("retrieval-error", "Top-K must be a positive integer.");
  startJob("retrieval", "/api/eval/retrieval/run", {
    top_k: topK,
    retrieval: $("retrieval-mode").value,
    rewrite: $("retrieval-rewrite").checked,
  });
});

/* RAGAS evaluation */
const ragasMetricLabels = [
  ["faithfulness", "Faithfulness", "Answer supported by retrieved context"],
  ["answer_relevancy", "Answer relevancy", "Answer addresses the question"],
  ["id_based_context_precision", "Context precision", "Retrieved mapped gold chunks are relevant"],
  ["id_based_context_recall", "Context recall", "Mapped gold chunks are retrieved"],
];
const ragasMetricValue = (metrics, key) => key === "answer_relevancy"
  ? metrics?.answer_relevancy ?? metrics?.response_relevancy : metrics?.[key];
function renderRagasResult(run) {
  state.selectedRagas = run;
  const metrics = run?.ragas || {};
  const keys = ragasMetricLabels.filter(([key]) =>
    Object.hasOwn(metrics, key) || (key === "answer_relevancy" && Object.hasOwn(metrics, "response_relevancy")));
  const container = $("ragas-metrics");
  container.replaceChildren();
  if (!run) container.append(make("p", "history-empty", "No RAGAS evaluation runs yet."));
  keys.forEach(([key, label, note]) => container.append(metricCard(key, label, ragasMetricValue(metrics, key), note, "ragas")));
  setText("ragas-run-meta", run
    ? `${run.config?.n_items ?? run.items?.length ?? 0} samples · answer ${run.config?.answer_model || "—"} · judge ${run.config?.judge || "—"} · ${formatDate(run.created_at)}`
    : "Select a run to inspect its samples.");
  renderRagasSamples(run);
}
function renderRagasSamples(run) {
  const body = $("ragas-samples");
  body.replaceChildren();
  if (!run?.items?.length) {
    const row = make("tr");
    const cell = make("td", "", "No per-sample results are available.");
    cell.colSpan = 6;
    row.append(cell);
    body.append(row);
    return;
  }
  run.items.forEach((item) => {
    const scores = item.ragas || {};
    const row = make("tr");
    row.append(make("td", "", item.query_type || "Unknown"));
    const questionCell = make("td");
    const detail = make("details", "sample-detail");
    const summary = make("summary", "sample-question", item.question || "Question");
    const sample = make("div", "sample-details");
    add(sample,
      make("p", "", `Answer: ${item.answer || "—"}`),
      make("p", "", `Searched queries: ${(item.queries || []).join(" · ") || "—"}`),
      make("p", "", `Retrieved chunks: ${(item.retrieved_chunk_ids || []).join(", ") || "—"}`));
    add(detail, summary, sample);
    questionCell.append(detail);
    row.append(questionCell);
    [
      scores.faithfulness, scores.answer_relevancy ?? scores.response_relevancy,
      scores.id_based_context_precision, scores.id_based_context_recall,
    ].forEach((score) => row.append(make("td", "", fmtScore(score))));
    body.append(row);
  });
}
function renderRagasHistory() {
  const body = $("ragas-history-body");
  $("ragas-history").replaceChildren();
  $("ragas-compare").replaceChildren();
  if (!state.ragasRuns.length) {
    body.replaceChildren();
    const row = make("tr");
    const cell = make("td", "", "No RAGAS evaluation runs yet.");
    cell.colSpan = 6;
    row.append(cell);
    body.append(row);
    $("ragas-comparison").hidden = true;
    renderRagasResult(null);
    return;
  }
  state.ragasRuns.forEach((run) => {
    const label = `${formatDate(run.created_at)} · ${run.config?.judge || "judge"}`;
    $("ragas-history").add(new Option(label, run.run_id));
    $("ragas-compare").add(new Option(label, run.run_id));
    const row = make("tr");
    [
      formatDate(run.created_at), run.config?.dataset_id || "—", run.config?.answer_model || "—",
      run.config?.judge || "—",       fmtScore(ragasMetricValue(run.ragas, "faithfulness")),
      fmtScore(ragasMetricValue(run.ragas, "answer_relevancy")),
    ].forEach((value) => row.append(make("td", "", value)));
    body.append(row);
  });
  const selected = state.ragasRuns.find((run) => run.run_id === state.selectedRagas?.run_id) || state.ragasRuns[0];
  $("ragas-history").value = selected.run_id;
  $("ragas-compare").value = state.ragasRuns[1]?.run_id || state.ragasRuns[0].run_id;
  renderRagasResult(selected);
  renderRagasComparison();
}
function renderRagasComparison() {
  const selected = state.ragasRuns.find((run) => run.run_id === $("ragas-history").value);
  const compared = state.ragasRuns.find((run) => run.run_id === $("ragas-compare").value);
  const box = $("ragas-comparison");
  if (!selected || !compared || selected.run_id === compared.run_id) {
    box.hidden = true;
    return;
  }
  const deltas = ragasMetricLabels.filter(([key]) => ragasMetricValue(selected.ragas, key) != null && ragasMetricValue(compared.ragas, key) != null)
    .map(([key, label]) => {
      const delta = Number(ragasMetricValue(selected.ragas, key)) - Number(ragasMetricValue(compared.ragas, key));
      return `${label}: ${delta > 0 ? "+" : ""}${delta.toFixed(3)}`;
    });
  box.textContent = `Selected run vs comparison run: ${deltas.join(" · ") || "No common RAGAS metrics"}`;
  box.hidden = false;
}
async function loadRagasHistory() {
  try {
    const response = await api("/api/eval/history");
    state.ragasRuns = response.runs || [];
    if (state.ragasRuns.length) {
      const latest = state.ragasRuns[0];
      state.ragasRuns[0] = await api(`/api/eval/history/${encodeURIComponent(latest.run_id)}`);
    }
    renderRagasHistory();
    return state.ragasRuns;
  } catch (error) {
    showError("ragas-error", error.message);
    return [];
  }
}
async function refreshRagas() {
  await loadEvaluationSet();
  await loadRagasHistory();
  await pollJob();
}
$("ragas-history").addEventListener("change", async () => {
  const id = $("ragas-history").value;
  try {
    const run = await api(`/api/eval/history/${encodeURIComponent(id)}`);
    renderRagasResult(run);
    renderRagasComparison();
  } catch (error) { showError("ragas-error", error.message); }
});
$("ragas-compare").addEventListener("change", renderRagasComparison);
$("ragas-run").addEventListener("click", () => {
  const topK = Number($("ragas-k").value);
  if (!Number.isInteger(topK) || topK < 1) return showError("ragas-error", "Top-K must be a positive integer.");
  startJob("ragas", "/api/eval/run", {
    top_k: topK,
    retrieval: $("ragas-mode").value,
    rewrite: $("ragas-rewrite").checked,
    provider: $("ragas-provider").value,
    judge: $("ragas-judge").value,
    api_key: providerKey($("ragas-provider").value),
    judge_api_key: providerKey($("ragas-judge").value),
  });
});

async function refreshOverviewResults() {
  try {
    const retrieval = await api("/api/eval/retrieval/history");
    const latest = retrieval.runs?.[0];
    if (latest) {
      setText("overview-retrieval-result", `Recall@K ${fmtScore(latest.metrics?.recall_at_k)} · MRR ${fmtScore(latest.metrics?.mrr)}`);
      setText("overview-retrieval-date", formatDate(latest.created_at));
    } else {
      setText("overview-retrieval-result", "No runs yet");
      setText("overview-retrieval-date", "Metrics use labeled chunk pairs");
    }
  } catch { /* evaluations may not have been run yet */ }
  try {
    const ragas = await api("/api/eval/history");
    const latest = ragas.runs?.[0];
    if (latest) {
      setText("overview-ragas-result", `Faithfulness ${fmtScore(latest.ragas?.faithfulness)}`);
      setText("overview-ragas-date", formatDate(latest.created_at));
    } else {
      setText("overview-ragas-result", "No runs yet");
      setText("overview-ragas-date", "Answer and context quality");
    }
  } catch { /* evaluations may not have been run yet */ }
}

async function refreshKnowledgeAndEvaluations() {
  await refreshStatus();
  await refreshOverviewResults();
  await refreshRetrieval();
  await refreshRagas();
}

loadSettings();
refreshStatus().then(() => refreshOverviewResults());
pollJob();
window.setInterval(() => {
  if (document.visibilityState === "visible") refreshStatus();
}, 30000);
