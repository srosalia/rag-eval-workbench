const state = {
  latestReport: null,
};

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function setActiveTab(tabName) {
  const isSearch = tabName === "search";
  document.getElementById("tab-search").classList.toggle("active", isSearch);
  document.getElementById("tab-search").setAttribute("aria-selected", String(isSearch));
  document.getElementById("panel-search").classList.toggle("active", isSearch);

  document.getElementById("tab-benchmark").classList.toggle("active", !isSearch);
  document.getElementById("tab-benchmark").setAttribute("aria-selected", String(!isSearch));
  document.getElementById("panel-benchmark").classList.toggle("active", !isSearch);

  if (!isSearch && !state.latestReport) {
    loadLatestBenchmark();
  }
}

async function loadHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) return;
    const data = await res.json();
    const isMock = data.llm_provider.startsWith("mock");
    const llmClass = isMock ? "pill-cobalt" : "pill-mint";
    document.getElementById("runtime-pills").innerHTML = `
      <span class="pill ${llmClass}">LLM: ${escapeHtml(data.llm_provider)}</span>
      <span class="pill">Embeddings: ${escapeHtml(data.embedding_provider)}</span>
      <span class="pill pill-mint">Store: ${escapeHtml(data.storage_backend)} (${data.chunk_count} chunks)</span>
    `;
  } catch {
    document.getElementById("runtime-pills").innerHTML =
      '<span class="pill">Runtime status unavailable</span>';
  }
}

async function loadDocuments() {
  const listEl = document.getElementById("document-list");
  const badgeEl = document.getElementById("corpus-count-badge");
  try {
    const res = await fetch("/api/documents");
    const docs = await res.json();
    badgeEl.textContent = `${docs.length} docs`;
    if (!docs.length) {
      listEl.innerHTML = '<li class="doc-item"><div class="doc-item-meta">No documents indexed yet.</div></li>';
      return;
    }
    listEl.innerHTML = docs
      .map(
        (doc) => `
          <li class="doc-item">
            <div class="doc-item-row">
              <div class="doc-item-info">
                <div class="doc-item-title">${escapeHtml(doc.title)}</div>
                <div class="doc-item-meta">
                  <code>${escapeHtml(doc.doc_id)}</code> · ${doc.chunk_count} chunks · sha256:${escapeHtml(doc.content_hash.slice(0, 10))}
                </div>
              </div>
              <button
                type="button"
                class="btn-delete"
                data-doc-id="${escapeHtml(doc.doc_id)}"
                aria-label="Delete ${escapeHtml(doc.title)}"
              >
                Delete
              </button>
            </div>
          </li>
        `
      )
      .join("");

    listEl.querySelectorAll(".btn-delete").forEach((btn) => {
      btn.addEventListener("click", () => handleDeleteDocument(btn));
    });
  } catch {
    listEl.innerHTML = '<li class="doc-item"><div class="doc-item-meta">Could not load indexed documents.</div></li>';
  }
}

async function handleDeleteDocument(buttonEl) {
  const docId = buttonEl.getAttribute("data-doc-id");
  const feedback = document.getElementById("corpus-feedback");
  if (!docId) return;

  buttonEl.disabled = true;
  buttonEl.textContent = "Deleting...";
  feedback.classList.add("hidden");
  feedback.classList.remove("feedback-error");

  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Could not delete document.");
    }
    feedback.textContent = data.message;
    feedback.classList.remove("hidden");
    await Promise.all([loadDocuments(), loadHealth()]);
  } catch (err) {
    feedback.textContent = err.message;
    feedback.classList.add("feedback-error");
    feedback.classList.remove("hidden");
    buttonEl.disabled = false;
    buttonEl.textContent = "Delete";
  }
}

function renderQueryResponse(data) {
  const answerCard = document.getElementById("answer-card");
  const evidenceCard = document.getElementById("evidence-card");
  const badgeEl = document.getElementById("answer-status-badge");
  const answerTextEl = document.getElementById("answer-text");
  const refusalEl = document.getElementById("refusal-reason");
  const citationsBlock = document.getElementById("citations-block");
  const citationBadges = document.getElementById("citation-badges");
  const telemetryEl = document.getElementById("telemetry-strip");

  answerCard.classList.remove("hidden");
  evidenceCard.classList.remove("hidden");

  if (data.refused) {
    badgeEl.textContent = "Refused — Insufficient Evidence";
    badgeEl.className = "status-badge badge-refused";
    refusalEl.textContent = `Refusal guard triggered: ${data.refusal_reason || "Support score below threshold."}`;
    refusalEl.classList.remove("hidden");
  } else {
    badgeEl.textContent = data.grounded ? "Sources linked" : "No sources linked";
    badgeEl.className = data.grounded ? "status-badge badge-grounded" : "status-badge badge-refused";
    refusalEl.classList.add("hidden");
  }

  answerTextEl.textContent = data.answer;

  if (data.citations && data.citations.length > 0) {
    citationsBlock.classList.remove("hidden");
    citationBadges.innerHTML = data.citations
      .map(
        (cit) => `
          <button type="button" class="citation-pill" data-chunk-id="${escapeHtml(cit.chunk_id)}">
            [${escapeHtml(cit.doc_id)} · ${escapeHtml(cit.section)}]
            ${data.citation_audit?.appended_chunk_id === cit.chunk_id ? "(auto-added)"
              : data.citation_audit?.inferred_chunk_ids?.includes(cit.chunk_id) ? "(inferred)" : ""}
          </button>
        `
      )
      .join("");

    citationBadges.querySelectorAll(".citation-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.getAttribute("data-chunk-id");
        highlightEvidenceChunk(targetId);
      });
    });
  } else {
    citationsBlock.classList.add("hidden");
    citationBadges.innerHTML = "";
  }

  telemetryEl.innerHTML = `
    <span>Method: <strong>${escapeHtml(data.retrieval_method)}</strong></span>
    <span>Latency: <strong>${data.latency_ms.toFixed(2)} ms</strong></span>
    <span>Tokens: <strong>${data.tokens.total_tokens}</strong> (${data.tokens.prompt_tokens} in / ${data.tokens.completion_tokens} out)</span>
    <span>Runtime Cost: <strong>$${data.estimated_cost_usd.toFixed(6)}</strong></span>
    <span>LLM: <strong>${escapeHtml(data.llm_provider)}</strong></span>
  `;

  document.getElementById("evidence-subtitle").textContent =
    `Showing top ${data.evidence.length} chunks ranked by ${data.retrieval_method}`;

  const evidenceList = document.getElementById("evidence-list");
  if (!data.evidence.length) {
    evidenceList.innerHTML = '<p class="muted-copy">No evidence chunks returned.</p>';
    return;
  }

  evidenceList.innerHTML = data.evidence
    .map(
      (chunk) => `
        <article class="evidence-item" data-chunk-id="${escapeHtml(chunk.chunk_id)}">
          <div class="evidence-top">
            <div class="evidence-title">
              <span class="rank-tag">#${chunk.rank}</span>
              ${escapeHtml(chunk.doc_id)} · ${escapeHtml(chunk.section)}
            </div>
            <span class="helper-note">${escapeHtml(chunk.title)}</span>
          </div>
          <p class="evidence-content">${escapeHtml(chunk.content)}</p>
          <div class="score-grid">
            <span class="score-pill">BM25: <strong>${chunk.bm25_score.toFixed(2)}</strong></span>
            <span class="score-pill">Vector: <strong>${chunk.vector_score.toFixed(3)}</strong></span>
            <span class="score-pill">RRF: <strong>${chunk.rrf_score.toFixed(5)}</strong></span>
            <span class="score-pill">Rerank: <strong>${chunk.rerank_score.toFixed(3)}</strong></span>
            <span class="score-pill">Retrieval support: <strong>${chunk.support_score.toFixed(3)}</strong></span>
          </div>
        </article>
      `
    )
    .join("");
}

function highlightEvidenceChunk(chunkId) {
  const items = document.querySelectorAll(".evidence-item");
  items.forEach((el) => {
    const match = el.getAttribute("data-chunk-id") === chunkId;
    el.classList.toggle("highlighted", match);
    if (match) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  });
}

async function runQuery(event) {
  event.preventDefault();
  const question = document.getElementById("question-input").value.trim();
  const retrieval_method = document.getElementById("method-select").value;
  const top_k = Number(document.getElementById("topk-select").value);
  if (!question) return;

  const btn = document.getElementById("run-query-btn");
  btn.disabled = true;
  btn.textContent = "Running...";

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, retrieval_method, top_k }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Query request failed.");
    }
    const data = await res.json();
    renderQueryResponse(data);
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Query";
  }
}

async function handleUpload(event) {
  event.preventDefault();
  const fileInput = document.getElementById("file-input");
  const titleInput = document.getElementById("paste-title-input");
  const pasteInput = document.getElementById("paste-text-input");
  const feedback = document.getElementById("upload-feedback");
  const uploadBtn = document.getElementById("upload-btn");

  const hasFile = fileInput.files && fileInput.files.length > 0;
  const pastedText = pasteInput.value.trim();

  feedback.classList.add("hidden");
  feedback.classList.remove("feedback-error");

  if (!hasFile && !pastedText) {
    feedback.textContent = "Select a file or paste policy text before indexing.";
    feedback.classList.add("feedback-error");
    feedback.classList.remove("hidden");
    return;
  }

  const formData = new FormData();
  if (hasFile) {
    formData.append("file", fileInput.files[0]);
  } else {
    formData.append("title", titleInput.value.trim());
    formData.append("pasted_text", pastedText);
  }
  formData.append("chunk_size", document.getElementById("chunk-size-input").value);
  formData.append("chunk_overlap", document.getElementById("chunk-overlap-input").value);

  uploadBtn.disabled = true;
  uploadBtn.textContent = "Indexing...";

  try {
    const res = await fetch("/api/documents", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Document upload failed.");
    }
    feedback.textContent = `${data.message} (doc_id: ${data.doc_id}, sha256: ${data.content_hash.slice(0, 12)})`;
    feedback.classList.remove("hidden");
    fileInput.value = "";
    titleInput.value = "";
    pasteInput.value = "";
    await Promise.all([loadDocuments(), loadHealth()]);
  } catch (err) {
    feedback.textContent = err.message;
    feedback.classList.add("feedback-error");
    feedback.classList.remove("hidden");
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = "Index Document";
  }
}

function renderBenchmarkReport(report) {
  state.latestReport = report;
  const percent = (rate) => rate == null ? "N/A" : (rate * 100).toFixed(1) + "%";

  const metaEl = document.getElementById("eval-meta");
  metaEl.innerHTML = `
    <span class="pill pill-cobalt">Mode: ${escapeHtml(report.llm_provider)}</span>
    <span class="pill">Embeddings: ${escapeHtml(report.embedding_provider)}</span>
    <span class="pill">Store: ${escapeHtml(report.storage_backend)}</span>
    <span class="pill">Questions: ${report.total_questions}</span>
    <span class="pill">Generated: ${escapeHtml(new Date(report.generated_at).toLocaleString())}</span>
  `;

  const tbody = document.getElementById("benchmark-tbody");
  tbody.innerHTML = report.methods
    .map((m) => {
      const isBest = m.method === "hybrid_rerank";
      return `
        <tr class="${isBest ? "row-best" : ""}">
          <td><code>${escapeHtml(m.method)}</code></td>
          <td class="num"><strong>${(m.recall_at_3 * 100).toFixed(1)}%</strong></td>
          <td class="num"><strong>${m.mrr_at_3.toFixed(3)}</strong></td>
          <td class="num">${(m.citation_grounding_rate * 100).toFixed(1)}%</td>
          <td class="num">${percent(m.citation_metrics?.raw_presence)}</td>
          <td class="num">${percent(m.citation_metrics?.raw_validity)}</td>
          <td class="num">${percent(m.citation_metrics?.automatic_rate)}</td>
          <td class="num">${percent(m.unanswerable_refusal_rate)}</td>
          <td class="num">${percent(m.false_refusal_rate)}</td>
          <td class="num">${m.p50_latency_ms.toFixed(2)} ms</td>
          <td class="num">${m.p95_latency_ms.toFixed(2)} ms</td>
          <td class="num">$${m.projected_cost_100_claude_sonnet_usd.toFixed(4)}</td>
          <td class="num">$${m.projected_cost_100_gpt4o_mini_usd.toFixed(4)}</td>
        </tr>
      `;
    })
    .join("");

  renderTraceTable();
}

function renderTraceTable() {
  const report = state.latestReport;
  const tbody = document.getElementById("trace-tbody");
  if (!report || !report.details) {
    tbody.innerHTML = '<tr><td colspan="6" class="empty-cell">No benchmark trace loaded yet.</td></tr>';
    return;
  }

  const selectedMethod = document.getElementById("trace-method-select").value;
  const rows = report.details[selectedMethod] || [];

  tbody.innerHTML = rows
    .map((row) => {
      const expected = row.answerable
        ? `<code>${escapeHtml(row.expected_doc_id)} · ${escapeHtml(row.expected_section)}</code>`
        : '<span class="pill">Unanswerable Trap</span>';
      const topRetrieved = row.retrieved_sections.length
        ? `<code>${escapeHtml(row.retrieved_sections[0])}</code>`
        : "—";

      let outcomeHtml;
      if (row.answerable) {
        if (row.hit_at_3 && !row.refused) {
          const rankLabel = row.reciprocal_rank === 1 ? "Hit #1" : row.reciprocal_rank === 0.5 ? "Hit #2" : "Hit #3";
          outcomeHtml = `<span class="outcome-pass">${rankLabel}</span>`;
        } else {
          outcomeHtml = `<span class="outcome-miss">${row.refused ? "False Refusal" : "Miss"}</span>`;
        }
      } else {
        outcomeHtml = row.refused
          ? '<span class="outcome-pass">Refused</span>'
          : '<span class="outcome-miss">Hallucinated</span>';
      }

      return `
        <tr>
          <td><code>${escapeHtml(row.id)}</code></td>
          <td>${escapeHtml(row.question)}</td>
          <td>${expected}</td>
          <td>${topRetrieved}</td>
          <td class="num">${outcomeHtml}</td>
          <td class="num">${row.latency_ms.toFixed(2)} ms</td>
        </tr>
      `;
    })
    .join("");
}

async function loadLatestBenchmark() {
  try {
    const res = await fetch("/api/eval/latest");
    if (!res.ok) return;
    const report = await res.json();
    renderBenchmarkReport(report);
  } catch {
    // Keep empty state until user triggers run
  }
}

async function triggerBenchmarkRun() {
  const btn = document.getElementById("run-eval-btn");
  btn.disabled = true;
  btn.textContent = "Running Benchmark...";
  try {
    const res = await fetch("/api/eval/run", { method: "POST" });
    if (!res.ok) {
      throw new Error("Benchmark run failed.");
    }
    const report = await res.json();
    renderBenchmarkReport(report);
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 22-Question Benchmark";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("tab-search").addEventListener("click", () => setActiveTab("search"));
  document.getElementById("tab-benchmark").addEventListener("click", () => setActiveTab("benchmark"));

  document.getElementById("query-form").addEventListener("submit", runQuery);
  document.getElementById("upload-form").addEventListener("submit", handleUpload);
  document.getElementById("run-eval-btn").addEventListener("click", triggerBenchmarkRun);
  document.getElementById("trace-method-select").addEventListener("change", renderTraceTable);

  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("question-input").value = chip.getAttribute("data-question");
      document.getElementById("query-form").requestSubmit();
    });
  });

  loadHealth();
  loadDocuments();
});
