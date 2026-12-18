const $ = (id) => document.getElementById(id);

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "knowledge") {
      loadKnowledgeBase();
    }
  });
});

// Sample prompt chips
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("queryInput").value = chip.dataset.query;
    $("queryForm").dispatchEvent(new Event("submit"));
  });
});

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    $("healthPills").innerHTML = `
      <span class="pill">Vector DB: ${escapeHtml(data.vector_db_backend)}</span>
      <span class="pill">Embeddings: ${escapeHtml(data.embedding_backend)}</span>
      <span class="pill">LLM: ${escapeHtml(data.llm_provider)}</span>
      <span class="pill">KB: ${data.total_documents} docs / ${data.total_chunks} chunks</span>
    `;
  } catch (err) {
    $("healthPills").innerHTML = `<span class="pill">API Offline</span>`;
  }
}

async function loadKnowledgeBase() {
  const res = await fetch("/api/knowledge");
  const data = await res.json();
  $("kbCountBadge").textContent = `${data.total_documents} docs / ${data.total_chunks} chunks`;
  $("kbDocsList").innerHTML = data.documents
    .map(
      (doc) => `
      <div class="subcard">
        <div class="card-head" style="margin-bottom:0.3rem;">
          <strong>${escapeHtml(doc.title)}</strong>
          <span class="badge badge-neutral">${escapeHtml(doc.resource_type)}</span>
        </div>
        <div class="muted small">
          Authority: ${escapeHtml(doc.authority)} | Ref: ${escapeHtml(doc.reference_code || "N/A")} | Chunks: ${doc.chunk_count}
        </div>
      </div>
    `
    )
    .join("");
}

function renderQueryResult(data) {
  $("resultsGrid").classList.remove("hidden");

  // Safety badge
  const approved = data.validation?.approved;
  const badge = $("safetyBadge");
  badge.textContent = approved ? "SAFETY VERIFIED" : "SAFETY WARNING / REJECTED";
  badge.className = `badge ${approved ? "badge-pass" : "badge-fail"}`;

  $("finalResponseText").textContent = data.final_response;

  // Metrics
  const confPct = Math.round((data.confidence_score || 0) * 100);
  $("confidenceScore").textContent = `${confPct}%`;
  const cLabel = $("confidenceLabel");
  cLabel.textContent = data.confidence_label || "Low";
  cLabel.className = `badge ${
    confPct >= 75 ? "badge-pass" : confPct >= 50 ? "badge-warn" : "badge-fail"
  }`;
  $("confidenceBar").style.width = `${confPct}%`;
  $("confidenceBar").style.background =
    confPct >= 75 ? "#16a34a" : confPct >= 50 ? "#d97706" : "#dc2626";

  const consPct = Math.round((data.validation?.consistency_score || 0) * 100);
  $("consistencyScore").textContent = `${consPct}%`;
  $("consistencyStatus").textContent = data.validation?.consistency_passed
    ? "Grounded in retrieved sources"
    : "Low source overlap";

  $("totalLatency").textContent = `${data.metrics?.total_ms ?? "--"} ms`;
  $("attemptCount").textContent = `Generation attempts: ${data.metrics?.attempts ?? 1}`;

  // 4-Stage Safety Validation Layer breakdown
  const val = data.validation || {};
  const evCount = (data.highlighted_evidence || []).length;
  const safetyFlags = val.safety_flags || [];
  $("safetyChecksGrid").innerHTML = `
    <div class="safety-check-item">
      <span>1. Source Consistency</span>
      <span class="badge ${val.consistency_passed ? "badge-pass" : "badge-fail"}">
        ${val.consistency_passed ? "PASS" : "FAIL"} (${consPct}%)
      </span>
    </div>
    <div class="safety-check-item">
      <span>2. Confidence Estimation</span>
      <span class="badge ${confPct >= 45 ? "badge-pass" : "badge-fail"}">
        ${confPct}% (${escapeHtml(data.confidence_label || "Low")})
      </span>
    </div>
    <div class="safety-check-item">
      <span>3. Rule-Based Safety</span>
      <span class="badge ${safetyFlags.length === 0 ? "badge-pass" : "badge-fail"}">
        ${safetyFlags.length === 0 ? "PASS (0 flags)" : `${safetyFlags.length} Flag(s)`}
      </span>
    </div>
    <div class="safety-check-item">
      <span>4. Evidence Alignment</span>
      <span class="badge ${evCount > 0 ? "badge-pass" : "badge-warn"}">
        ${evCount} Claim(s) Aligned
      </span>
    </div>
  `;

  // Evidence cards
  const evList = data.highlighted_evidence || [];
  $("evidenceList").innerHTML = evList.length
    ? evList
        .map(
          (ev) => `
          <div class="subcard">
            <div class="card-head" style="margin-bottom:0.25rem;">
              <strong>${escapeHtml(ev.evidence_id)} &mdash; ${escapeHtml(ev.source_name)}</strong>
              <span class="badge badge-pass">Alignment ${Math.round(ev.alignment_score * 100)}%</span>
            </div>
            <div class="small"><strong>Claim:</strong> ${escapeHtml(ev.claim_text)}</div>
            <div class="subcard-highlight"><strong>Matched Evidence:</strong> "${escapeHtml(ev.highlighted_text)}"</div>
            <div class="muted small">${escapeHtml(ev.citation)}</div>
          </div>
        `
        )
        .join("")
    : `<div class="muted small">No aligned evidence snippets extracted.</div>`;

  // Citations
  const cites = data.citations || [];
  $("citationsList").innerHTML = cites.length
    ? cites.map((c, idx) => `<li><strong>[Source ${idx + 1}]</strong> ${escapeHtml(c)}</li>`).join("")
    : `<li>No sources cited.</li>`;

  // Trace
  $("traceList").innerHTML = (data.pipeline_trace || [])
    .map(
      (step) => `
      <div class="trace-item">
        <div><strong>${escapeHtml(step.step)}</strong> <span class="badge badge-neutral">${escapeHtml(step.status)}</span></div>
        <div class="muted small">${escapeHtml(JSON.stringify(step.details))}</div>
      </div>
    `
    )
    .join("");

  // Query analysis
  const qa = data.query_analysis || {};
  $("queryMeta").innerHTML = `
    <div><strong>Intent:</strong> ${escapeHtml(qa.semantic_intent)}</div>
    <div><strong>Hazards:</strong> ${escapeHtml((qa.hazard_types || []).join(", "))}</div>
    <div><strong>Key Concepts:</strong> ${escapeHtml((qa.key_concepts || []).join(", "))}</div>
    <div><strong>Urgent:</strong> ${qa.is_emergency_urgent ? "Yes" : "No"}</div>
  `;

  // Retrieved chunks
  $("retrievedChunksList").innerHTML = (data.retrieved_chunks || [])
    .map(
      (ch, idx) => `
      <div class="subcard">
        <div class="card-head" style="margin-bottom:0.25rem;">
          <strong>[Source ${idx + 1}] ${escapeHtml(ch.source_title)}</strong>
          <span class="badge badge-neutral">Hybrid ${ch.relevance_score}</span>
        </div>
        <div class="muted small">Semantic: ${ch.semantic_score} | BM25: ${ch.bm25_score} | Section: ${escapeHtml(ch.section_title)}</div>
        <div class="small" style="margin-top:0.35rem;">${escapeHtml(ch.text.slice(0, 260))}${ch.text.length > 260 ? "..." : ""}</div>
      </div>
    `
    )
    .join("");
}

$("queryForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = $("queryInput").value.trim();
  if (!query) return;
  $("submitBtn").disabled = true;
  $("loadingBanner").classList.remove("hidden");

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        role: $("userRole").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      alert(data.message || "Error querying SafeRAG-DR");
      return;
    }
    renderQueryResult(data);
  } finally {
    $("submitBtn").disabled = false;
    $("loadingBanner").classList.add("hidden");
  }
});

$("ingestForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const statusEl = $("ingestStatus");
  statusEl.classList.remove("hidden");
  statusEl.textContent = "Ingesting and re-indexing...";

  const res = await fetch("/api/knowledge/ingest", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Admin-Key": $("adminKey").value,
    },
    body: JSON.stringify({
      title: $("docTitle").value,
      category_folder: $("docCategory").value,
      resource_type: $("docCategory").selectedOptions[0].text,
      authority: $("docAuthority").value,
      reference_code: $("docRefCode").value,
      content: $("docContent").value,
    }),
  });
  const data = await res.json();
  if (res.ok) {
    statusEl.className = "status-msg badge-pass";
    statusEl.textContent = `Indexed "${data.title}" (${data.total_documents} docs, ${data.total_chunks} chunks).`;
    $("ingestForm").reset();
    loadHealth();
    loadKnowledgeBase();
  } else {
    statusEl.className = "status-msg badge-fail";
    statusEl.textContent = data.message || "Ingestion failed.";
  }
});

$("runEvalBtn").addEventListener("click", async () => {
  $("runEvalBtn").disabled = true;
  $("runEvalBtn").textContent = "Running...";
  try {
    const res = await fetch("/api/evaluate", { method: "POST" });
    const data = await res.json();
    $("evalSummary").classList.remove("hidden");
    $("evalTableWrap").classList.remove("hidden");
    $("evalRecall").textContent = `${Math.round(data.recall_at_k * 100)}% (K=${data.top_k})`;
    $("evalSafety").textContent = `${Math.round(data.safety_compliance_rate * 100)}%`;
    $("evalLatency").textContent = `${data.avg_latency_ms} ms`;

    $("evalTableBody").innerHTML = data.cases
      .map(
        (c) => `
        <tr>
          <td>${escapeHtml(c.query)}</td>
          <td>${escapeHtml(c.expected_doc)}</td>
          <td>${escapeHtml(c.top_retrieved_doc || "None")} ${c.retrieval_hit ? "&#10003;" : "&#10007;"}</td>
          <td>${Math.round(c.confidence_score * 100)}%</td>
          <td><span class="badge ${c.safety_approved ? "badge-pass" : "badge-fail"}">${c.safety_approved ? "Approved" : "Rejected"}</span></td>
          <td>${c.latency_ms} ms</td>
        </tr>
      `
      )
      .join("");
  } finally {
    $("runEvalBtn").disabled = false;
    $("runEvalBtn").textContent = "Run Benchmark Suite";
  }
});

loadHealth();
