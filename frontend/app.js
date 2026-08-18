/* AnswerScript frontend — plain JS, no build step, calls the FastAPI backend. */

const API = ""; // same-origin: FastAPI serves this file too
let state = {
  activeSheetId: null,
  studentId: null,
  uploadedFile: null,
};

// ---------------- navigation ----------------
const VIEW_META = {
  dashboard: ["Dashboard", "Overview of uploaded answer sheets"],
  upload: ["Upload &amp; Process", "Upload a scanned sheet and run preprocessing / OCR"],
  questions: ["Questions &amp; Answer Key", "Define expected answers, then run AI evaluation"],
  review: ["Teacher Review", "Verify, edit or override each AI mark suggestion"],
  results: ["Final Results", "Consolidated marks after teacher verification"],
};

document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => showView(btn.dataset.view));
});

function showView(name) {
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.add("hidden"));
  document.getElementById(`view-${name}`).classList.remove("hidden");
  const [title, subtitle] = VIEW_META[name];
  document.getElementById("view-title").innerHTML = title;
  document.getElementById("view-subtitle").innerHTML = subtitle;

  if (name === "dashboard") refreshDashboard();
  if (name === "questions") refreshQuestions();
  if (name === "review") refreshReview();
  if (name === "results") refreshResults();
}

// ---------------- banner ----------------
function showBanner(message, type = "info") {
  const el = document.getElementById("banner");
  el.textContent = message;
  el.className = `banner ${type === "error" ? "error" : type === "success" ? "success" : ""}`;
  el.classList.remove("hidden");
  clearTimeout(showBanner._t);
  showBanner._t = setTimeout(() => el.classList.add("hidden"), 6000);
}

async function api(path, options = {}) {
  const res = await fetch(API + path, options);
  let data = null;
  try { data = await res.json(); } catch (_) { /* non-JSON (e.g. CSV) */ }
  if (!res.ok) {
    const detail = data && data.detail ? data.detail : res.statusText;
    throw new Error(detail);
  }
  return data;
}

// ---------------- sheet picker ----------------
async function refreshSheetPicker(selectId) {
  const sheets = await api("/api/sheets");
  const select = document.getElementById("active-sheet");
  select.innerHTML = '<option value="">— none selected —</option>';
  sheets.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = `#${s.id} — ${s.student_name || "Unassigned"} (${s.status})`;
    select.appendChild(opt);
  });
  if (selectId) {
    select.value = selectId;
    state.activeSheetId = selectId;
  }
  return sheets;
}

document.getElementById("active-sheet").addEventListener("change", (e) => {
  state.activeSheetId = e.target.value || null;
  if (state.activeSheetId) {
    refreshQuestions();
    refreshReview();
    refreshResults();
  }
});

// ---------------- dashboard ----------------
async function refreshDashboard() {
  try {
    const stats = await api("/api/dashboard/stats");
    document.getElementById("stat-sheets").textContent = stats.total_sheets;
    document.getElementById("stat-evaluated").textContent = stats.evaluated_sheets;
    document.getElementById("stat-pending").textContent = stats.pending_review_answers;
    document.getElementById("stat-students").textContent = stats.total_students;

    const sheets = await refreshSheetPicker();
    const tbody = document.getElementById("sheets-table-body");
    if (!sheets.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="muted">No answer sheets yet. Upload one or run the offline demo.</td></tr>';
      return;
    }
    tbody.innerHTML = sheets.map((s) => `
      <tr>
        <td>#${s.id}</td>
        <td>${s.student_name || "—"}${s.register_number ? " · " + s.register_number : ""}</td>
        <td>${s.original_filename}</td>
        <td>${s.status}</td>
        <td>${s.created_at || ""}</td>
      </tr>`).join("");
  } catch (err) {
    showBanner("Could not load dashboard: " + err.message, "error");
  }
}

// ---------------- upload view ----------------
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => e.preventDefault());
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files.length) handleFileChosen(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) handleFileChosen(fileInput.files[0]);
});
function handleFileChosen(file) {
  state.uploadedFile = file;
  document.getElementById("file-name").textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  document.getElementById("upload-btn").disabled = false;
}

document.getElementById("save-student-btn").addEventListener("click", async () => {
  const name = document.getElementById("student-name").value.trim();
  const reg = document.getElementById("student-reg").value.trim();
  const cls = document.getElementById("student-class").value.trim();
  if (!name || !reg) {
    showBanner("Please enter both student name and register number.", "error");
    return;
  }
  try {
    const student = await api("/api/students", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, register_number: reg, class_section: cls || null }),
    });
    state.studentId = student.id;
    document.getElementById("student-status").textContent = `Saved: ${student.name} (#${student.id})`;
  } catch (err) {
    showBanner("Could not save student: " + err.message, "error");
  }
});

document.getElementById("upload-btn").addEventListener("click", async () => {
  if (!state.uploadedFile) return;
  const formData = new FormData();
  formData.append("file", state.uploadedFile);
  if (state.studentId) formData.append("student_id", state.studentId);
  try {
    const sheet = await api("/api/upload", { method: "POST", body: formData });
    state.activeSheetId = sheet.id;
    showBanner(`Uploaded. Answer sheet #${sheet.id} created.`, "success");
    await refreshSheetPicker(sheet.id);
    document.getElementById("img-original").src = `/files/${sheet.original_path_rel}`;
    resetPipelineUI();
  } catch (err) {
    showBanner("Upload failed: " + err.message, "error");
  }
});

function resetPipelineUI() {
  ["preprocess", "ocr", "chars"].forEach((s) => document.getElementById(`step-${s}`).classList.remove("done"));
  document.getElementById("ocr-output").textContent = "Run OCR to see extracted text here.";
  document.getElementById("img-processed").removeAttribute("src");
}

document.querySelectorAll(".run-step").forEach((btn) => {
  btn.addEventListener("click", () => runPipelineStep(btn.dataset.action));
});

async function runPipelineStep(action) {
  if (!state.activeSheetId) {
    showBanner("Upload an answer sheet first.", "error");
    return;
  }
  const statusEl = document.getElementById("processing-status");
  statusEl.textContent = "Processing…";
  try {
    if (action === "preprocess") {
      const out = await api(`/api/sheets/${state.activeSheetId}/preprocess`, { method: "POST" });
      document.getElementById("img-processed").src = `/files/${out.final}`;
      document.getElementById("step-preprocess").classList.add("done");
      statusEl.textContent = "Preprocessing complete — grayscale, deskew, denoise, contrast, binarisation applied.";
    } else if (action === "ocr") {
      const out = await api(`/api/sheets/${state.activeSheetId}/ocr`, { method: "POST" });
      document.getElementById("ocr-output").textContent = out.text || "(no text detected)";
      document.getElementById("step-ocr").classList.add("done");
      statusEl.textContent = out.demo_mode
        ? `⚠ ${out.warning}`
        : `OCR complete via ${out.engine} (avg confidence ${out.confidence}%).`;
    } else if (action === "chars") {
      const out = await api(`/api/sheets/${state.activeSheetId}/recognize-characters`, { method: "POST" });
      document.getElementById("step-chars").classList.add("done");
      statusEl.textContent = out.model_used
        ? `Detected ${out.predictions.length} character/numeral blobs using the trained CNN.`
        : `Detected ${out.predictions.length} blobs. ${out.warning || ""}`;
    }
  } catch (err) {
    statusEl.textContent = "";
    showBanner(`Step failed: ${err.message}`, "error");
  }
}

// ---------------- questions view ----------------
document.getElementById("add-question-btn").addEventListener("click", async () => {
  if (!state.activeSheetId) { showBanner("Select or upload an answer sheet first.", "error"); return; }
  const q_number = parseInt(document.getElementById("q-number").value, 10);
  const question_text = document.getElementById("q-text").value.trim();
  const expected_answer = document.getElementById("q-expected").value.trim();
  const max_marks = parseFloat(document.getElementById("q-marks").value);
  if (!q_number || !question_text || !expected_answer || !max_marks) {
    showBanner("Fill in question number, text, expected answer and max marks.", "error");
    return;
  }
  try {
    await api(`/api/sheets/${state.activeSheetId}/questions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ q_number, question_text, expected_answer, max_marks }),
    });
    ["q-number", "q-text", "q-expected", "q-marks"].forEach((id) => (document.getElementById(id).value = ""));
    refreshQuestions();
  } catch (err) {
    showBanner("Could not add question: " + err.message, "error");
  }
});

async function refreshQuestions() {
  const container = document.getElementById("questions-list");
  if (!state.activeSheetId) {
    container.innerHTML = '<p class="muted">Select an answer sheet first.</p>';
    return;
  }
  try {
    const qs = await api(`/api/sheets/${state.activeSheetId}/questions`);
    container.innerHTML = qs.length
      ? qs.map((q) => `
        <div class="question-card">
          <div class="q-head"><span>Q${q.q_number} · ${q.max_marks} marks</span></div>
          <p><strong>${escapeHtml(q.question_text)}</strong></p>
          <p>Expected: ${escapeHtml(q.expected_answer)}</p>
        </div>`).join("")
      : '<p class="muted">No questions added yet.</p>';
  } catch (err) {
    showBanner("Could not load questions: " + err.message, "error");
  }
}

document.getElementById("evaluate-btn").addEventListener("click", async () => {
  if (!state.activeSheetId) { showBanner("Select an answer sheet first.", "error"); return; }
  try {
    await api(`/api/sheets/${state.activeSheetId}/evaluate`, { method: "POST" });
    showBanner("AI evaluation complete. Open Teacher Review to verify marks.", "success");
    showView("review");
  } catch (err) {
    showBanner("Evaluation failed: " + err.message, "error");
  }
});

// ---------------- review view ----------------
async function refreshReview() {
  const container = document.getElementById("review-list");
  if (!state.activeSheetId) {
    container.innerHTML = '<p class="muted">Select an answer sheet first.</p>';
    return;
  }
  try {
    const answers = await api(`/api/sheets/${state.activeSheetId}/answers`);
    if (!answers.length) {
      container.innerHTML = '<p class="muted">Run evaluation first (Questions tab) to see AI suggestions here.</p>';
      return;
    }
    container.innerHTML = answers.map((a) => reviewCardHtml(a)).join("");
    container.querySelectorAll("[data-verify]").forEach((btn) => {
      btn.addEventListener("click", () => verifyAnswer(btn.dataset.id, btn.dataset.verify));
    });
  } catch (err) {
    showBanner("Could not load review data: " + err.message, "error");
  }
}

function reviewCardHtml(a) {
  const status = a.teacher_status;
  return `
  <div class="review-card">
    <p class="q-title">Q${a.q_number}. ${escapeHtml(a.question_text)} <span class="muted small">(${a.max_marks} marks)</span></p>
    <div class="review-grid">
      <div class="review-block">
        <h5>Student answer (OCR)</h5>
        <p>${a.ocr_text ? escapeHtml(a.ocr_text) : "<em>No answer detected</em>"}</p>
      </div>
      <div class="review-block">
        <h5>Expected answer</h5>
        <p>${escapeHtml(a.expected_answer)}</p>
      </div>
    </div>
    <span class="ai-tag">AI suggests ${a.ai_mark} / ${a.max_marks}</span>
    <p class="small muted">${escapeHtml(a.ai_reason || "")}</p>
    <p class="small"><strong>Feedback:</strong> ${escapeHtml(a.ai_feedback || "")}</p>
    <div class="verify-row">
      <button class="btn btn-tiny" data-verify="accept" data-id="${a.id}">Accept AI result</button>
      <button class="btn btn-tiny" data-verify="reject" data-id="${a.id}">Reject</button>
      <input type="number" step="0.5" min="0" max="${a.max_marks}" placeholder="Mark" id="mark-${a.id}" value="${a.final_mark ?? ''}" />
      <input type="text" placeholder="Feedback override" id="feedback-${a.id}" value="${a.final_feedback ? escapeHtml(a.final_feedback) : ''}" style="flex:1; min-width:160px;" />
      <button class="btn btn-tiny" data-verify="edit" data-id="${a.id}">Save edit</button>
      <span class="status-pill ${status}">${status}</span>
    </div>
  </div>`;
}

async function verifyAnswer(id, action) {
  const body = { action };
  if (action === "edit" || action === "reject") {
    const markInput = document.getElementById(`mark-${id}`);
    const fbInput = document.getElementById(`feedback-${id}`);
    if (markInput.value !== "") body.final_mark = parseFloat(markInput.value);
    body.final_feedback = fbInput.value || null;
  }
  try {
    await api(`/api/answers/${id}/verify`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    refreshReview();
  } catch (err) {
    showBanner("Could not save verification: " + err.message, "error");
  }
}

// ---------------- results view ----------------
async function refreshResults() {
  const summaryEl = document.getElementById("result-summary");
  const tbody = document.getElementById("results-table-body");
  if (!state.activeSheetId) {
    summaryEl.innerHTML = '<p class="muted">Select a sheet and complete evaluation to see final results.</p>';
    tbody.innerHTML = "";
    return;
  }
  try {
    const r = await api(`/api/sheets/${state.activeSheetId}/results`);
    const student = r.student || {};
    summaryEl.innerHTML = `
      <div class="rs-item"><span class="rs-label">Student</span><span class="rs-value" style="font-size:16px">${student.name || "—"}</span></div>
      <div class="rs-item"><span class="rs-label">Register No.</span><span class="rs-value" style="font-size:16px">${student.register_number || "—"}</span></div>
      <div class="rs-item"><span class="rs-label">Total marks</span><span class="rs-value">${r.total_marks} / ${r.max_marks}</span></div>
      <div class="rs-item"><span class="rs-label">Percentage</span><span class="rs-value">${r.percentage}%</span></div>
      ${!r.fully_verified ? '<p class="muted small" style="grid-column:1/-1">⚠ Not all answers verified yet — totals shown use AI-suggested marks where the teacher has not yet decided.</p>' : ""}
    `;
    tbody.innerHTML = r.questions.map((q) => `
      <tr>
        <td>Q${q.q_number}</td>
        <td>${escapeHtml(q.question_text)}</td>
        <td>${q.max_marks}</td>
        <td>${q.ai_mark ?? "—"}</td>
        <td>${q.final_mark ?? "<em>pending</em>"}</td>
        <td>${q.teacher_status}</td>
      </tr>`).join("");
  } catch (err) {
    showBanner("Could not load results: " + err.message, "error");
  }
}

document.getElementById("export-btn").addEventListener("click", () => {
  if (!state.activeSheetId) { showBanner("Select an answer sheet first.", "error"); return; }
  window.open(`${API}/api/sheets/${state.activeSheetId}/export`, "_blank");
});

// ---------------- demo mode ----------------
document.getElementById("demo-btn").addEventListener("click", async () => {
  showBanner("Loading offline demo data and running the full pipeline…");
  try {
    const res = await api("/api/demo/load", { method: "POST" });
    state.activeSheetId = res.sheet_id;
    showBanner("Demo loaded: sample sheet processed, OCR'd and AI-evaluated. Opening Teacher Review…", "success");
    await refreshSheetPicker(res.sheet_id);
    showView("review");
  } catch (err) {
    showBanner("Demo failed to load: " + err.message, "error");
  }
});

// ---------------- utils ----------------
function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

// initial load
refreshDashboard();
