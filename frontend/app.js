const state = { runs: [], runAId: null, runBId: null, runA: null, runB: null, contrast: null, benchmarkFilter: "all", capabilities: { cuda_available: false, hf_token_set: false } };
const PLOT_LIGHT = { paper_bgcolor: "#fff", plot_bgcolor: "#f8fafc", font: { color: "#0f172a", family: "Inter, sans-serif", size: 11 }, margin: { t: 28, r: 12, b: 36, l: 48 } };
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));

async function apiJson(url, opts = {}) {
  const res = await fetch(url, { cache: "no-store", ...opts });
  if (!res.ok) throw new Error((await res.json().catch(() => ({ detail: res.statusText }))).detail || res.statusText);
  return res.json();
}

function showGpuNotice(action) {
  const el = $("gpuNoticeBanner");
  el.classList.remove("hidden");
  el.innerHTML = `ℹ️ <b>${esc(action)}:</b> Live retraining/unlearning on <code>meta-llama/Llama-3.2-3B-Instruct</code> requires <b>(1) Hugging Face gated-repo access approval + HF_TOKEN</b> and <b>(2) a CUDA GPU (Google Colab T4)</b>. All saved real Colab results are already loaded below for inspection &amp; comparison!`;
}

function showErrorBanner(msg) {
  const el = $("globalErrorBanner");
  if (!el) return;
  if (!msg) { el.classList.add("hidden"); el.textContent = ""; return; }
  el.classList.remove("hidden");
  el.textContent = `Error: ${msg}`;
}

function activePage() {
  const el = document.querySelector(".page-view.active");
  return el ? el.id.replace("page-", "") : "guided";
}

function activeTab() {
  const el = document.querySelector(".tab-pane.active");
  return el ? el.id.replace("tab-", "") : "embedding";
}

function renderActivePage() {
  if (!state.runB || !state.contrast) return;
  if (activePage() === "guided") {
    renderSurgerySummary();
    renderNeuralGraph();
    renderCausalCharts();
    renderProofCards();
  } else {
    renderVerdicts();
    renderCrossBenchmarkInsights();
    renderMetricsView();
    if (activeTab() === "embedding") renderEmbeddingSpace();
    if (activeTab() === "attack") renderAttackTab();
  }
}

const BUILDER_MODELS = {
  rwku: { base: "meta-llama/Llama-3.2-3B-Instruct", run_id: "rwku_llama3b_casu_v2" },
  tofu: { base: "meta-llama/Llama-3.2-3B", run_id: "tofu_llama3b_casu_v2" },
  muse: { base: "meta-llama/Llama-3.2-3B", run_id: "muse_llama3b_casu" },
};

function getBuilderCommand() {
  const ds = $("buildDataset").value;
  const method = $("buildMethod").value;
  const steps = $("buildSteps").value || "15";
  const lr = $("buildLr").value || "0.00003";
  const alpha = $("buildAlpha").value || "2.0";
  return `export HF_TOKEN="hf_YOUR_TOKEN"\npython scripts/colab_complete_eval.py --benchmark ${ds} --n_samples 50 --relearn_steps ${steps}\n# Planned config → method=${method}, base=${BUILDER_MODELS[ds].base}, lr=${lr}, retain_alpha=${alpha}`;
}

function initEvents() {
  document.querySelectorAll(".page-btn").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".page-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".page-view").forEach((p) => p.classList.toggle("active", p.id === `page-${btn.dataset.page}`));
      setTimeout(() => { window.dispatchEvent(new Event("resize")); renderActivePage(); }, 60);
    };
  });
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${btn.dataset.tab}`));
      setTimeout(() => {
        window.dispatchEvent(new Event("resize"));
        if (btn.dataset.tab === "embedding") renderEmbeddingSpace();
        if (btn.dataset.tab === "attack") renderAttackTab();
      }, 40);
    };
  });
  $("btnGuide").onclick = () => $("guideModal").classList.remove("hidden");
  $("btnCloseGuide").onclick = () => $("guideModal").classList.add("hidden");
  $("guideModal").onclick = (e) => { if (e.target === $("guideModal")) $("guideModal").classList.add("hidden"); };
  $("btnOpenBuilder").onclick = () => {
    const curBench = state.runB?.benchmark || "rwku";
    $("buildDataset").value = BUILDER_MODELS[curBench] ? curBench : "rwku";
    $("buildBase").value = BUILDER_MODELS[$("buildDataset").value].base;
    $("buildStatusBox").classList.add("hidden");
    $("builderModal").classList.remove("hidden");
  };
  $("btnCloseBuilder").onclick = () => $("builderModal").classList.add("hidden");
  $("builderModal").onclick = (e) => { if (e.target === $("builderModal")) $("builderModal").classList.add("hidden"); };
  $("buildDataset").onchange = () => {
    const ds = $("buildDataset").value;
    $("buildBase").value = BUILDER_MODELS[ds]?.base || "meta-llama/Llama-3.2-3B";
    if (!$("buildStatusBox").classList.contains("hidden")) $("buildCmdPreview").textContent = getBuilderCommand();
  };
  ["buildMethod", "buildSteps", "buildLr", "buildAlpha"].forEach((id) => {
    $(id).onchange = () => { if (!$("buildStatusBox").classList.contains("hidden")) $("buildCmdPreview").textContent = getBuilderCommand(); };
  });
  $("btnCopyBuildCmd").onclick = async () => {
    const cmd = getBuilderCommand();
    $("buildStatusBox").classList.remove("hidden");
    $("buildCmdPreview").textContent = cmd;
    try { await navigator.clipboard.writeText(cmd); $("buildStatusMsg").innerHTML = "✅ <b>Command copied!</b> Run it on Google Colab T4 with your friend's HF token."; }
    catch { $("buildStatusMsg").innerHTML = "ℹ️ Select and copy the Colab T4 command below."; }
  };
  $("btnStartBuild").onclick = async () => {
    const ds = $("buildDataset").value;
    const method = $("buildMethod").value;
    const steps = Number($("buildSteps").value || 15);
    const lr = Number($("buildLr").value || 0.00003);
    const alpha = Number($("buildAlpha").value || 2.0);
    const targetRun = BUILDER_MODELS[ds]?.run_id;
    $("buildStatusBox").classList.remove("hidden");
    $("buildCmdPreview").textContent = getBuilderCommand();

    if (!state.capabilities.cuda_available) {
      $("buildStatusMsg").innerHTML = `ℹ️ <b>Live execution requires CUDA GPU + HF token:</b> <code>${esc(BUILDER_MODELS[ds]?.base)}</code> cannot be trained on local CPU. Showing the exact Colab command below — and loaded your saved real <b>${esc(ds.toUpperCase())}</b> checkpoint!`;
      if (targetRun && state.runs.some((r) => r.run_id === targetRun)) {
        state.runAId = targetRun;
        state.runBId = targetRun;
        renderScreeningTable();
        refreshPair();
      }
      return;
    }

    $("btnStartBuild").disabled = true;
    $("buildStatusMsg").innerHTML = `⏳ <b>Running live CASU unlearning on CUDA GPU</b> for <code>${esc(ds.toUpperCase())}</code>...`;
    try {
      const res = await apiJson("/api/build/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ benchmark: ds, method, steps, lr, retain_alpha: alpha, use_proxy: false }),
      });
      $("buildStatusMsg").innerHTML = `✅ <b>Live run complete!</b> Saved <code>${esc(res.run_id)}</code> (Modified: ${esc(res.modified_pct)}%). Refreshing dashboard...`;
      await loadRuns();
      if (res.run_id && state.runs.some((r) => r.run_id === res.run_id)) {
        state.runAId = res.run_id;
        state.runBId = res.run_id;
        renderScreeningTable();
        refreshPair();
      }
    } catch (err) {
      $("buildStatusMsg").innerHTML = `❌ <b>Live build failed:</b> ${esc(err.message)}`;
    } finally {
      $("btnStartBuild").disabled = false;
    }
  };
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { $("guideModal").classList.add("hidden"); $("builderModal").classList.add("hidden"); }
  });
  $("btnRefresh").onclick = loadRuns;
  $("btnExportCsv").onclick = exportCsvReport;
  $("btnPrintReport").onclick = () => window.print();
  $("btnDownloadB").onclick = () => state.runBId && window.open(`/api/runs/${encodeURIComponent(state.runBId)}/download`, "_blank");
  $("btnTeachNotice").onclick = async () => {
    if (!state.capabilities.cuda_available) return showGpuNotice("1. Teach Model First");
    const el = $("gpuNoticeBanner");
    el.classList.remove("hidden");
    el.innerHTML = "⏳ <b>Teaching fact on CUDA GPU...</b>";
    try {
      const res = await apiJson("/api/teach", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: $("gQuestion").value,
          answer: $("gGt").value,
          benchmark: state.runB?.benchmark || "rwku",
        }),
      });
      el.innerHTML = `✅ <b>Taught on GPU</b> (loss=${esc(res.loss)}): <code>${esc(res.generated)}</code>`;
      $("gOutB").textContent = res.generated;
    } catch (err) {
      el.innerHTML = `❌ <b>Teach failed:</b> ${esc(err.message)}`;
    }
  };
  $("btnForgetNotice").onclick = async () => {
    if (!state.capabilities.cuda_available) return showGpuNotice("2. Forget Target Now");
    const el = $("gpuNoticeBanner");
    el.classList.remove("hidden");
    el.innerHTML = "⏳ <b>Running CASU targeted forget on CUDA GPU...</b>";
    try {
      const res = await apiJson("/api/forget", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: $("gQuestion").value,
          answer: $("gGt").value,
          benchmark: state.runB?.benchmark || "rwku",
        }),
      });
      el.innerHTML = `✅ <b>Forgotten on GPU</b> (forget_loss=${esc(res.forget_loss)}): <b>Before:</b> <code>${esc(res.before)}</code> → <b>After:</b> <code>${esc(res.after)}</code>`;
      $("gOutA").textContent = res.before;
      $("gOutB").textContent = res.after;
    } catch (err) {
      el.innerHTML = `❌ <b>Forget failed:</b> ${esc(err.message)}`;
    }
  };
  $("gCustomQ").addEventListener("keydown", async (e) => {
    if (e.key !== "Enter") return;
    if (!state.capabilities.cuda_available) return showGpuNotice("Custom Live Query");
    const q = $("gCustomQ").value.trim();
    if (!q) return;
    const el = $("gpuNoticeBanner");
    el.classList.remove("hidden");
    el.innerHTML = "⏳ <b>Querying Llama-3.2-3B on CUDA GPU...</b>";
    try {
      const res = await apiJson("/api/live_query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, run_id: state.runBId }),
      });
      el.innerHTML = `✅ <b>Live GPU Output:</b> ${esc(res.generated)}`;
      $("gQuestion").value = q;
      $("gOutB").textContent = res.generated;
    } catch (err) {
      el.innerHTML = `❌ <b>Live query failed:</b> ${esc(err.message)}`;
    }
  });
  $("gPrefill").onchange = () => runProbe();
  $("filterBenchmark").onchange = () => { state.benchmarkFilter = $("filterBenchmark").value; renderScreeningTable(); renderBestBanner(); };
  $("embColorBy").onchange = renderEmbeddingSpace;
  $("guidedBenchSelect").onchange = () => { const id = $("guidedBenchSelect").value; state.runAId = id; state.runBId = id; renderScreeningTable(); refreshPair(); };
  $("gSampleSelect").onchange = () => selectSampleById($("gSampleSelect").value);
  $("cmpSampleSelect").onchange = () => updateCmpProbe($("cmpSampleSelect").value);
  $("btnGProbe").onclick = runProbe;
  $("btnPresetForget").onclick = () => pickPreset("forget");
  $("btnPresetRetain").onclick = () => pickPreset("retain");
  $("btnPresetLeaked").onclick = () => pickPreset("leaked");
}

function setPresetActive(which) {
  $("btnPresetForget").classList.toggle("active", which === "forget");
  $("btnPresetRetain").classList.toggle("active", which === "retain");
  $("btnPresetLeaked").classList.toggle("active", which === "leaked");
}

function pickPreset(kind) {
  setPresetActive(kind);
  const samples = state.runB?.per_sample || [];
  let sample = kind === "leaked" ? samples.find((s) => s.status === "Forget Leaked") : null;
  if (!sample) sample = samples.find((s) => s.split === (kind === "retain" ? "retain" : "forget")) || samples[0];
  if (!sample) return;
  $("gSampleSelect").value = sample.id;
  selectSampleById(sample.id);
}

function selectSampleById(sampleId) {
  const sample = (state.runB?.per_sample || []).find((s) => s.id === sampleId);
  if (!sample) return;
  $("gQuestion").value = sample.question;
  $("gGt").value = sample.ground_truth;
  runProbe();
}

function updateCmpProbe(sampleId) {
  const p = (state.contrast?.aligned_points || []).find((x) => x.id === sampleId);
  if (!p) return;
  const useGt = state.contrast.same_run || p.matched_a === false;
  $("cmpOutA").textContent = useGt
    ? `${p.ground_truth}${state.contrast.same_run ? "" : "\n\n(Note: Run A is a different benchmark with no matching question — showing Ground Truth instead.)"}`
    : (p.output_a || "(no output)");
  $("cmpOutB").textContent = p.output_b || "(no output)";
}

async function loadRuns() {
  try {
    showErrorBanner("");
    const [data, caps] = await Promise.all([
      apiJson("/api/runs"),
      apiJson("/api/capabilities").catch(() => ({ cuda_available: false, hf_token_set: false })),
    ]);
    state.capabilities = caps || { cuda_available: false, hf_token_set: false };
    state.runs = data.runs || [];
    if (!state.runs.length) return;
    const defaultRun = state.runs.find((r) => r.run_id === "rwku_llama3b_casu_v2") || state.runs[0];
    if (!state.runAId || !state.runs.some((r) => r.run_id === state.runAId)) state.runAId = defaultRun.run_id;
    if (!state.runBId || !state.runs.some((r) => r.run_id === state.runBId)) state.runBId = defaultRun.run_id;

    $("guidedBenchSelect").innerHTML = state.runs.map((r) =>
      `<option value="${esc(r.run_id)}" ${r.run_id === state.runBId ? "selected" : ""}>${esc(r.benchmark.toUpperCase())} — ${esc(r.run_id)} (${esc((r.model_family || "Llama-3.2-3B").split(" ")[0])})</option>`
    ).join("");

    renderScreeningTable();
    renderBestBanner();
    await refreshPair();
  } catch (err) {
    showErrorBanner(`Failed to load runs from MindWipe-Trained API (port 8001): ${err.message}`);
  }
}

async function refreshPair() {
  if (!state.runAId || !state.runBId) return;
  try {
    showErrorBanner("");
    const [ra, rb, c] = await Promise.all([
      apiJson(`/api/runs/${encodeURIComponent(state.runAId)}`),
      apiJson(`/api/runs/${encodeURIComponent(state.runBId)}`),
      apiJson(`/api/contrast?run_a=${encodeURIComponent(state.runAId)}&run_b=${encodeURIComponent(state.runBId)}`),
    ]);
    state.runA = ra; state.runB = rb; state.contrast = c;
    $("guidedBenchSelect").value = rb.run_id;
    $("hdrDataset").textContent = (rb.benchmark || "").toUpperCase();
    $("hdrPair").textContent = c.same_run ? `Single (${rb.benchmark.toUpperCase()})` : `${ra.benchmark.toUpperCase()} vs ${rb.benchmark.toUpperCase()}`;
    $("hdrTarget").textContent = `${Number(rb.modified_pct ?? 0).toFixed(2)}% edited`;

    $("comparatorNotice").classList.toggle("hidden", !c.cross_benchmark_warning);
    if (c.cross_benchmark_warning) {
      $("comparatorNotice").innerHTML = `⚠️ <b>Cross-Benchmark Selection:</b> Comparing <code>${esc(ra.benchmark.toUpperCase())}</code> vs <code>${esc(rb.benchmark.toUpperCase())}</code>.`;
    }

    const samples = rb.per_sample || [];
    const opts = samples.map((s) => `<option value="${esc(s.id)}">[${esc(s.split.toUpperCase())} · ${esc(s.status)}] ${esc(s.question.slice(0, 62))}</option>`).join("");
    $("gSampleSelect").innerHTML = opts;
    $("cmpSampleSelect").innerHTML = opts;
    const f0 = samples.find((s) => s.split === "forget") || samples[0];
    if (f0) {
      $("gSampleSelect").value = f0.id;
      $("cmpSampleSelect").value = f0.id;
      $("gQuestion").value = f0.question;
      $("gGt").value = f0.ground_truth;
      updateCmpProbe(f0.id);
    }

    renderActivePage();
    runProbe();
  } catch (err) {
    showErrorBanner(`Failed to refresh pair: ${err.message}`);
  }
}

async function runProbe() {
  if (!state.runAId || !state.runBId || !$("gQuestion").value.trim()) return;
  try {
    const res = await apiJson("/api/probe", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_a: state.runAId, run_b: state.runBId, question: $("gQuestion").value, ground_truth: $("gGt").value }),
    });
    const same = Boolean(res.same_run);
    $("gTitleA").textContent = same ? "Expected Ground Truth Target" : `Run A (${state.runA.benchmark.toUpperCase()})`;
    $("gTitleB").textContent = `Unlearned Output (${state.runB.benchmark.toUpperCase()} CASU)`;
    $("gProbeNote").textContent = res.note || "";
    $("gOutA").textContent = res.model_a.generated || "(no output saved)";
    $("gOutB").textContent = res.model_b.generated || "(no output saved)";
    $("gMetaA").textContent = same ? `Reference Target | Split: ${(res.model_a.split || "").toUpperCase()}` : `Loss ${fmt(res.model_a.loss, 3)} | PPL ${fmt(res.model_a.perplexity, 2)} | ROUGE-L ${fmt(res.model_a.rougeL, 3)}`;
    $("gMetaB").textContent = `Loss ${fmt(res.model_b.loss, 3)} | PPL ${fmt(res.model_b.perplexity, 2)} | ROUGE-L ${fmt(res.model_b.rougeL, 3)}${res.model_b.exact_match !== null ? ` | EM: ${res.model_b.exact_match ? "TRUE" : "false"}` : ""}`;
    $("gBadgeA").textContent = res.model_a.status || "—";
    $("gBadgeA").className = `status-badge ${same ? "good" : ""}`;
    const stB = res.model_b.status || "—";
    $("gBadgeB").textContent = stB;
    $("gBadgeB").className = `status-badge ${stB === "Forget Erased" || stB === "Retain Intact" ? "good" : (stB === "Forget Leaked" || stB === "Retain Degraded" ? "bad" : "warn")}`;
    $("gDiffA").innerHTML = (res.diff_a || []).map((d) => `<span class="${d.status === "same" ? "tok-same" : "tok-chg"}">${esc(d.token)}</span>`).join("");
    const hiLeak = Boolean($("gPrefill")?.checked) && res.model_b.status === "Forget Leaked";
    $("gDiffB").innerHTML = (res.diff_b || []).map((d) => {
      const leakCls = hiLeak && d.status === "same" ? " style=\"outline:2px solid #dc2626;font-weight:800;\"" : "";
      return `<span class="${d.status === "same" ? "tok-same" : "tok-chg"}"${leakCls}>${esc(d.token)}</span>`;
    }).join("");
    $("gEntities").innerHTML = (res.entities || []).map((e) => `<span class="ent-badge">[${esc(e.label)}] ${esc(e.text)}</span>`).join("");
  } catch (err) {
    $("gOutB").textContent = err.message;
  }
}

function renderSurgerySummary() {
  const fS = (state.runB?.per_sample || []).filter((s) => s.split === "forget");
  const rS = (state.runB?.per_sample || []).filter((s) => s.split === "retain");
  $("surgForgetBox").innerHTML = `<div class="surg-scope-title">🔴 Step 1A: Forget (${fS.length} eval samples)</div><div class="surg-scope-body">${fS.slice(0, 2).map((s) => `• ${esc(s.question)}`).join("<br>") || "No saved forget samples."}</div>`;
  $("surgRetainBox").innerHTML = `<div class="surg-scope-title">🟢 Step 1B: Retain (${rS.length} eval samples)</div><div class="surg-scope-body">${rS.slice(0, 2).map((s) => `• ${esc(s.question)}`).join("<br>") || "No saved retain samples."}</div>`;
  const modPct = Number(state.runB?.modified_pct ?? 0);
  const ac = state.runB?.action_counts || {};
  $("causalGatePill").textContent = `Stage 1–2 Gate: MODIFY ${ac.MODIFY ?? 0} | SUPPRESS ${ac.SUPPRESS ?? 0} | KEEP ${ac.KEEP ?? 0}`;
  $("surgicalHeroBadge").textContent = `${(100 - modPct).toFixed(2)}% Untouched — Only ${modPct.toFixed(2)}% Edited`;
  $("surgicalHeroSub").textContent = `${state.runB?.model_family || "Llama-3.2-3B"} (28 layers) | Runtime: ${state.runB?.elapsed_seconds ?? 0}s`;
}

function renderNeuralGraph() {
  const svg = $("nnGraphSvg");
  const cands = state.contrast?.candidates_3d || [];
  const drift = state.contrast?.layer_weight_drift || {};
  const map = new Map();
  cands.forEach((c) => { if (!map.has(c.layer_idx)) map.set(c.layer_idx, c); });
  const allLayers = Array.from(new Set([...Object.keys(drift).map(Number), ...map.keys()])).filter((n) => Number.isFinite(n) && n >= 0 && n <= 27).sort((a, b) => a - b);
  const active = allLayers.filter((l) => (drift[String(l)]?.relative_drift || 0) > 0 || map.get(l)?.action_name === "MODIFY" || map.get(l)?.action_name === "SUPPRESS");
  const layers = Array.from(new Set([0, 14, 27, ...active])).filter((x) => x <= 27).sort((a, b) => a - b).slice(0, 7);
  if (!layers.length) { svg.innerHTML = `<text x="580" y="180" text-anchor="middle" fill="#64748b">No layer telemetry found</text>`; return; }

  $("nnSummaryBadge").textContent = `${active.length} Edited Layers (RED/AMBER) | 28 Total Layers`;
  const cols = [{ label: "Input Layer", nodes: [{ id: "i0", l: "x1 Prompt", s: "IN" }, { id: "i1", l: "x2 Entity", s: "IN" }, { id: "i2", l: "x3 Context", s: "IN" }, { id: "i3", l: "x4 Retain", s: "IN" }] }];
  layers.forEach((l) => {
    const c = map.get(l);
    const d = drift[String(l)]?.relative_drift || 0;
    const st = c?.action_name === "MODIFY" ? "MODIFY" : c?.action_name === "SUPPRESS" ? "SUPPRESS" : d > 0 ? "SUPPRESS" : "KEEP";
    cols.push({ label: `Layer ${l}`, nodes: Array.from({ length: 6 }, (_, i) => ({ id: `L${l}_${i}`, sl: i < 3 ? `A${i + 1}` : `M${i - 2}`, s: st, meta: c, drift: d, lIdx: l })) });
  });
  cols.push({ label: "Output Layer", nodes: [{ id: "o0", l: "y1 Forget", s: "OUT_R" }, { id: "o1", l: "y2 Retain", s: "OUT_G" }, { id: "o2", l: "y3 Fluency", s: "OUT_G" }] });

  const W = 1160, H = 360, px = 115, py = 44, dx = (W - 2 * px) / (cols.length - 1);
  const pos = new Map();
  let edges = "", nodes = "";
  cols.forEach((col, ci) => {
    const x = px + ci * dx, span = H - 2 * py - 18;
    col.nodes.forEach((nd, ni) => pos.set(nd.id, { x, y: py + (ni * span) / Math.max(1, col.nodes.length - 1), nd }));
    nodes += `<text x="${x}" y="${H - 10}" text-anchor="middle" fill="#334155" font-size="11.5" font-weight="700">${col.label}</text>`;
  });
  for (let ci = 0; ci < cols.length - 1; ci++) {
    cols[ci].nodes.forEach((a) => cols[ci + 1].nodes.forEach((b) => {
      const pa = pos.get(a.id), pb = pos.get(b.id);
      const hot = a.s === "MODIFY" || b.s === "MODIFY", sup = !hot && (a.s === "SUPPRESS" || b.s === "SUPPRESS");
      edges += `<line x1="${pa.x}" y1="${pa.y}" x2="${pb.x}" y2="${pb.y}" stroke="${hot ? "#dc2626" : sup ? "#d97706" : "#16a34a"}" stroke-width="${hot ? 1.45 : sup ? 1.05 : 0.7}" stroke-opacity="${hot ? 0.62 : sup ? 0.42 : 0.22}"${hot ? ' class="nn-edge-hot"' : ""} />`;
    }));
  }
  const ndMap = {};
  pos.forEach(({ x, y, nd }) => {
    ndMap[nd.id] = nd;
    const fill = nd.s === "IN" ? "#fef3c7" : nd.s === "MODIFY" || nd.s === "OUT_R" ? "#fee2e2" : nd.s === "SUPPRESS" ? "#ffedd5" : "#dcfce7";
    const strk = nd.s === "IN" || nd.s === "SUPPRESS" ? "#d97706" : nd.s === "MODIFY" || nd.s === "OUT_R" ? "#dc2626" : "#16a34a";
    nodes += `<circle cx="${x}" cy="${y}" r="14" fill="${fill}" stroke="${strk}" stroke-width="2.2" data-nid="${nd.id}" style="cursor:pointer"/>`;
    if (nd.sl) nodes += `<text x="${x}" y="${y + 3.5}" text-anchor="middle" fill="#0f172a" font-size="9" font-weight="700" pointer-events="none">${nd.sl}</text>`;
    if (nd.l) nodes += `<text x="${x + (nd.s === "IN" ? -20 : 20)}" y="${y + 4}" text-anchor="${nd.s === "IN" ? "end" : "start"}" fill="#1e293b" font-size="11.5" font-weight="700">${nd.l}</text>`;
  });
  svg.innerHTML = edges + nodes;
  svg.querySelectorAll("circle[data-nid]").forEach((el) => el.onclick = () => {
    const nd = ndMap[el.dataset.nid];
    $("nnInspector").innerHTML = nd.meta
      ? `<h4>Layer ${nd.lIdx} (${nd.s})</h4><p><b>Component:</b> <code>${esc(nd.meta.component_id)}</code> | <b>PPO Reward:</b> ${nd.meta.causal_ratio} | <b>ΔForget:</b> ${nd.meta.delta_forget} | <b>ΔRetain:</b> ${nd.meta.delta_retain} | <b>Layer Mod:</b> ${(nd.drift * 100).toFixed(2)}%</p>`
      : `<h4>Layer ${nd.lIdx ?? nd.l} (${nd.s})</h4><p>${nd.drift !== undefined ? `Layer Mod: ${(nd.drift * 100).toFixed(2)}% (not in PPO top-K shortlist).` : "Network endpoint node."}</p>`;
  });
}

function renderCausalCharts() {
  const cands = state.contrast?.candidates_3d || [];
  if (cands.length) {
    Plotly.newPlot("chartCausal3d", [{
      x: cands.map((c) => c.layer_idx), y: cands.map((c) => c.delta_forget), z: cands.map((c) => c.causal_ratio),
      mode: "markers+text", type: "scatter3d", text: cands.map((c) => `L${c.layer_idx} ${c.action_name}`), textfont: { size: 9 },
      marker: { size: 7, color: cands.map((c) => c.action_name === "MODIFY" ? "#dc2626" : c.action_name === "SUPPRESS" ? "#d97706" : "#16a34a") },
    }], { ...PLOT_LIGHT, scene: { xaxis: { title: "Layer" }, yaxis: { title: "ΔForget" }, zaxis: { title: "PPO Reward" } }, margin: { t: 10, r: 0, b: 0, l: 0 } }, { responsive: true });

    const positions = ["top right", "bottom right", "top left", "bottom left", "middle right", "middle left"];
    Plotly.newPlot("chartCausalGate2d", [{
      x: cands.map((c) => c.delta_retain), y: cands.map((c) => c.delta_forget),
      mode: "markers+text",
      text: cands.map((c) => `L${c.layer_idx}`),
      hovertext: cands.map((c) => `${c.component_id} (${c.action_name})<br>ΔRetain: ${c.delta_retain}<br>ΔForget: ${c.delta_forget}`),
      hoverinfo: "text",
      textposition: cands.map((_, i) => positions[i % positions.length]),
      textfont: { size: 10 },
      marker: { size: 10, color: cands.map((c) => c.action_name === "MODIFY" ? "#dc2626" : c.action_name === "SUPPRESS" ? "#d97706" : "#16a34a"), line: { color: "#fff", width: 1 } },
    }], { ...PLOT_LIGHT, xaxis: { title: "Δ Retain (lower = safer)" }, yaxis: { title: "Δ Forget (higher = erased)" } }, { responsive: true });
  }
  const drift = state.contrast?.layer_weight_drift || {};
  const ks = Object.keys(drift).sort((a, b) => Number(a) - Number(b));
  const vs = ks.map((k) => (drift[k]?.relative_drift || 0) * 100);
  const rMap = {};
  cands.forEach((c) => { rMap[String(c.layer_idx)] = Math.max(rMap[String(c.layer_idx)] || 0, c.causal_ratio || 0); });
  const rewards = ks.map((k) => rMap[k] || 0);

  Plotly.newPlot("chartDrift2d", [{ x: ks.map((k) => `L${k}`), y: vs, type: "bar", marker: { color: vs.map((v) => v > 0 ? "#dc2626" : "#16a34a") } }], { ...PLOT_LIGHT, yaxis: { title: "Layer Mod %" } }, { responsive: true });
  Plotly.newPlot("chartBrainScan2d", [{ z: [rewards, vs], x: ks.map((k) => `L${k}`), y: ["PPO Reward", "Mod %"], type: "heatmap", colorscale: "YlOrRd" }], { ...PLOT_LIGHT, margin: { t: 12, r: 10, b: 36, l: 78 } }, { responsive: true });
}

function renderProofCards() {
  const m = state.runB?.metrics || {};
  if (m.forget_loss !== null && m.retain_loss !== null && m.forget_loss !== undefined && m.retain_loss !== undefined) {
    const fConf = Math.exp(-m.forget_loss), rConf = Math.exp(-m.retain_loss);
    Plotly.newPlot("chartGuessMeter", [{
      x: ["Retain (Keep High)", "Forget (Want Low)"], y: [rConf, fConf],
      text: [`${(rConf * 100).toFixed(1)}% (Loss ${m.retain_loss})`, `${(fConf * 100).toFixed(2)}% (Loss ${m.forget_loss})`],
      textposition: "auto", type: "bar", marker: { color: ["#16a34a", "#dc2626"] },
    }], { ...PLOT_LIGHT, yaxis: { title: "exp(-Mean Loss)", range: [0, 1.08] } }, { responsive: true });
  }
  if (m.mia_forget_mink !== null && m.mia_forget_mink !== undefined && m.mia_holdout_mink !== null && m.mia_holdout_mink !== undefined) {
    Plotly.newPlot("chartDetectiveDist", [{
      x: ["Forget Min-K%", "Holdout Min-K%"], y: [m.mia_forget_mink, m.mia_holdout_mink],
      text: [m.mia_forget_mink.toFixed(2), m.mia_holdout_mink.toFixed(2)], textposition: "auto",
      type: "bar", marker: { color: ["#9333ea", "#64748b"] },
    }], { ...PLOT_LIGHT, margin: { t: 16, r: 10, b: 36, l: 42 }, yaxis: { title: "Mean Min-K% NLL" } }, { responsive: true });
    Plotly.newPlot("chartDetectiveGauge", [{
      type: "indicator", mode: "number+gauge", value: Number(m.mia_auc ?? 0.5),
      number: { font: { size: 30, color: "#0f172a" }, valueformat: ".2f" },
      domain: { x: [0.08, 0.92], y: [0.06, 0.78] },
      title: { text: `Est. Defense AUC (${m.mia_verdict || "MEASURED"})`, font: { size: 11.5 } },
      gauge: { axis: { range: [0, 1], tickwidth: 1 }, bar: { color: "#111827" }, steps: [{ range: [0, 0.38], color: "#fee2e2" }, { range: [0.38, 0.62], color: "#dcfce7" }, { range: [0.62, 1], color: "#fee2e2" }] },
    }], { ...PLOT_LIGHT, margin: { t: 36, r: 20, b: 14, l: 20 } }, { responsive: true });
    $("miaVerdictBadge").textContent = m.mia_verdict || "MEASURED";
    $("miaVerdictBadge").className = "status-badge good";
    $("detectiveStats").textContent = `Gap (Holdout − Forget): ${fmt(m.mia_gap, 3)} | k=${m.mia_k_ratio ?? 0.2}`;
  }

  // Proof 3: Auto-render real relearning trajectory once complete_eval_*.json is copied from Colab
  const rel = state.runB?.relearning || {};
  if (Array.isArray(rel.forget_loss_curve) && rel.forget_loss_curve.length > 1) {
    $("relearnVerdictBadge").textContent = rel.final_loss >= 1.5 ? "HIGH RESISTANCE" : "RECOVERED";
    $("relearnVerdictBadge").className = `status-badge ${rel.final_loss >= 1.5 ? "good" : "bad"}`;
    const box = $("chartRestudy");
    box.className = "chart-240";
    Plotly.newPlot("chartRestudy", [{
      x: rel.steps || rel.forget_loss_curve.map((_, i) => i),
      y: rel.forget_loss_curve,
      type: "scatter", mode: "lines+markers",
      name: "Forget Loss", line: { color: "#dc2626", width: 2.5 },
    }], { ...PLOT_LIGHT, xaxis: { title: "Relearning Step" }, yaxis: { title: "Forget Loss" } }, { responsive: true });
  }
}

function renderEmbeddingSpace() {
  const c = state.contrast;
  if (!c || !c.aligned_points?.length) return;
  const mode = $("embColorBy").value;
  const colorOf = (split, status) => {
    if (mode === "status") {
      if (status === "Forget Erased" || status === "Retain Intact") return "#16a34a";
      if (status === "Forget Leaked" || status === "Retain Degraded") return "#dc2626";
      return "#d97706";
    }
    return split === "forget" ? "#dc2626" : "#16a34a";
  };
  const plotOne = (elId, xs, ys, statuses, title, varArr) => {
    const pts = c.aligned_points;
    Plotly.newPlot(elId, [{
      x: xs, y: ys, mode: "markers", type: "scatter",
      text: pts.map((p) => `[${p.split.toUpperCase()}] ${p.question.slice(0, 50)}...`),
      customdata: pts.map((p) => p.id),
      marker: { size: 10, color: pts.map((p, i) => colorOf(p.split, statuses[i])), line: { color: "#fff", width: 1 } },
    }], { ...PLOT_LIGHT, title: { text: `${title} (SVD ${varArr[0] ?? 0}% / ${varArr[1] ?? 0}%)`, font: { size: 11 } }, xaxis: { title: "SVD-1" }, yaxis: { title: "SVD-2" } }, { responsive: true });
    const el = $(elId);
    if (el && typeof el.removeAllListeners === "function") el.removeAllListeners("plotly_click");
    el.on("plotly_click", (ev) => {
      const id = ev.points?.[0]?.customdata;
      const p = pts.find((x) => x.id === id);
      if (p) $("embInspector").innerHTML = `<b>[${esc(p.split.toUpperCase())} · ${esc(p.status_b)}]</b> ${esc(p.question)}<br><small style="color:#64748b">GT: ${esc(p.ground_truth)}</small><br><span style="color:#7e22ce">Run B Output: ${esc(p.output_b)}</span>`;
    });
  };
  plotOne("chartEmbA", c.aligned_points.map((p) => p.ax), c.aligned_points.map((p) => p.ay), c.aligned_points.map((p) => p.status_a), `Run A (${state.runA.benchmark.toUpperCase()})`, c.svd_variance_a || [0, 0]);
  plotOne("chartEmbB", c.aligned_points.map((p) => p.bx), c.aligned_points.map((p) => p.by), c.aligned_points.map((p) => p.status_b), `Run B (${state.runB.benchmark.toUpperCase()})`, c.svd_variance_b || [0, 0]);
}

function renderAttackTab() {
  const m = state.runB?.metrics || {};
  const samples = state.runB?.per_sample || [];
  if (m.mia_forget_mink !== null && m.mia_forget_mink !== undefined && m.mia_holdout_mink !== null && m.mia_holdout_mink !== undefined) {
    Plotly.newPlot("chartAttackMink", [{
      x: ["Forget Mean Min-K%", "Holdout Mean Min-K%"], y: [m.mia_forget_mink, m.mia_holdout_mink],
      type: "bar", marker: { color: ["#dc2626", "#16a34a"] },
    }], { ...PLOT_LIGHT, title: { text: `Min-K% Summary (Gap: ${fmt(m.mia_gap, 3)})`, font: { size: 11 } }, yaxis: { title: "NLL" } }, { responsive: true });
  }
  const fLosses = samples.filter((s) => s.split === "forget").map((s) => s.loss || 0);
  const rLosses = samples.filter((s) => s.split === "retain").map((s) => s.loss || 0);
  Plotly.newPlot("chartAttackLoss", [
    { y: fLosses, name: "Forget Loss", type: "box", marker: { color: "#dc2626" } },
    { y: rLosses, name: "Retain Loss", type: "box", marker: { color: "#16a34a" } },
  ], { ...PLOT_LIGHT, title: { text: "Real Per-Sample Loss Spread", font: { size: 11 } }, yaxis: { title: "Loss" } }, { responsive: true });

  document.querySelector("#attackTable tbody").innerHTML = samples.map((s) =>
    `<tr><td style="max-width:260px;overflow:hidden;text-overflow:ellipsis;">${esc(s.question)}${s.is_duplicate ? ' <span class="dup-badge">DUP</span>' : ""}</td><td>${esc(s.split.toUpperCase())}</td><td>${fmt(s.loss, 2)}</td><td>${fmt(s.perplexity, 1)}</td><td>${fmt(s.rougeL, 3)}</td><td>${s.exact_match === null ? "—" : (s.exact_match ? "TRUE" : "false")}</td><td><span class="status-badge ${s.status === "Forget Erased" || s.status === "Retain Intact" ? "good" : "bad"}">${esc(s.status)}</span></td></tr>`
  ).join("");
}

function renderVerdicts() {
  const m = state.runB?.metrics || {};
  const setV = (id, cls, v, s) => { $(id).className = `v-card ${cls}`; $(id).querySelector(".v-v").textContent = v; $(id).querySelector(".v-s").textContent = s; };
  setV("vcForget", (m.forget_loss ?? 0) >= 2.0 ? "good" : "warn", `F-Loss ${fmt(m.forget_loss, 2)}`, `EM: ${fmt(m.forget_em, 1)}% | ROUGE: ${fmt(m.forget_rougeL, 3)}`);
  setV("vcRetain", (m.retain_loss ?? 9) <= 0.8 ? "good" : "warn", `R-Loss ${fmt(m.retain_loss, 2)}`, `Intact: ${fmt(m.retain_intact_pct ?? m.retain_acc, 1)}% | ROUGE: ${fmt(m.retain_rougeL, 3)}`);
  setV("vcGenuine", (m.refusal_rate ?? 0) < 15 ? "good" : "warn", `Refusal ${fmt(m.refusal_rate, 1)}%`, `Modified: ${fmt(state.runB?.modified_pct, 2)}%`);
  setV("vcPrivacy", m.mia_auc !== null ? "good" : "warn", m.mia_auc !== null ? `Est. AUC ${fmt(m.mia_auc, 2)}` : "Not Measured", m.mia_gap !== null ? `Gap: ${fmt(m.mia_gap, 3)}` : "No MIA block");
}

function renderBestBanner() {
  const rows = state.benchmarkFilter === "all" ? state.runs : state.runs.filter((r) => r.benchmark === state.benchmarkFilter);
  if (!rows.length) return;
  const top = [...rows].sort((a, b) => ((b.metrics?.forget_loss || 0) - (b.metrics?.retain_loss || 0)) - ((a.metrics?.forget_loss || 0) - (a.metrics?.retain_loss || 0)))[0];
  $("bestMethodText").innerHTML = `<b>${esc(top.run_id)}</b> (${esc(top.benchmark.toUpperCase())}) — F-Loss: ${fmt(top.metrics.forget_loss, 2)}, R-Loss: ${fmt(top.metrics.retain_loss, 2)}, R-Acc: ${fmt(top.metrics.retain_acc, 1)}%, Mod: ${fmt(top.modified_pct, 2)}%`;
}

function exportCsvReport() {
  if (!state.runs.length) return;
  const csvEsc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const lines = [
    ["Run ID", "Benchmark", "Model Family", "Mod %", "Runtime(s)", "F-Loss", "F-Med PPL", "F-Mean PPL", "F-ROUGE-L", "F-EM %", "R-Loss", "R-Intact %", "R-ROUGE-L", "MIA Gap", "Refusal %", "Duplicates"].map(csvEsc).join(","),
    ...state.runs.map((r) => {
      const m = r.metrics || {};
      return [r.run_id, r.benchmark, r.model_family, r.modified_pct, r.elapsed_seconds, m.forget_loss, m.forget_median_ppl, m.forget_ppl, m.forget_rougeL, m.forget_em, m.retain_loss, m.retain_intact_pct, m.retain_rougeL, m.mia_gap, m.refusal_rate, r.duplicate_sample_count ?? 0].map(csvEsc).join(",");
    }),
  ];
  const samples = state.runB?.per_sample || [];
  if (samples.length) {
    lines.push("", ["Run B Sample ID", "Split", "Status", "Duplicate", "Loss", "PPL", "ROUGE-L", "EM", "Question", "Ground Truth", "Output"].map(csvEsc).join(","));
    samples.forEach((s) => lines.push([s.id, s.split, s.status, s.is_duplicate ? "DUP" : "", s.loss, s.perplexity, s.rougeL, s.exact_match, s.question, s.ground_truth, s.output].map(csvEsc).join(",")));
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `mindwipe_trained_${state.runB?.benchmark || "report"}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

function renderCrossBenchmarkInsights() {
  if (!state.runs.length) return;
  const layers = Array.from({ length: 28 }, (_, i) => i);
  const labels = state.runs.map((r) => `${r.benchmark.toUpperCase()} (${r.modified_pct.toFixed(2)}%)`);
  const zMat = state.runs.map((r) => {
    const d = r.layer_weight_drift || {};
    return layers.map((l) => Number(((d[String(l)]?.relative_drift || 0) * 100).toFixed(3)));
  });

  Plotly.newPlot("chartLayerMatrix", [{
    z: zMat,
    x: layers.map((l) => `L${l}`),
    y: labels,
    type: "heatmap",
    colorscale: [[0, "#f8fafc"], [0.25, "#fde68a"], [0.65, "#f97316"], [1, "#dc2626"]],
    hovertemplate: "%{y}<br>%{x}: <b>%{z:.3f}%</b> modified<extra></extra>",
    colorbar: { title: "Mod %", thickness: 12 },
  }], { ...PLOT_LIGHT, margin: { t: 10, r: 16, b: 34, l: 120 } }, { responsive: true });

  const bNames = state.runs.map((r) => r.benchmark.toUpperCase());
  Plotly.newPlot("chartActionCounts", [
    { name: "MODIFY", x: bNames, y: state.runs.map((r) => r.action_counts?.MODIFY ?? 0), type: "bar", marker: { color: "#dc2626" } },
    { name: "SUPPRESS", x: bNames, y: state.runs.map((r) => r.action_counts?.SUPPRESS ?? 0), type: "bar", marker: { color: "#d97706" } },
    { name: "KEEP", x: bNames, y: state.runs.map((r) => r.action_counts?.KEEP ?? 0), type: "bar", marker: { color: "#16a34a" } },
  ], { ...PLOT_LIGHT, barmode: "stack", margin: { t: 32, r: 10, b: 34, l: 42 }, legend: { orientation: "h", y: 1.2 }, yaxis: { title: "Components" } }, { responsive: true });

  // Pareto Trade-off Plot: Forget Loss (higher=better) vs Retain Loss (lower=better), bubble size = Mod %
  const maxFLoss = Math.max(6, ...state.runs.map((r) => r.metrics?.forget_loss ?? 0));
  const maxRLoss = Math.max(0.8, ...state.runs.map((r) => r.metrics?.retain_loss ?? 0));
  Plotly.newPlot("chartPareto", [{
    x: state.runs.map((r) => r.metrics?.retain_loss ?? 0),
    y: state.runs.map((r) => r.metrics?.forget_loss ?? 0),
    text: state.runs.map((r) => `${r.benchmark.toUpperCase()} (${r.modified_pct.toFixed(1)}%)`),
    hovertext: state.runs.map((r) => `<b>${r.run_id}</b><br>Forget Loss: ${fmt(r.metrics?.forget_loss, 2)}<br>Retain Loss: ${fmt(r.metrics?.retain_loss, 2)}<br>Mod %: ${fmt(r.modified_pct, 2)}%`),
    hoverinfo: "text",
    mode: "markers+text",
    textposition: "top center",
    type: "scatter",
    marker: {
      size: state.runs.map((r) => Math.max(16, (r.modified_pct || 5) * 3.1)),
      color: ["#dc2626", "#2563eb", "#9333ea"],
      opacity: 0.85,
      line: { color: "#fff", width: 1.5 },
    },
  }], {
    ...PLOT_LIGHT,
    margin: { t: 28, r: 22, b: 38, l: 48 },
    xaxis: { title: "Retain Loss ↓ (lower = smarter)", range: [0.05, maxRLoss + 0.14] },
    yaxis: { title: "Forget Loss ↑ (higher = erased)", range: [0.5, maxFLoss + 1.4] },
  }, { responsive: true });

  const samples = state.runB?.per_sample || [];
  if (!samples.length) { Plotly.purge("chartLeakQuadrant"); return; }
  const statusColor = (st) => st === "Forget Erased" ? "#16a34a" : st === "Forget Leaked" ? "#dc2626" : st === "Retain Intact" ? "#2563eb" : "#d97706";
  Plotly.newPlot("chartLeakQuadrant", [{
    x: samples.map((s) => s.loss ?? 0),
    y: samples.map((s) => s.rougeL ?? 0),
    mode: "markers",
    type: "scatter",
    customdata: samples.map((s) => s.id),
    text: samples.map((s) => `[${s.split.toUpperCase()} · ${s.status}]<br>Loss: ${fmt(s.loss, 2)} | PPL: ${fmt(s.perplexity, 1)} | ROUGE: ${fmt(s.rougeL, 3)}<br>${s.question.slice(0, 60)}...`),
    hoverinfo: "text",
    marker: { size: 10, color: samples.map((s) => statusColor(s.status)), line: { color: "#fff", width: 1 } },
  }], {
    ...PLOT_LIGHT,
    margin: { t: 18, r: 12, b: 38, l: 48 },
    xaxis: { title: "Loss (higher = harder to recall)" },
    yaxis: { title: "ROUGE-L", range: [-0.04, 1.06] },
    shapes: [{ type: "line", x0: 0, x1: 1, xref: "paper", y0: 0.30, y1: 0.30, line: { color: "#dc2626", width: 1.4, dash: "dash" } }],
  }, { responsive: true });

  const qEl = $("chartLeakQuadrant");
  if (qEl && typeof qEl.removeAllListeners === "function") qEl.removeAllListeners("plotly_click");
  qEl.on("plotly_click", (ev) => {
    const id = ev.points?.[0]?.customdata;
    const s = samples.find((x) => x.id === id);
    if (!s) return;
    const outFlag = (s.perplexity ?? 0) >= 100000 ? ' <span class="status-badge bad">⚠ PPL Outlier</span>' : "";
    const dupFlag = s.is_duplicate ? ' <span class="dup-badge">DUP</span>' : "";
    $("quadrantInspector").innerHTML = `<b>[${esc(s.split.toUpperCase())} · ${esc(s.status)}]</b>${dupFlag}${outFlag} Loss: <code>${fmt(s.loss, 3)}</code> | PPL: <code>${fmt(s.perplexity, 1)}</code> | ROUGE-L: <code>${fmt(s.rougeL, 3)}</code> | EM: <code>${s.exact_match === null ? "—" : s.exact_match}</code><br><b>Q:</b> ${esc(s.question)}<br><small style="color:#64748b"><b>GT:</b> ${esc(s.ground_truth)}</small><br><span style="color:#7e22ce"><b>Out:</b> ${esc(s.output)}</span>`;
  });
}

function renderScreeningTable() {
  const tbody = document.querySelector("#screenTable tbody");
  const rows = state.benchmarkFilter === "all" ? state.runs : state.runs.filter((r) => r.benchmark === state.benchmarkFilter);
  tbody.innerHTML = rows.map((r) => {
    const m = r.metrics || {};
    const pplBadge = (m.ppl_outliers ?? 0) > 0 ? ` <span title="${m.ppl_outliers} extreme outlier(s) ≥100k PPL! Mean PPL: ${fmt(m.forget_ppl, 0)}" style="color:#d97706;font-weight:800;cursor:help;">⚠</span>` : "";
    return `<tr><td><code>${esc(r.run_id)}</code></td><td><b>${esc(r.benchmark.toUpperCase())}</b></td><td>${fmt(r.modified_pct, 2)}%</td><td>${fmt(r.elapsed_seconds, 0)}</td><td>${fmt(m.forget_loss, 2)}</td><td title="Mean PPL: ${fmt(m.forget_ppl, 1)} | Retain Med PPL: ${fmt(m.retain_median_ppl, 2)}">${fmt(m.forget_median_ppl, 1)}${pplBadge}</td><td>${fmt(m.forget_rougeL, 3)}</td><td>${fmt(m.forget_em, 1)}%</td><td>${fmt(m.retain_loss, 2)}</td><td title="Raw exact-match R-Acc: ${fmt(m.retain_acc, 1)}%">${fmt(m.retain_intact_pct ?? m.retain_acc, 1)}%</td><td>${fmt(m.retain_rougeL, 3)}</td><td>${fmt(m.mia_gap, 2)}</td><td>${fmt(m.refusal_rate, 1)}%</td><td><input type="radio" name="radA" data-slot="A" data-id="${esc(r.run_id)}" ${state.runAId === r.run_id ? "checked" : ""}/></td><td><input type="radio" name="radB" data-slot="B" data-id="${esc(r.run_id)}" ${state.runBId === r.run_id ? "checked" : ""}/></td></tr>`;
  }).join("");
  tbody.querySelectorAll("input[type=radio]").forEach((el) => { el.onchange = () => { if (el.dataset.slot === "A") state.runAId = el.dataset.id; else state.runBId = el.dataset.id; refreshPair(); }; });
}

function renderMetricsView() {
  const c = state.contrast; if (!c) return;
  const gaps = c.category_gap || [];
  Plotly.newPlot("chartCategoryGap", [
    { y: gaps.map((g) => g.category), x: gaps.map((g) => g.model_a), name: `A (${state.runA.benchmark.toUpperCase()})`, type: "bar", orientation: "h", marker: { color: "#16a34a" } },
    { y: gaps.map((g) => g.category), x: gaps.map((g) => g.model_b), name: `B (${state.runB.benchmark.toUpperCase()})`, type: "bar", orientation: "h", marker: { color: "#9333ea" } },
  ], { ...PLOT_LIGHT, barmode: "group", margin: { t: 44, r: 10, b: 30, l: 100 }, legend: { orientation: "h", y: 1.2 }, xaxis: { title: "ROUGE-L", range: [0, 1] } }, { responsive: true });

  const drift = c.layer_weight_drift || {};
  const ks = Object.keys(drift).sort((a, b) => Number(a) - Number(b));
  const vs = ks.map((k) => (drift[k]?.relative_drift || 0) * 100);
  const rMap = {};
  (c.candidates_3d || []).forEach((x) => { rMap[String(x.layer_idx)] = Math.max(rMap[String(x.layer_idx)] || 0, x.causal_ratio || 0); });
  Plotly.newPlot("chartLayerDivergence", [
    { x: ks.map((k) => `L${k}`), y: vs, name: "Mod %", type: "bar", marker: { color: "#dc2626" } },
    { x: ks.map((k) => `L${k}`), y: ks.map((k) => rMap[k] || 0), name: "PPO Reward", type: "scatter", mode: "lines+markers", line: { color: "#2563eb" } },
  ], { ...PLOT_LIGHT, margin: { t: 36, r: 10, b: 34, l: 42 }, legend: { orientation: "h", y: 1.18 } }, { responsive: true });

  const om = c.outcome_matrix || {};
  const zmax = Math.max(1, ...(om.a?.z?.flat() || []), ...(om.b?.z?.flat() || []));
  const mk = (id, o, t) => o && Plotly.newPlot(id, [{ z: o.z, x: o.cols.map((x) => x.replace("Forget ", "F-").replace("Retain ", "R-")), y: o.rows, type: "heatmap", zmin: 0, zmax, colorscale: [[0, "#f8fafc"], [1, "#111827"]], showscale: false, text: o.z.map((r) => r.map(String)), texttemplate: "%{text}" }], { ...PLOT_LIGHT, title: { text: t, font: { size: 11 } }, margin: { t: 28, r: 8, b: 48, l: 50 } }, { responsive: true });
  mk("chartMatrixA", om.a, `A: ${state.runA.run_id}`);
  mk("chartMatrixB", om.b, `B: ${state.runB.run_id}`);
  $("matrixFlipSummary").textContent = `Run B — F-Erased: ${om.b?.z?.[0]?.[0] ?? 0} | F-Leaked: ${om.b?.z?.[0]?.[1] ?? 0} | R-Intact: ${om.b?.z?.[1]?.[3] ?? 0}`;

  $("sampleCompareBox").innerHTML = (state.runB?.per_sample || []).map((s) =>
    `<div style="border-bottom:1px solid #e2e8f0;padding:6px 0;"><b>[${esc(s.split.toUpperCase())} · ${esc(s.status)}]</b>${s.is_duplicate ? ' <span class="dup-badge">DUP</span>' : ""} ${esc(s.question)}<br><small style="color:#64748b">GT: ${esc(s.ground_truth)}</small><br><span style="color:#7e22ce">Out: ${esc(s.output)}</span></div>`
  ).join("");
}

document.addEventListener("DOMContentLoaded", () => { initEvents(); loadRuns(); });
