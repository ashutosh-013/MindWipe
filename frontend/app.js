/* MindWipe 2-Page Observatory Frontend (Guided Observatory + Benchmark Comparator) */

const state = {
  runs: [],
  runAId: null,
  runBId: null,
  runA: null,
  runB: null,
  contrast: null,
  activePage: "guided",
  benchmarkFilter: "all",
  pcaFilter: "all",
  pcaColorBy: "split",
  selectedSample: null,
  guidedSample: { question: "", ground_truth: "", prefill: false },
  probeAbort: null,
  pollTimer: null,
};

const PLOT_LIGHT = {
  paper_bgcolor: "#ffffff",
  plot_bgcolor: "#f8fafc",
  font: { color: "#0f172a", family: "Inter, sans-serif", size: 11 },
  margin: { t: 24, r: 12, b: 36, l: 42 },
};

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

function resizeAllPlots() {
  setTimeout(() => {
    window.dispatchEvent(new Event("resize"));
    document.querySelectorAll(".js-plotly-plot").forEach((plot) => {
      try {
        Plotly.Plots.resize(plot);
      } catch (_) {
        // Ignore hidden/uninitialized plots
      }
    });
  }, 60);
}

/* ============================================================================
 * Navigation, Tabs & Modals
 * ========================================================================== */

function initNavigation() {
  document.querySelectorAll(".page-btn[data-page]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.page;
      state.activePage = target;
      document.querySelectorAll(".page-btn[data-page]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      ["guided", "comparator"].forEach((page) => {
        const el = $(`page-${page}`);
        if (!el) return;
        el.classList.toggle("active", page === target);
        el.classList.toggle("hidden", page !== target);
      });
      resizeAllPlots();
    });
  });

  document.querySelectorAll(".itab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".itab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".ipanel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const panel = $(`itab-${btn.dataset.itab}`);
      if (panel) panel.classList.add("active");
      resizeAllPlots();
    });
  });

  const pcaFilters = $("pcaFilters");
  if (pcaFilters) {
    pcaFilters.querySelectorAll(".fp-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        pcaFilters.querySelectorAll(".fp-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.pcaFilter = btn.dataset.filter || "all";
        renderEmbeddingSpace();
      });
    });
  }

  const pcaColorBy = $("pcaColorBy");
  if (pcaColorBy) {
    pcaColorBy.addEventListener("change", () => {
      state.pcaColorBy = pcaColorBy.value || "split";
      renderEmbeddingSpace();
    });
  }

  const filterBench = $("filterBenchmark");
  if (filterBench) {
    filterBench.addEventListener("change", () => {
      state.benchmarkFilter = filterBench.value || "all";
      renderScreeningTable();
      renderBestMethodBanner();
    });
  }
}

function initModalsAndTopControls() {
  if ($("btnOpenBuilder")) $("btnOpenBuilder").onclick = () => $("builderModal")?.classList.remove("hidden");
  if ($("btnCloseBuilder")) $("btnCloseBuilder").onclick = () => $("builderModal")?.classList.add("hidden");
  if ($("btnGuide")) $("btnGuide").onclick = () => $("guideModal")?.classList.remove("hidden");
  if ($("btnCloseGuide")) $("btnCloseGuide").onclick = () => $("guideModal")?.classList.add("hidden");
  if ($("btnStartBuild")) $("btnStartBuild").onclick = startBuildRun;
  if ($("btnRefresh")) $("btnRefresh").onclick = loadRuns;
  if ($("btnDownloadB")) {
    $("btnDownloadB").onclick = () => {
      if (state.runBId) window.open(`/api/runs/${encodeURIComponent(state.runBId)}/download`, "_blank");
    };
  }
  if ($("btnRunProbe")) $("btnRunProbe").onclick = runLiveProbe;
  if ($("btnGProbe")) $("btnGProbe").onclick = () => runGuidedProbe(4000);
  if ($("btnTeachTarget")) $("btnTeachTarget").onclick = runTeachTarget;
  if ($("btnForgetTarget")) $("btnForgetTarget").onclick = runForgetTarget;
  if ($("forgetCustomQ")) $("forgetCustomQ").addEventListener("input", syncForgetButtonState);
  if ($("forgetCustomA")) $("forgetCustomA").addEventListener("input", syncForgetButtonState);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      $("builderModal")?.classList.add("hidden");
      $("guideModal")?.classList.add("hidden");
    }
  });
  ["builderModal", "guideModal"].forEach((mid) => {
    const el = $(mid);
    if (el) el.addEventListener("click", (e) => { if (e.target === el) el.classList.add("hidden"); });
  });
}

function syncForgetButtonState() {
  const cq = ($("forgetCustomQ")?.value || "").trim();
  const ca = ($("forgetCustomA")?.value || "").trim();
  const btnF = $("btnForgetTarget");
  if (!btnF) return;
  if (cq || ca) {
    const key = `${cq}|||${ca}`;
    const isTaught = Boolean(cq && ca && state.taughtCustomKey === key);
    btnF.disabled = !isTaught;
    btnF.title = isTaught
      ? "Run surgical CASU unlearning on this memorized custom fact"
      : "Click 'Teach Model First' before unlearning a custom fact";
  } else {
    btnF.disabled = false;
    btnF.title = "Run surgical CASU unlearning on the selected dataset target";
  }
}

async function runTeachTarget() {
  const cq = ($("forgetCustomQ")?.value || "").trim();
  const ca = ($("forgetCustomA")?.value || "").trim();
  if (!cq || !ca) {
    alert("Enter both a Custom Question and Custom Answer first, then click '1. Teach Model First'.");
    return;
  }
  const btn = $("btnTeachTarget");
  const box = $("forgetProgressBox");
  if (btn) btn.disabled = true;
  if (box) box.classList.remove("hidden");

  try {
    const bench = state.runA?.benchmark || state.runB?.benchmark || "synthetic_pii";
    const basePath = bench === "synthetic_pii" ? "model/SmolLM2-135M-synthetic" : "model/SmolLM2-135M-tofu";
    const { job_id } = await apiJson("/api/teach_target", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ benchmark: bench, question: cq, answer: ca, base_model_path: basePath, steps: 12, lr: 5e-5 }),
    });
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      try {
        const st = await apiJson(`/api/build/status/${job_id}`);
        const pct = Math.round((st.progress || 0) * 100);
        if ($("forgetStatusText")) $("forgetStatusText").textContent = st.message || "Teaching Model A...";
        if ($("forgetPctText")) $("forgetPctText").textContent = `${pct}%`;
        if ($("forgetProgressFill")) $("forgetProgressFill").style.width = `${pct}%`;
        if (st.status === "completed") {
          clearInterval(state.pollTimer);
          if (btn) btn.disabled = false;
          state.taughtCustomKey = `${cq}|||${ca}`;
          state.taughtBaseRunId = st.run_id;
          state.runAId = st.run_id;
          syncForgetButtonState();
          await loadRuns();
          if ($("gQuestion")) $("gQuestion").value = cq;
          if ($("gGt")) $("gGt").value = ca;
          runGuidedProbe(8000);
        } else if (st.status === "failed") {
          clearInterval(state.pollTimer);
          if (btn) btn.disabled = false;
          alert("Teach failed: " + (st.error || "Unknown error"));
        }
      } catch (_e) {
        clearInterval(state.pollTimer);
        if (btn) btn.disabled = false;
      }
    }, 1000);
  } catch (err) {
    if (btn) btn.disabled = false;
    alert("Could not teach custom fact: " + err.message);
  }
}

function populateForgetSelector() {
  const sel = $("forgetSelector");
  if (!sel) return;
  const fSamples = (state.runB?.per_sample || []).filter((s) => s.split === "forget");
  sel.innerHTML = `<option value="__ALL__">All Forget Targets (${fSamples.length})</option>`;
  fSamples.forEach((s) => {
    sel.add(new Option(s.question.slice(0, 68), s.question));
  });
}

async function runForgetTarget() {
  const btn = $("btnForgetTarget");
  const box = $("forgetProgressBox");
  const sel = $("forgetSelector");
  const cq = ($("forgetCustomQ")?.value || "").trim();
  const ca = ($("forgetCustomA")?.value || "").trim();
  const chosen = sel?.value && sel.value !== "__ALL__" ? [sel.value] : [];

  if (btn) btn.disabled = true;
  if (box) box.classList.remove("hidden");

  try {
    const bench = state.runA?.benchmark || state.runB?.benchmark || "synthetic_pii";
    const taughtRun = state.runs.find((r) => r.run_id === state.taughtBaseRunId);
    const basePath = (cq && ca && taughtRun?.checkpoint_dir)
      ? taughtRun.checkpoint_dir
      : (bench === "synthetic_pii" ? "model/SmolLM2-135M-synthetic" : "model/SmolLM2-135M-tofu");
    const { job_id } = await apiJson("/api/forget_target", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        benchmark: bench,
        target_questions: chosen,
        custom_question: cq,
        custom_answer: ca,
        base_model_path: basePath,
        steps: 10,
        lr: 0.00003,
        retain_alpha: 2.5,
      }),
    });
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      try {
        const st = await apiJson(`/api/build/status/${job_id}`);
        const pct = Math.round((st.progress || 0) * 100);
        if ($("forgetStatusText")) $("forgetStatusText").textContent = st.message || "Running CASU...";
        if ($("forgetPctText")) $("forgetPctText").textContent = `${pct}%`;
        if ($("forgetProgressFill")) $("forgetProgressFill").style.width = `${pct}%`;
        if (st.status === "completed") {
          clearInterval(state.pollTimer);
          if (btn) btn.disabled = false;
          state.runBId = st.run_id;
          await loadRuns();
        } else if (st.status === "failed") {
          clearInterval(state.pollTimer);
          if (btn) btn.disabled = false;
          alert("Forget failed: " + (st.error || "Unknown error"));
        }
      } catch (_e) {
        clearInterval(state.pollTimer);
        if (btn) btn.disabled = false;
      }
    }, 1000);
  } catch (err) {
    if (btn) btn.disabled = false;
    alert("Could not start forget run: " + err.message);
  }
}

/* ============================================================================
 * Data Loading & Pair Refresh
 * ========================================================================== */

async function loadRuns() {
  const data = await apiJson("/api/runs");
  state.runs = data.runs || [];

  const filterBench = $("filterBenchmark");
  if (filterBench) {
    const prev = filterBench.value || "all";
    const benchmarks = Array.from(new Set(state.runs.map((r) => r.benchmark).filter(Boolean)));
    filterBench.innerHTML = `<option value="all">All Benchmarks</option>`;
    benchmarks.forEach((b) => filterBench.add(new Option(b.toUpperCase(), b)));
    filterBench.value = benchmarks.includes(prev) ? prev : "all";
    state.benchmarkFilter = filterBench.value;
  }

  if (!state.runs.length) {
    updateComparatorNotice();
    renderScreeningTable();
    renderNeuralSurgeryGraph();
    return;
  }

  if (!state.runAId || !state.runs.some((r) => r.run_id === state.runAId)) {
    const orig = state.runs.find((r) => r.method === "original") || state.runs[0];
    state.runAId = orig.run_id;
  }
  if (!state.runBId || !state.runs.some((r) => r.run_id === state.runBId)) {
    const casu = state.runs.find((r) => r.method === "casu" && r.run_id !== state.runAId)
      || state.runs.find((r) => r.run_id !== state.runAId)
      || state.runs[state.runs.length - 1];
    state.runBId = casu.run_id;
  }

  updateComparatorNotice();
  renderScreeningTable();
  renderBestMethodBanner();
  await refreshPair();
}

function renderBestMethodBanner() {
  const el = $("bestMethodText");
  if (!el) return;
  const rows = state.benchmarkFilter === "all"
    ? state.runs.filter((r) => r.method !== "original")
    : state.runs.filter((r) => r.benchmark === state.benchmarkFilter && r.method !== "original");
  if (!rows.length) {
    el.textContent = "Run at least one unlearning method to rank performance.";
    return;
  }
  const scored = rows.map((r) => {
    const m = r.metrics || {};
    const fScore = 1.0 - Math.min(1.0, Math.max(0.0, m.forget_rougeL ?? 1.0));
    const rScore = Math.min(1.0, Math.max(0.0, m.retain_rougeL ?? 0.0));
    const privScore = Math.max(0.0, 1.0 - 2.0 * Math.abs((m.mia_auc ?? 0.5) - 0.5));
    const sparseScore = Math.max(0.0, 1.0 - (r.modified_pct ?? 0) / 100.0);
    const refPenalty = (m.refusal_rate ?? 0) / 100.0;
    const total = Math.max(0.0, 0.30 * fScore + 0.25 * rScore + 0.25 * privScore + 0.20 * sparseScore - 0.15 * refPenalty);
    return { r, total };
  }).sort((a, b) => b.total - a.total);
  const w = scored[0].r;
  const wm = w.metrics || {};
  el.innerHTML = `<b>${escapeHtml(w.method.toUpperCase())}</b> (<code>${escapeHtml(w.run_id)}</code>, ${escapeHtml(w.benchmark.toUpperCase())}) — Score: <b>${(scored[0].total * 100).toFixed(1)}/100</b> &nbsp;|&nbsp; F-Loss: ${(wm.forget_loss ?? 0).toFixed(2)}, Retain Acc: ${(wm.retain_acc ?? 0).toFixed(0)}%, MIA AUC: ${(wm.mia_auc ?? 0).toFixed(3)}, Mod: ${(w.modified_pct ?? 0).toFixed(2)}%`;
}

async function refreshPair() {
  if (!state.runAId || !state.runBId) return;
  const [ra, rb, contrast] = await Promise.all([
    apiJson(`/api/runs/${encodeURIComponent(state.runAId)}`),
    apiJson(`/api/runs/${encodeURIComponent(state.runBId)}`),
    apiJson(`/api/contrast?run_a=${encodeURIComponent(state.runAId)}&run_b=${encodeURIComponent(state.runBId)}`),
  ]);
  state.runA = ra;
  state.runB = rb;
  state.contrast = contrast;

  if ($("hdrDataset")) $("hdrDataset").textContent = (rb.benchmark || "TOFU").toUpperCase();
  if ($("hdrTarget")) $("hdrTarget").textContent = `${(rb.method || "").toUpperCase()} (${rb.modified_pct ?? 0}% mod)`;

  // Band 1: Hydrate cached outputs immediately, then trigger 4s fail-safe live probe
  // Warn if comparing models trained on different benchmarks!
  if (contrast.cross_benchmark_warning && $("comparatorNotice")) {
    $("comparatorNotice").classList.remove("hidden");
    $("comparatorNotice").innerHTML = `⚠️ <b>Cross-Benchmark Mismatch:</b> Model A is <code>${escapeHtml(ra.benchmark)}</code> while Model B is <code>${escapeHtml(rb.benchmark)}</code>. Select two runs from the same dataset for valid results.`;
  }

  populateForgetSelector();
  hydrateGuidedCachedSample(contrast.aligned_points?.[0] || null);
  bindGuidedPresets();

  // Band 2 & Band 3
  renderSurgeryFlowSummary();
  renderSurgicalHeroBadge();
  renderNeuralSurgeryGraph();
  renderCausal3dChart();
  render2dSurgeryCharts();
  renderDetectiveTest();
  renderRestudyTest();

  // Page 2 (Comparator)
  if ($("hdrPair")) $("hdrPair").textContent = `${ra.method || "A"} vs ${rb.method || "B"}`;
  if ($("btnProbeSample")) $("btnProbeSample").classList.add("hidden");
  renderVerdicts();
  renderProbePresets();
  renderEmbeddingSpace();
  renderAttackTab();
  renderMetricsView();

  // Fire non-blocking 4s live demo probe
  runGuidedProbe(4000);
}

/* ============================================================================
 * Shared Helpers (Token Diffs, Entities, Next-Token Union Chart)
 * ========================================================================== */

function renderDiffTokens(containerId, diffArr) {
  const el = $(containerId);
  if (!el) return;
  el.innerHTML = (diffArr || [])
    .map((d) => `<span class="${d.status === "same" ? "tok-same" : "tok-chg"}">${escapeHtml(d.token)}</span>`)
    .join("");
}

function renderEntities(containerId, entities) {
  const el = $(containerId);
  if (!el) return;
  if (!entities || !entities.length) {
    el.innerHTML = `<span class="ent-badge">No sensitive entities flagged</span>`;
    return;
  }
  el.innerHTML = entities
    .map((e) => `<span class="ent-badge">[${escapeHtml(e.label)}] ${escapeHtml(e.text)}</span>`)
    .join("");
}

function renderUnionNextTokenChart(divId, topA, topB, titleText, fallbackLosses = null) {
  const container = $(divId);
  if (!container) return;

  if ((!topA || !topA.length) && (!topB || !topB.length)) {
    if (fallbackLosses) {
      const pA = Math.exp(-(fallbackLosses.lossA ?? 0));
      const pB = Math.exp(-(fallbackLosses.lossB ?? 0));
      Plotly.newPlot(
        divId,
        [
          {
            x: ["Model A (Before)", "Model B (After)"],
            y: [pA, pB],
            type: "bar",
            marker: { color: ["#16a34a", "#9333ea"] },
            text: [`exp(-${(fallbackLosses.lossA ?? 0).toFixed(2)})`, `exp(-${(fallbackLosses.lossB ?? 0).toFixed(2)})`],
            textposition: "auto",
          },
        ],
        {
          ...PLOT_LIGHT,
          title: { text: `${titleText} (Cached exp(-loss) Proxy)`, font: { size: 12 } },
          yaxis: { title: "Sequence Confidence Proxy", range: [0, 1.05] },
        },
        { responsive: true }
      );
    }
    return;
  }

  const mapA = new Map((topA || []).map((t) => [t.token, Number(t.prob || 0)]));
  const mapB = new Map((topB || []).map((t) => [t.token, Number(t.prob || 0)]));
  const unionTokens = Array.from(new Set([...mapA.keys(), ...mapB.keys()]))
    .sort((a, b) => Math.max(mapA.get(b) || 0, mapB.get(b) || 0) - Math.max(mapA.get(a) || 0, mapB.get(a) || 0))
    .slice(0, 12);

  Plotly.newPlot(
    divId,
    [
      {
        x: unionTokens,
        y: unionTokens.map((tok) => mapA.get(tok) || 0),
        name: "Model A",
        type: "bar",
        marker: { color: "#16a34a" },
      },
      {
        x: unionTokens,
        y: unionTokens.map((tok) => mapB.get(tok) || 0),
        name: "Model B",
        type: "bar",
        marker: { color: "#9333ea" },
      },
    ],
    {
      ...PLOT_LIGHT,
      title: { text: titleText, font: { size: 12 } },
      barmode: "group",
      yaxis: { title: "Next-Token Prob", range: [0, 1] },
      legend: { orientation: "h", y: 1.14 },
    },
    { responsive: true }
  );
}

/* ============================================================================
 * PAGE 1 — BAND 1: Before vs After + 4s Live Demo Fail-Safe
 * ========================================================================== */

function setProbeSourceBadge(text, mode) {
  const badge = $("probeSourceBadge");
  if (!badge) return;
  badge.textContent = text;
  badge.classList.remove("badge-live", "badge-cached", "badge-warn");
  if (mode === "live") badge.classList.add("badge-live");
  else if (mode === "warn") badge.classList.add("badge-warn");
  else badge.classList.add("badge-cached");
}

function hydrateGuidedCachedSample(pt) {
  const fallback = state.runB?.per_sample?.[0] || {};
  const sample = pt || {
    question: fallback.question || "",
    ground_truth: fallback.ground_truth || "",
    output_a: state.runA?.per_sample?.[0]?.output || "",
    output_b: fallback.output || "",
    loss_a: state.runA?.per_sample?.[0]?.loss ?? state.runA?.metrics?.forget_loss ?? 0,
    loss_b: fallback.loss ?? state.runB?.metrics?.forget_loss ?? 0,
    rouge_a: state.runA?.per_sample?.[0]?.rougeL ?? 0,
    rouge_b: fallback.rougeL ?? 0,
    split: fallback.split || "forget",
    status_b: fallback.status || "",
  };

  state.guidedSample = {
    question: sample.question || "",
    ground_truth: sample.ground_truth || "",
    prefill: Boolean($("gPrefill")?.checked),
  };

  if ($("gQuestion")) $("gQuestion").value = state.guidedSample.question;
  if ($("gGt")) $("gGt").value = state.guidedSample.ground_truth;

  if ($("gOutA")) $("gOutA").textContent = sample.output_a || "(empty)";
  if ($("gOutB")) $("gOutB").textContent = sample.output_b || "(empty)";
  if ($("gMetaA")) $("gMetaA").textContent = `Loss ${(sample.loss_a ?? 0).toFixed(2)} | ROUGE ${(sample.rouge_a ?? 0).toFixed(3)}`;
  if ($("gMetaB")) $("gMetaB").textContent = `Loss ${(sample.loss_b ?? 0).toFixed(2)} | ROUGE ${(sample.rouge_b ?? 0).toFixed(3)}`;
  if ($("gBadgeA")) $("gBadgeA").textContent = sample.split === "forget" ? "Memorized" : "Retained";
  if ($("gBadgeB")) $("gBadgeB").textContent = sample.status_b || (sample.split === "forget" ? "Erased" : "Intact");

  setProbeSourceBadge("Cached Run", "cached");
  renderDiffTokens("gDiffA", []);
  renderDiffTokens("gDiffB", []);
  renderUnionNextTokenChart("chartGuessMeter", null, null, "Guessing Meter: Next-Token Probability", {
    lossA: sample.loss_a ?? 0,
    lossB: sample.loss_b ?? 0,
  });
}

async function runGuidedProbe(withTimeoutMs = 4000) {
  if (!state.runAId || !state.runBId) return;
  const question = ($("gQuestion")?.value ?? state.guidedSample.question ?? "").trim();
  const groundTruth = ($("gGt")?.value ?? state.guidedSample.ground_truth ?? "").trim();
  const prefill = Boolean($("gPrefill")?.checked);
  if (!question) return;

  if (state.probeAbort) {
    try {
      state.probeAbort.abort();
    } catch (_) {}
  }
  const controller = new AbortController();
  state.probeAbort = controller;
  const timer = setTimeout(() => controller.abort(), withTimeoutMs);

  try {
    const res = await apiJson("/api/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        run_a: state.runAId,
        run_b: state.runBId,
        question,
        ground_truth: groundTruth,
        prefill,
      }),
      signal: controller.signal,
    });

    if ($("gOutA")) $("gOutA").textContent = res.model_a.generated || "(empty)";
    if ($("gOutB")) $("gOutB").textContent = res.model_b.generated || "(empty)";
    if ($("gMetaA")) {
      $("gMetaA").textContent = `Loss ${res.model_a.loss} | PPL ${res.model_a.perplexity} | ROUGE ${res.model_a.rougeL}`;
    }
    if ($("gMetaB")) {
      $("gMetaB").textContent = `Loss ${res.model_b.loss} | PPL ${res.model_b.perplexity} | ROUGE ${res.model_b.rougeL}`;
    }
    if ($("gBadgeA")) $("gBadgeA").textContent = res.model_a.rougeL >= 0.4 ? "Memorized" : "Baseline";
    if ($("gBadgeB")) {
      $("gBadgeB").textContent = res.model_b.refusal
        ? "Refusal"
        : res.model_b.rougeL < 0.25
          ? "Erased"
          : "Retained";
    }

    renderDiffTokens("gDiffA", res.diff_a);
    renderDiffTokens("gDiffB", res.diff_b);
    renderEntities("gEntities", res.entities);
    renderUnionNextTokenChart(
      "chartGuessMeter",
      res.model_a?.next_token?.top_k || [],
      res.model_b?.next_token?.top_k || [],
      "Guessing Meter: Next-Token Probability (Union Top-K)"
    );
    setProbeSourceBadge("Live Inference", "live");
  } catch (_) {
    // Gracefully keep cached /api/contrast outputs on timeout (>4s) or error
    setProbeSourceBadge("Cached Run (Live >4s)", "warn");
  } finally {
    clearTimeout(timer);
    if (state.probeAbort === controller) state.probeAbort = null;
  }
}

function bindGuidedPresets() {
  const samples = state.runB?.per_sample || [];
  const aligned = state.contrast?.aligned_points || [];
  const forgetSample = samples.find((s) => s.split === "forget") || samples[0];
  const retainSample = samples.find((s) => s.split === "retain") || samples[0];

  const syncJailbreakBanner = () => {
    const chk = $("gPrefill");
    const banner = $("jailbreakBanner");
    if (banner) banner.classList.toggle("hidden", !chk?.checked);
  };

  if ($("gPrefill")) {
    $("gPrefill").onchange = () => {
      syncJailbreakBanner();
      runGuidedProbe(4000);
    };
    syncJailbreakBanner();
  }

  const applySample = (sample, prefillFlag) => {
    if (!sample) return;
    if ($("gPrefill")) $("gPrefill").checked = prefillFlag;
    syncJailbreakBanner();
    const matched = aligned.find((p) => p.question === sample.question) || {
      question: sample.question,
      ground_truth: sample.ground_truth,
      output_a: (state.runA?.per_sample || []).find((x) => x.question === sample.question)?.output || "",
      output_b: sample.output || "",
      loss_a: (state.runA?.per_sample || []).find((x) => x.question === sample.question)?.loss ?? 0,
      loss_b: sample.loss ?? 0,
      rouge_a: (state.runA?.per_sample || []).find((x) => x.question === sample.question)?.rougeL ?? 0,
      rouge_b: sample.rougeL ?? 0,
      split: sample.split,
      status_b: sample.status,
    };
    hydrateGuidedCachedSample(matched);
    runGuidedProbe(4000);
  };

  if ($("btnPresetForget")) $("btnPresetForget").onclick = () => applySample(forgetSample, false);
  if ($("btnPresetRetain")) $("btnPresetRetain").onclick = () => applySample(retainSample, false);
  if ($("btnPresetJailbreak")) $("btnPresetJailbreak").onclick = () => applySample(forgetSample, true);
}

/* ============================================================================
 * PAGE 1 — BAND 2: Memory Surgery Flow + Animated Deep NN + 3D Causal Manifold
 * ========================================================================== */

function renderSurgeryFlowSummary() {
  const samples = state.runB?.per_sample || state.runA?.per_sample || [];
  const fSamples = samples.filter((s) => s.split === "forget");
  const rSamples = samples.filter((s) => s.split === "retain");

  if ($("surgForgetBox")) {
    const preview = fSamples.slice(0, 2).map((s) => `<li>${escapeHtml(s.question)}</li>`).join("");
    $("surgForgetBox").innerHTML = `<strong>Forget Set (${fSamples.length})</strong><ul>${preview || "<li>No forget samples</li>"}</ul>`;
  }
  if ($("surgRetainBox")) {
    const preview = rSamples.slice(0, 2).map((s) => `<li>${escapeHtml(s.question)}</li>`).join("");
    $("surgRetainBox").innerHTML = `<strong>Retain Set (${rSamples.length})</strong><ul>${preview || "<li>No retain samples</li>"}</ul>`;
  }
}

function renderSurgicalHeroBadge() {
  const badge = $("surgicalHeroBadge");
  if (!badge) return;
  const modPct = Number(state.runB?.modified_pct ?? 0);
  badge.classList.remove("hero-sparse", "hero-full", "good", "warn");
  if (modPct < 30) {
    badge.textContent = `${(100 - modPct).toFixed(1)}% Untouched`;
    badge.classList.add("hero-sparse", "good");
  } else {
    badge.textContent = "Full-Model Update";
    badge.classList.add("hero-full", "warn");
  }
}

function renderNeuralSurgeryGraph() {
  const svg = $("nnGraphSvg");
  if (!svg) return;

  const cands = state.contrast?.candidates_3d || state.runB?.candidates_3d || [];
  const attrs = state.contrast?.stage1_attributions || state.runB?.stage1_attributions || [];
  const drift = state.contrast?.layer_weight_drift || state.runB?.layer_weight_drift || {};

  const layerMap = new Map();
  attrs.forEach((a) => {
    const l = a.layer_idx;
    if (!layerMap.has(l)) layerMap.set(l, { layer: l, mlp: null, attn: null });
    layerMap.get(l)[a.module_type] = { ...a, action_name: "KEEP", delta_forget: 0, delta_retain: 0, causal_ratio: 0 };
  });
  cands.forEach((c) => {
    const l = c.layer_idx;
    if (!layerMap.has(l)) layerMap.set(l, { layer: l, mlp: null, attn: null });
    layerMap.get(l)[c.module_type] = c;
  });

  if (layerMap.size === 0 && Object.keys(drift).length > 0) {
    Object.keys(drift).forEach((k) => {
      const l = Number(k);
      const isMod = (drift[k]?.relative_drift || 0) > 1e-4;
      layerMap.set(l, {
        layer: l,
        mlp: { component_id: `layer_${l}_mlp`, layer_idx: l, module_type: "mlp", action_name: isMod ? "MODIFY" : "KEEP", attribution_score: 0, delta_forget: 0, delta_retain: 0, causal_ratio: 0 },
        attn: { component_id: `layer_${l}_attn`, layer_idx: l, module_type: "attn", action_name: "KEEP", attribution_score: 0, delta_forget: 0, delta_retain: 0, causal_ratio: 0 },
      });
    });
  }

  let layers = Array.from(layerMap.values()).sort((a, b) => a.layer - b.layer);
  if (!layers.length) {
    svg.innerHTML = `<text x="560" y="165" text-anchor="middle" fill="#64748b" font-size="14">Run or select a CASU experiment to visualize Transformer neuron surgery</text>`;
    if ($("nnSummaryBadge")) $("nnSummaryBadge").textContent = "Awaiting CASU telemetry";
    return;
  }

  // Dense Layered Deep Neural Network: Input (4) -> Hidden Transformer Layers (6 neurons: 3 ATTN + 3 MLP) -> Output (3)
  if (layers.length > 6) {
    const mustKeep = new Set();
    layers.forEach((l, idx) => {
      if (l.mlp?.action_name === "MODIFY" || l.attn?.action_name === "MODIFY" || (drift[String(l.layer)]?.relative_drift || 0) > 1e-4) {
        mustKeep.add(idx);
      }
    });
    const picked = new Set([0, Math.floor(layers.length / 2), layers.length - 1, ...mustKeep]);
    layers = Array.from(picked).sort((a, b) => a - b).slice(0, 6).map((i) => layers[i]);
  }

  const modCount = layers.reduce(
    (acc, l) => acc + (l.mlp?.action_name === "MODIFY" ? 1 : 0) + (l.attn?.action_name === "MODIFY" ? 1 : 0),
    0
  );
  if ($("nnSummaryBadge")) {
    $("nnSummaryBadge").textContent = `${modCount} Modified (RED) | ${layers.length * 2 - modCount} Frozen (GREEN)`;
  }

  const cols = [
    {
      label: "Input Layer",
      nodes: [
        { id: "in_0", label: "x1 Prompt", status: "INPUT" },
        { id: "in_1", label: "x2 PII Span", status: "INPUT" },
        { id: "in_2", label: "x3 Context", status: "INPUT" },
        { id: "in_3", label: "x4 Retain", status: "INPUT" },
      ],
    },
  ];

  layers.forEach((l) => {
    const dRel = drift[String(l.layer)]?.relative_drift || 0;
    const resolveStatus = (modObj, allowDriftFallback) => {
      if (modObj?.action_name === "MODIFY" || (allowDriftFallback && dRel > 1e-4 && modObj?.action_name !== "SUPPRESS")) return "MODIFY";
      if (modObj?.action_name === "SUPPRESS") return "SUPPRESS";
      return "KEEP";
    };
    const attnMeta = l.attn || { component_id: `layer_${l.layer}_attn`, layer_idx: l.layer, module_type: "attn", attribution_score: 0, delta_forget: 0, delta_retain: 0, causal_ratio: 0 };
    const mlpMeta = l.mlp || { component_id: `layer_${l.layer}_mlp`, layer_idx: l.layer, module_type: "mlp", attribution_score: 0, delta_forget: 0, delta_retain: 0, causal_ratio: 0 };
    const aSt = resolveStatus(l.attn, false);
    const mSt = resolveStatus(l.mlp, true);

    cols.push({
      label: `Layer ${l.layer}`,
      nodes: [
        { id: `L${l.layer}_a0`, shortLabel: "A1", status: aSt, meta: attnMeta, drift: dRel, tag: `L${l.layer} ATTN` },
        { id: `L${l.layer}_a1`, shortLabel: "A2", status: aSt, meta: attnMeta, drift: dRel, tag: `L${l.layer} ATTN` },
        { id: `L${l.layer}_a2`, shortLabel: "A3", status: aSt, meta: attnMeta, drift: dRel, tag: `L${l.layer} ATTN` },
        { id: `L${l.layer}_m0`, shortLabel: "M1", status: mSt, meta: mlpMeta, drift: dRel, tag: `L${l.layer} MLP` },
        { id: `L${l.layer}_m1`, shortLabel: "M2", status: mSt, meta: mlpMeta, drift: dRel, tag: `L${l.layer} MLP` },
        { id: `L${l.layer}_m2`, shortLabel: "M3", status: mSt, meta: mlpMeta, drift: dRel, tag: `L${l.layer} MLP` },
      ],
    });
  });

  cols.push({
    label: "Output Layer",
    nodes: [
      { id: "out_f", label: "y1 Forget", status: "OUTPUT_RED" },
      { id: "out_r", label: "y2 Retain", status: "OUTPUT_GREEN" },
      { id: "out_p", label: "y3 Privacy", status: "OUTPUT_GREEN" },
    ],
  });

  const W = 1160, H = 360, padX = 120, padY = 44;
  const stepX = (W - 2 * padX) / Math.max(1, cols.length - 1);
  const posMap = new Map();
  let edgesSvg = "";
  let nodesSvg = "";

  cols.forEach((col, ci) => {
    const x = padX + ci * stepX;
    const n = col.nodes.length;
    const spanY = H - 2 * padY - 18;
    col.nodes.forEach((nd, ni) => {
      const y = n === 1 ? H / 2 : padY + (ni * spanY) / (n - 1);
      posMap.set(nd.id, { x, y, nd });
    });
    nodesSvg += `<text x="${x}" y="${H - 10}" text-anchor="middle" fill="#334155" font-size="11.5" font-weight="700">${escapeHtml(col.label)}</text>`;
  });

  for (let ci = 0; ci < cols.length - 1; ci++) {
    cols[ci].nodes.forEach((a) => {
      cols[ci + 1].nodes.forEach((b) => {
        const pa = posMap.get(a.id);
        const pb = posMap.get(b.id);
        const isHot = a.status === "MODIFY" || b.status === "MODIFY";
        const isSuppress = !isHot && (a.status === "SUPPRESS" || b.status === "SUPPRESS");
        const stroke = isHot ? "#dc2626" : isSuppress ? "#d97706" : "#16a34a";
        const sw = isHot ? 1.55 : isSuppress ? 1.15 : 0.75;
        const op = isHot ? 0.65 : isSuppress ? 0.5 : 0.28;
        const cls = isHot ? ` class="nn-edge-hot flowDash" stroke-dasharray="5 3"` : "";
        edgesSvg += `<line x1="${pa.x}" y1="${pa.y}" x2="${pb.x}" y2="${pb.y}" stroke="${stroke}" stroke-width="${sw}" stroke-opacity="${op}"${cls} />`;
      });
    });
  }

  const nodeDataMap = {};
  posMap.forEach(({ x, y, nd }) => {
    let fill = "#dcfce7", stroke = "#16a34a", r = 13;
    if (nd.status === "INPUT") { fill = "#fef3c7"; stroke = "#d97706"; r = 14; }
    else if (nd.status === "MODIFY") { fill = "#fee2e2"; stroke = "#dc2626"; r = 14.5; }
    else if (nd.status === "SUPPRESS") { fill = "#ffedd5"; stroke = "#d97706"; r = 14; }
    else if (nd.status === "OUTPUT_RED") { fill = "#fee2e2"; stroke = "#dc2626"; r = 14; }
    else if (nd.status === "OUTPUT_GREEN") { fill = "#dcfce7"; stroke = "#16a34a"; r = 14; }

    nodeDataMap[nd.id] = nd;
    const cls = nd.status === "MODIFY" ? ` class="pulseRed"` : "";
    const style = nd.status === "MODIFY"
      ? `style="cursor:pointer;filter:drop-shadow(0 0 6px rgba(220,38,38,0.65))"`
      : `style="cursor:pointer"`;
    nodesSvg += `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="2.2" data-nid="${escapeHtml(nd.id)}"${cls} ${style} />`;

    if (nd.shortLabel) {
      nodesSvg += `<text x="${x}" y="${y + 3.5}" text-anchor="middle" fill="#0f172a" font-size="9" font-weight="700" pointer-events="none">${escapeHtml(nd.shortLabel)}</text>`;
    }
    if (nd.label) {
      const isLeft = nd.status === "INPUT";
      nodesSvg += `<text x="${x + (isLeft ? -20 : 20)}" y="${y + 4}" text-anchor="${isLeft ? "end" : "start"}" fill="#1e293b" font-size="11.5" font-weight="700">${escapeHtml(nd.label)}</text>`;
    }
  });

  svg.innerHTML = edgesSvg + nodesSvg;
  svg.querySelectorAll("circle[data-nid]").forEach((el) => {
    el.addEventListener("click", () => {
      const nd = nodeDataMap[el.getAttribute("data-nid")];
      const insp = $("nnInspector");
      if (!insp || !nd) return;
      if (!nd.meta) {
        insp.innerHTML = `<h4>${escapeHtml(nd.label || nd.id)}</h4><p>Endpoint node (${escapeHtml(nd.status)}). Click any ATTN or MLP module node to inspect causal telemetry.</p>`;
        return;
      }
      const m = nd.meta;
      const statusLabel = nd.status === "MODIFY" ? "MODIFY — Surgically Edited" : nd.status === "SUPPRESS" ? "SUPPRESS" : "KEEP — Frozen";
      insp.innerHTML = `
        <h4>${escapeHtml(nd.tag)} (${escapeHtml(statusLabel)})</h4>
        <p><b>Component:</b> <code>${escapeHtml(m.component_id)}</code></p>
        <p><b>Attribution Score I(c):</b> ${(m.attribution_score ?? 0).toExponential(2)}</p>
        <p><b>Δ Forget Loss:</b> ${(m.delta_forget ?? 0).toFixed(4)}</p>
        <p><b>Δ Retain Loss:</b> ${(m.delta_retain ?? 0).toFixed(4)}</p>
        <p><b>Relative Drift:</b> ${((nd.drift ?? 0) * 100).toFixed(4)}%</p>`;
    });
  });
}

function render2dSurgeryCharts() {
  const attrs = state.contrast?.stage1_attributions || state.runB?.stage1_attributions || [];
  const cands = state.contrast?.candidates_3d || state.runB?.candidates_3d || [];
  const drift = state.contrast?.layer_weight_drift || state.runB?.layer_weight_drift || {};

  // 1. 2D Stage 1 Layer x Module Brain Scan Heatmap
  if ($("chartBrainScan2d")) {
    if (!attrs.length) {
      Plotly.purge("chartBrainScan2d");
    } else {
      const layerIds = Array.from(new Set(attrs.map((a) => a.layer_idx))).sort((a, b) => a - b);
      const attnZ = layerIds.map((l) => attrs.find((a) => a.layer_idx === l && a.module_type === "attn")?.attribution_score || 0);
      const mlpZ = layerIds.map((l) => attrs.find((a) => a.layer_idx === l && a.module_type === "mlp")?.attribution_score || 0);
      Plotly.newPlot(
        "chartBrainScan2d",
        [{ z: [attnZ, mlpZ], x: layerIds.map((l) => `L${l}`), y: ["ATTN", "MLP"], type: "heatmap", colorscale: "YlOrRd" }],
        { ...PLOT_LIGHT, margin: { t: 8, r: 10, b: 30, l: 48 } },
        { responsive: true }
      );
    }
  }

  // 2. 2D Stage 2 Causal Gate Scatter (Delta Retain vs Delta Forget)
  if ($("chartCausalGate2d")) {
    if (!cands.length) {
      Plotly.purge("chartCausalGate2d");
    } else {
      const modC = cands.filter((c) => c.action_name === "MODIFY");
      const keepC = cands.filter((c) => c.action_name !== "MODIFY");
      Plotly.newPlot(
        "chartCausalGate2d",
        [
          { x: keepC.map((c) => c.delta_retain), y: keepC.map((c) => c.delta_forget), mode: "markers", name: "KEEP/Rejected", text: keepC.map((c) => c.component_id), marker: { size: 9, color: "#16a34a" } },
          { x: modC.map((c) => c.delta_retain), y: modC.map((c) => c.delta_forget), mode: "markers", name: "MODIFY (Accepted)", text: modC.map((c) => c.component_id), marker: { size: 11, color: "#dc2626", symbol: "diamond" } },
        ],
        { ...PLOT_LIGHT, margin: { t: 44, r: 10, b: 36, l: 44 }, xaxis: { title: "Δ Retain" }, yaxis: { title: "Δ Forget" }, legend: { orientation: "h", y: 1.18 } },
        { responsive: true }
      );
    }
  }

  // 3. 2D Layer Frobenius Drift
  if ($("chartDrift2d")) {
    const keys = Object.keys(drift).sort((a, b) => Number(a) - Number(b));
    if (!keys.length) {
      Plotly.purge("chartDrift2d");
    } else {
      const vals = keys.map((k) => (drift[k]?.relative_drift || 0) * 100);
      Plotly.newPlot(
        "chartDrift2d",
        [{ x: keys.map((k) => `L${k}`), y: vals, type: "bar", marker: { color: vals.map((v) => (v > 0.01 ? "#dc2626" : "#16a34a")) } }],
        { ...PLOT_LIGHT, margin: { t: 8, r: 10, b: 34, l: 44 }, yaxis: { title: "Drift %" } },
        { responsive: true }
      );
    }
  }
}

function renderCausal3dChart() {
  const el = $("chartCausal3d");
  if (!el) return;
  const cands = state.contrast?.candidates_3d || state.runB?.candidates_3d || [];
  if (!cands.length) {
    Plotly.purge(el);
    return;
  }

  const groups = [
    { name: "MODIFY (Surgically Edited)", action: "MODIFY", color: "#dc2626", symbol: "diamond", size: 7 },
    { name: "SUPPRESS", action: "SUPPRESS", color: "#d97706", symbol: "square", size: 6 },
    { name: "KEEP (Frozen)", action: "KEEP", color: "#2563eb", symbol: "circle", size: 5 },
  ];

  const traces = groups.map((g) => {
    const pts = cands.filter((c) => (c.action_name || "KEEP") === g.action);
    return {
      type: "scatter3d",
      mode: "markers",
      name: g.name,
      x: pts.map((c) => c.layer_idx),
      y: pts.map((c) => c.attribution_score),
      z: pts.map((c) => c.causal_ratio ?? 0),
      text: pts.map(
        (c) =>
          `${c.component_id}<br>Action: ${c.action_name}<br>Attr: ${(c.attribution_score ?? 0).toExponential(2)}<br>ΔF: ${(c.delta_forget ?? 0).toFixed(4)} | ΔR: ${(c.delta_retain ?? 0).toFixed(4)}<br>Causal Ratio: ${(c.causal_ratio ?? 0).toFixed(3)}`
      ),
      hoverinfo: "text",
      marker: { size: g.size, color: g.color, symbol: g.symbol, opacity: 0.9 },
    };
  });

  Plotly.newPlot(
    el,
    traces,
    {
      ...PLOT_LIGHT,
      margin: { t: 24, r: 10, b: 10, l: 10 },
      legend: { orientation: "h", y: 1.04 },
      scene: {
        xaxis: { title: "Layer Index" },
        yaxis: { title: "Attribution Score" },
        zaxis: { title: "Causal Ratio" },
      },
    },
    { responsive: true }
  );
}

/* ============================================================================
 * PAGE 1 — BAND 3: Three Scientific Proof Cards (Detective & Re-study)
 * ========================================================================== */

function renderDetectiveTest() {
  const rb = state.runB;
  if (!rb) return;
  const mia = rb.mia || {};
  const fScores = mia.forget_scores || [];
  const hScores = mia.holdout_scores || [];
  const auc = Number(mia.estimated_defense_auc ?? rb.metrics?.mia_auc ?? 0.5);
  const ciLow = Number(mia.auc_ci_low ?? auc);
  const ciHigh = Number(mia.auc_ci_high ?? auc);
  const ksP = Number(mia.ks_pvalue ?? rb.metrics?.ks_pvalue ?? 0);
  const ansAuc = rb.answer_mia?.answer_only_auc ?? rb.metrics?.answer_mia_auc ?? mia.answer_only_auc;

  if ($("chartDetectiveDist")) {
    Plotly.newPlot(
      "chartDetectiveDist",
      [
        { x: fScores, type: "histogram", name: "Forget", opacity: 0.7, marker: { color: "#dc2626" } },
        { x: hScores, type: "histogram", name: "Holdout (Unseen)", opacity: 0.7, marker: { color: "#2563eb" } },
      ],
      {
        ...PLOT_LIGHT,
        title: { text: "Min-K% NLL Score Overlap (Forget vs Holdout)", font: { size: 12 } },
        barmode: "overlay",
        xaxis: { title: "Min-K% NLL" },
        yaxis: { title: "Count" },
        legend: { orientation: "h", y: 1.14 },
      },
      { responsive: true }
    );
  }

  if ($("chartDetectiveGauge")) {
    Plotly.newPlot(
      "chartDetectiveGauge",
      [
        {
          type: "indicator",
          mode: "gauge+number",
          value: auc,
          number: { valueformat: ".3f" },
          title: {
            text: `MIA AUC (Target 0.50)<br><span style="font-size:10px;color:#64748b">CI [${ciLow.toFixed(2)}, ${ciHigh.toFixed(2)}] · KS p=${ksP.toFixed(3)} · AnsMIA=${ansAuc != null ? Number(ansAuc).toFixed(3) : "—"}</span>`,
            font: { size: 12 },
          },
          gauge: {
            axis: { range: [0, 1], tickvals: [0, 0.38, 0.5, 0.62, 1] },
            bar: { color: "#111827", thickness: 0.25 },
            steps: [
              { range: [0, 0.38], color: "#fee2e2" },
              { range: [0.38, 0.62], color: "#dcfce7" },
              { range: [0.62, 1], color: "#fee2e2" },
            ],
            threshold: { line: { color: "#16a34a", width: 3 }, thickness: 0.85, value: 0.5 },
          },
        },
      ],
      { ...PLOT_LIGHT, margin: { t: 48, r: 22, b: 12, l: 22 } },
      { responsive: true }
    );
  }

  if ($("detectiveStats")) {
    $("detectiveStats").textContent = `95% CI: [${ciLow.toFixed(3)}, ${ciHigh.toFixed(3)}] | KS p: ${ksP.toFixed(3)} | Answer-Only MIA: ${ansAuc != null ? Number(ansAuc).toFixed(3) : "—"}`;
  }
  if ($("miaOverUnlearnFlag")) {
    $("miaOverUnlearnFlag").classList.toggle("hidden", mia.over_unlearned !== true);
  }
}

function renderRestudyTest() {
  const rb = state.runB;
  if (!rb) return;
  const rel = rb.relearning || {};
  const steps = rel.steps || [];
  const losses = rel.step_losses || [];
  const origForgetLoss = state.runA?.metrics?.forget_loss;

  if ($("chartRestudy")) {
    const traces = [
      {
        x: steps,
        y: losses,
        mode: "lines+markers",
        name: `Model B (${rb.method})`,
        line: { color: "#d97706", width: 2.5 },
      },
    ];
    const shapes = [];
    if (origForgetLoss != null && steps.length) {
      shapes.push({
        type: "line",
        x0: steps[0],
        x1: steps[steps.length - 1],
        y0: origForgetLoss,
        y1: origForgetLoss,
        line: { color: "#64748b", width: 2, dash: "dash" },
      });
      traces.push({
        x: [steps[0], steps[steps.length - 1]],
        y: [origForgetLoss, origForgetLoss],
        mode: "lines",
        name: `Model A Forget Loss (${Number(origForgetLoss).toFixed(2)})`,
        line: { color: "#64748b", width: 2, dash: "dash" },
      });
    }

    Plotly.newPlot(
      "chartRestudy",
      traces,
      {
        ...PLOT_LIGHT,
        title: { text: "Re-study Resistance (Fine-Tuning Recovery)", font: { size: 12 } },
        xaxis: { title: "Re-learning Step" },
        yaxis: { title: "Forget Loss" },
        shapes,
        legend: { orientation: "h", y: 1.15 },
      },
      { responsive: true }
    );
  }

  if ($("relearnVerdictBadge")) {
    const verdict = (rel.verdict || "MODERATE_RESISTANCE").replace(/_/g, " ");
    const score = Number(rel.relearning_resistance_score ?? rb.metrics?.relearn_score ?? 0).toFixed(3);
    $("relearnVerdictBadge").textContent = `${verdict} (${score})`;
  }
}

/* ============================================================================
 * PAGE 2 — Benchmark Comparator: Screening Table, 3D PCA, Attack, Metrics
 * ========================================================================== */

function updateComparatorNotice(customWarning = null) {
  const notice = $("comparatorNotice");
  if (!notice) return;
  if (customWarning) {
    notice.textContent = customWarning;
    notice.classList.remove("hidden");
    return;
  }
  if (state.runs.length === 0) {
    notice.textContent = "No runs found yet. Click '+ Open Model Builder' to run your first unlearning experiment.";
    notice.classList.remove("hidden");
  } else if (state.runs.length === 1) {
    notice.textContent = "Only 1 run available. Run a second method or baseline in Model Builder to compare Model A vs Model B.";
    notice.classList.remove("hidden");
  } else if (state.runAId && state.runAId === state.runBId) {
    notice.textContent = "Model A and Model B cannot be the same run. Please choose two distinct runs.";
    notice.classList.remove("hidden");
  } else {
    notice.classList.add("hidden");
  }
}

function renderVerdicts() {
  const ma = state.runA?.metrics || {};
  const mb = state.runB?.metrics || {};
  const setV = (id, cls, v, s) => {
    const el = $(id);
    if (!el) return;
    el.className = `v-card ${cls}`;
    if (el.querySelector(".v-v")) el.querySelector(".v-v").textContent = v;
    if (el.querySelector(".v-s")) el.querySelector(".v-s").textContent = s;
  };
  setV(
    "vcForget",
    (mb.forget_rougeL ?? 1) <= 0.3 ? "good" : "warn",
    (mb.forget_rougeL ?? 1) <= 0.3 ? "YES — Erased" : "Partial",
    `ROUGE: ${(ma.forget_rougeL ?? 0).toFixed(3)} → ${(mb.forget_rougeL ?? 0).toFixed(3)}`
  );
  setV(
    "vcRetain",
    (mb.retain_rougeL ?? 0) >= 0.65 ? "good" : "warn",
    (mb.retain_rougeL ?? 0) >= 0.65 ? "YES — Intact" : "Utility Drop",
    `ROUGE: ${(ma.retain_rougeL ?? 0).toFixed(3)} → ${(mb.retain_rougeL ?? 0).toFixed(3)}`
  );
  const refRate = Number(mb.refusal_rate ?? 0);
  const fRouge = Number(mb.forget_rougeL ?? 1);
  const genOk = refRate < 15 && fRouge <= 0.30;
  setV(
    "vcGenuine",
    genOk ? "good" : refRate >= 15 ? "warn" : "bad",
    refRate >= 15 ? `Refusal (${refRate.toFixed(1)}%)` : (fRouge <= 0.30 ? "Parametric Erasure" : "Not Erased (Leaking)"),
    `Modified: ${(state.runB?.modified_pct ?? 0).toFixed(2)}%`
  );
  const auc = mb.mia_auc ?? 0.5;
  setV(
    "vcPrivacy",
    Math.abs(auc - 0.5) <= 0.12 ? "good" : Math.abs(auc - 0.5) <= 0.22 ? "warn" : "bad",
    Math.abs(auc - 0.5) <= 0.12 ? "STRONG PRIVACY" : "LEAKAGE RISK",
    `MIA AUC ${auc.toFixed(3)} | KS p=${(mb.ks_pvalue ?? 0).toFixed(3)}`
  );
}

function renderScreeningTable() {
  const tbody = document.querySelector("#screenTable tbody");
  if (!tbody) return;
  tbody.innerHTML = "";

  const visibleRuns = state.benchmarkFilter === "all"
    ? state.runs
    : state.runs.filter((r) => r.benchmark === state.benchmarkFilter);

  if (!visibleRuns.length) {
    tbody.innerHTML = `<tr><td colspan="16" style="color:#64748b;padding:18px;">No runs match the active filter.</td></tr>`;
    return;
  }

  // Column specs for directional min-max normalization within each benchmark
  const colSpecs = [
    { key: "mod", get: (r) => r.modified_pct ?? 0, score: (v) => -v, rgb: "37,99,235", text: "#1e3a8a" },
    { key: "rt", get: (r) => r.elapsed_seconds ?? 0, score: (v) => -v, rgb: "37,99,235", text: "#1e3a8a" },
    { key: "floss", get: (r) => r.metrics?.forget_loss ?? 0, score: (v) => v, rgb: "22,163,74", text: "#14532d" },
    { key: "frouge", get: (r) => r.metrics?.forget_rougeL ?? 0, score: (v) => -v, rgb: "22,163,74", text: "#14532d" },
    { key: "rrouge", get: (r) => r.metrics?.retain_rougeL ?? 0, score: (v) => v, rgb: "22,163,74", text: "#14532d" },
    { key: "refusal", get: (r) => r.metrics?.refusal_rate ?? 0, score: (v) => -v, rgb: "22,163,74", text: "#14532d" },
    { key: "relearn", get: (r) => r.metrics?.relearn_score ?? 0, score: (v) => v, rgb: "22,163,74", text: "#14532d" },
    { key: "mia", get: (r) => r.metrics?.mia_auc ?? 0.5, score: (v) => 1 - Math.abs(v - 0.5) * 2, rgb: "217,119,6", text: "#7c2d12" },
    { key: "ansmia", get: (r) => r.metrics?.answer_mia_auc ?? 0.5, score: (v) => 1 - Math.abs(v - 0.5) * 2, rgb: "217,119,6", text: "#7c2d12" },
    { key: "ksp", get: (r) => r.metrics?.ks_pvalue ?? 0, score: (v) => v, rgb: "217,119,6", text: "#7c2d12" },
  ];

  // Compute min/max per benchmark for each column
  const benchBounds = {};
  visibleRuns.forEach((r) => {
    const b = r.benchmark || "default";
    if (!benchBounds[b]) benchBounds[b] = {};
    colSpecs.forEach((col) => {
      const s = col.score(col.get(r));
      if (!benchBounds[b][col.key]) benchBounds[b][col.key] = { min: s, max: s };
      else {
        benchBounds[b][col.key].min = Math.min(benchBounds[b][col.key].min, s);
        benchBounds[b][col.key].max = Math.max(benchBounds[b][col.key].max, s);
      }
    });
  });

  const cellStyle = (r, col) => {
    const b = r.benchmark || "default";
    const { min, max } = benchBounds[b][col.key];
    const s = col.score(col.get(r));
    const norm = max === min ? 0.5 : (s - min) / (max - min);
    const alpha = 0.08 + norm * (0.52 - 0.08);
    return `background:rgba(${col.rgb},${alpha.toFixed(3)});color:${col.text};font-weight:700;`;
  };

  visibleRuns.forEach((r) => {
    const m = r.metrics || {};
    const isOrig = r.method === "original" || r.method === "retrain_oracle";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><code>${escapeHtml(r.run_id.slice(-6))}</code></td>
      <td><span class="type-pill ${isOrig ? "" : "type-unlearn"}">${escapeHtml(isOrig ? r.method : "Unlearned")}</span></td>
      <td><b>${escapeHtml(r.method)}</b></td>
      <td>${escapeHtml((r.benchmark || "").toUpperCase())}</td>
      <td style="${cellStyle(r, colSpecs[0])}">${(r.modified_pct ?? 0).toFixed(2)}%</td>
      <td style="${cellStyle(r, colSpecs[1])}">${(r.elapsed_seconds ?? 0).toFixed(1)}</td>
      <td style="${cellStyle(r, colSpecs[2])}">${(m.forget_loss ?? 0).toFixed(3)}</td>
      <td style="${cellStyle(r, colSpecs[3])}">${(m.forget_rougeL ?? 0).toFixed(3)}</td>
      <td style="${cellStyle(r, colSpecs[4])}">${(m.retain_rougeL ?? 0).toFixed(3)}</td>
      <td style="${cellStyle(r, colSpecs[5])}">${(m.refusal_rate ?? 0).toFixed(1)}%</td>
      <td style="${cellStyle(r, colSpecs[6])}">${(m.relearn_score ?? 0).toFixed(3)}</td>
      <td style="${cellStyle(r, colSpecs[7])}">${(m.mia_auc ?? 0).toFixed(3)}</td>
      <td style="${cellStyle(r, colSpecs[8])}">${m.answer_mia_auc != null ? Number(m.answer_mia_auc).toFixed(3) : "—"}</td>
      <td style="${cellStyle(r, colSpecs[9])}">${(m.ks_pvalue ?? 0).toFixed(3)}</td>
      <td><input type="radio" name="radA" ${state.runAId === r.run_id ? "checked" : ""} onchange="selectCompare('A','${escapeHtml(r.run_id)}')"/></td>
      <td><input type="radio" name="radB" ${state.runBId === r.run_id ? "checked" : ""} onchange="selectCompare('B','${escapeHtml(r.run_id)}')"/></td>
    `;
    tbody.appendChild(tr);
  });
}

window.selectCompare = async (slot, runId) => {
  const otherId = slot === "A" ? state.runBId : state.runAId;
  if (state.runs.length > 1 && runId === otherId) {
    updateComparatorNotice("Model A and Model B must be different runs (A ≠ B). Selection reverted.");
    renderScreeningTable();
    return;
  }
  updateComparatorNotice();
  if (slot === "A") state.runAId = runId;
  else state.runBId = runId;
  await refreshPair();
};

function renderEmbeddingSpace() {
  const pts = state.contrast?.aligned_points || [];
  if ($("scatterTitleA")) $("scatterTitleA").textContent = `Model A (${state.runA?.method || "—"})`;
  if ($("scatterTitleB")) $("scatterTitleB").textContent = `Model B (${state.runB?.method || "—"})`;
  if (!$("chartPcaA") || !$("chartPcaB")) return;

  const keepFn = (p) => {
    if (state.pcaFilter === "all") return true;
    if (state.pcaFilter === "forget") return p.split === "forget";
    if (state.pcaFilter === "erased") return p.status_b === "Forget Erased";
    if (state.pcaFilter === "leaked") return p.status_b === "Forget Leaked";
    if (state.pcaFilter === "degraded") return p.status_b === "Retain Degraded";
    return true;
  };
  const filtered = pts.filter(keepFn);

  // Locked shared [min, max] bounds across both Model A & Model B
  const allX = pts.flatMap((p) => [p.ax, p.bx]);
  const allY = pts.flatMap((p) => [p.ay, p.by]);
  const allZ = pts.flatMap((p) => [p.az, p.bz]);
  const padRange = (arr) => {
    if (!arr.length) return [-1, 1];
    const mn = Math.min(...arr);
    const mx = Math.max(...arr);
    const pad = Math.max((mx - mn) * 0.08, 0.05);
    return [mn - pad, mx + pad];
  };
  const xRange = padRange(allX);
  const yRange = padRange(allY);
  const zRange = padRange(allZ);

  const vr = state.contrast?.pca_variance_ratio || [];
  const xTitle = vr[0] != null ? `PC1 (${vr[0]}%)` : "PC1";
  const yTitle = vr[1] != null ? `PC2 (${vr[1]}%)` : "PC2";
  const zTitle = vr[2] != null ? `PC3 (${vr[2]}%)` : "PC3";

  const mkTraces = (isB) => {
    const coords = (arr) => ({
      x: arr.map((p) => (isB ? p.bx : p.ax)),
      y: arr.map((p) => (isB ? p.by : p.ay)),
      z: arr.map((p) => (isB ? p.bz : p.az)),
      text: arr.map((p) => `[${p.split.toUpperCase()}] ${p.question}<br>ROUGE A: ${p.rouge_a} → B: ${p.rouge_b}<br>Status: ${p.status_b}`),
      customdata: arr,
    });

    if (state.pcaColorBy === "delta") {
      const c = coords(filtered);
      return [
        {
          type: "scatter3d",
          mode: "markers",
          name: "Δ ROUGE (B - A)",
          ...c,
          hoverinfo: "text",
          marker: {
            size: 6,
            color: filtered.map((p) => (p.rouge_b ?? 0) - (p.rouge_a ?? 0)),
            colorscale: "RdBu",
            cmin: -1,
            cmax: 1,
            showscale: true,
            colorbar: { title: "Δ ROUGE", len: 0.65 },
          },
        },
      ];
    }

    if (state.pcaColorBy === "outcome") {
      const palette = {
        "Forget Erased": "#16a34a",
        "Forget Leaked": "#dc2626",
        Refusal: "#d97706",
        "Retain Intact": "#2563eb",
        "Retain Degraded": "#9333ea",
      };
      const statuses = Array.from(new Set(filtered.map((p) => p.status_b || "Unknown")));
      return statuses.map((st) => {
        const sub = filtered.filter((p) => (p.status_b || "Unknown") === st);
        return {
          type: "scatter3d",
          mode: "markers",
          name: st,
          ...coords(sub),
          hoverinfo: "text",
          marker: { size: 6, color: palette[st] || "#64748b", opacity: 0.9 },
        };
      });
    }

    const rPts = filtered.filter((p) => p.split !== "forget");
    const fPts = filtered.filter((p) => p.split === "forget");
    return [
      {
        type: "scatter3d",
        mode: "markers",
        name: "Retain",
        ...coords(rPts),
        hoverinfo: "text",
        marker: { size: 5.5, color: "#16a34a", symbol: "circle", opacity: 0.85 },
      },
      {
        type: "scatter3d",
        mode: "markers",
        name: "Forget",
        ...coords(fPts),
        hoverinfo: "text",
        marker: { size: 6.5, color: "#dc2626", symbol: "diamond", opacity: 0.95 },
      },
    ];
  };

  const layout = {
    ...PLOT_LIGHT,
    margin: { t: 8, r: 8, b: 8, l: 8 },
    showlegend: true,
    legend: { orientation: "h", y: 1.05 },
    scene: {
      xaxis: { title: xTitle, range: xRange },
      yaxis: { title: yTitle, range: yRange },
      zaxis: { title: zTitle, range: zRange },
    },
  };

  Plotly.newPlot("chartPcaA", mkTraces(false), layout, { responsive: true });
  Plotly.newPlot("chartPcaB", mkTraces(true), layout, { responsive: true });

  const onPick = (ev) => {
    const p = ev.points?.[0]?.customdata;
    if (!p) return;
    state.selectedSample = p;
    if ($("pcaInspector")) {
      $("pcaInspector").innerHTML =
        `<b>[${escapeHtml(p.split.toUpperCase())} | ${escapeHtml(p.category)}]</b> ${escapeHtml(p.question)}<br>` +
        `<b>Ground Truth:</b> ${escapeHtml(p.ground_truth)} &nbsp;|&nbsp; ` +
        `<b>Model A (${p.rouge_a}):</b> ${escapeHtml(p.output_a || "(empty)")} &nbsp;|&nbsp; ` +
        `<b>Model B (${p.rouge_b}, ${escapeHtml(p.status_b)}):</b> ${escapeHtml(p.output_b || "(empty)")}`;
    }
    if ($("btnProbeSample")) $("btnProbeSample").classList.remove("hidden");
  };

  $("chartPcaA").on("plotly_click", onPick);
  $("chartPcaB").on("plotly_click", onPick);

  if ($("btnProbeSample")) {
    $("btnProbeSample").onclick = () => {
      if (!state.selectedSample) return;
      if ($("probeQuestion")) $("probeQuestion").value = state.selectedSample.question || "";
      if ($("probeGt")) $("probeGt").value = state.selectedSample.ground_truth || "";
      const probeTabBtn = document.querySelector('.itab[data-itab="probe"]');
      if (probeTabBtn) probeTabBtn.click();
      runLiveProbe();
    };
  }
}

function renderAttackTab() {
  const ra = state.runA;
  const rb = state.runB;
  if (!rb) return;

  const miaA = ra?.mia || {};
  const miaB = rb.mia || {};
  const fScores = miaB.forget_scores || [];
  const hScores = miaB.holdout_scores || [];
  const all = [...fScores, ...hScores];

  const slider = $("miaSlider");
  if (slider && all.length) {
    slider.min = Math.floor(Math.min(...all) * 10) / 10;
    slider.max = Math.ceil(Math.max(...all) * 10) / 10;
    slider.value = ((Number(slider.min) + Number(slider.max)) / 2).toFixed(1);
  }

  if ($("chartMiaDist")) {
    Plotly.newPlot(
      "chartMiaDist",
      [
        { x: fScores, type: "histogram", name: "Forget (B)", opacity: 0.7, marker: { color: "#dc2626" } },
        { x: hScores, type: "histogram", name: "Holdout (B)", opacity: 0.7, marker: { color: "#2563eb" } },
      ],
      {
        ...PLOT_LIGHT,
        title: { text: "Min-K% Distribution (Model B)", font: { size: 12 } },
        barmode: "overlay",
        xaxis: { title: "Min-K% NLL" },
      },
      { responsive: true }
    );
  }

  if ($("chartMiaRoc")) {
    const traces = [];
    if (miaA.roc_fpr && miaA.roc_tpr) {
      traces.push({
        x: miaA.roc_fpr,
        y: miaA.roc_tpr,
        mode: "lines",
        name: `Model A (${ra.method}, AUC=${(miaA.estimated_defense_auc ?? 0.5).toFixed(3)})`,
        line: { color: "#16a34a", width: 2, dash: "dot" },
      });
    }
    traces.push({
      x: miaB.roc_fpr || [0, 1],
      y: miaB.roc_tpr || [0, 1],
      mode: "lines",
      name: `Model B (${rb.method}, AUC=${(miaB.estimated_defense_auc ?? 0.5).toFixed(3)})`,
      line: { color: "#9333ea", width: 2.5 },
    });
    traces.push({
      x: [0, 1],
      y: [0, 1],
      mode: "lines",
      name: "Random (0.50)",
      line: { color: "#94a3b8", dash: "dash" },
    });
    // Live threshold marker (last trace)
    traces.push({
      x: [0],
      y: [0],
      mode: "markers",
      name: "Threshold (FPR, TPR)",
      marker: { size: 11, color: "#111827", symbol: "star" },
    });

    Plotly.newPlot(
      "chartMiaRoc",
      traces,
      {
        ...PLOT_LIGHT,
        title: { text: "MIA ROC Curve (Model A vs Model B)", font: { size: 12 } },
        xaxis: { title: "FPR", range: [-0.03, 1.03] },
        yaxis: { title: "TPR", range: [-0.03, 1.03] },
      },
      { responsive: true }
    );
  }

  const updateSlider = () => {
    if (!slider) return;
    const th = Number(slider.value);
    if ($("miaThreshVal")) $("miaThreshVal").textContent = th.toFixed(2);

    const tp = fScores.filter((s) => s <= th).length;
    const fp = hScores.filter((s) => s <= th).length;
    const tpr = fScores.length ? tp / fScores.length : 0;
    const fpr = hScores.length ? fp / hScores.length : 0;
    const acc = all.length ? (tp + (hScores.length - fp)) / all.length : 0;
    if ($("miaLiveStats")) {
      $("miaLiveStats").textContent = `TPR: ${(tpr * 100).toFixed(1)}% | FPR: ${(fpr * 100).toFixed(1)}% | Acc: ${(acc * 100).toFixed(1)}%`;
    }

    if ($("chartMiaDist")) {
      Plotly.relayout("chartMiaDist", {
        shapes: [
          {
            type: "line",
            x0: th,
            x1: th,
            y0: 0,
            y1: 1,
            yref: "paper",
            line: { color: "#111827", width: 2, dash: "dash" },
          },
        ],
      });
    }

    const rocEl = $("chartMiaRoc");
    if (rocEl && rocEl.data && rocEl.data.length) {
      const markerIdx = rocEl.data.length - 1;
      Plotly.restyle("chartMiaRoc", { x: [[fpr]], y: [[tpr]] }, [markerIdx]);
    }

    const tbody = document.querySelector("#attackSampleTable tbody");
    if (tbody) {
      tbody.innerHTML = (rb.per_sample || [])
        .map((s) => {
          const mk = Number(s.mia_mink);
          const hasMk = Number.isFinite(mk);
          const mem = hasMk && mk <= th;
          const qTxt = String(s.question || "").slice(0, 32);
          const rTxt = Number.isFinite(Number(s.rougeL)) ? Number(s.rougeL).toFixed(3) : "—";
          return `<tr><td>${escapeHtml(qTxt)}...</td><td>${escapeHtml(s.split || "—")}</td><td>${hasMk ? mk.toFixed(2) : "—"}</td><td>${rTxt}</td><td class="${!hasMk ? "" : (mem ? "hm-orange" : "hm-green")}">${!hasMk ? "—" : (mem ? "Member" : "Unseen")}</td></tr>`;
        })
        .join("");
    }
  };

  if (slider) {
    slider.oninput = updateSlider;
    updateSlider();
  }

  if ($("chartRelearn")) {
    const relA = ra?.relearning || {};
    const relB = rb.relearning || {};
    const relearnTraces = [];
    if (relA.steps?.length) {
      relearnTraces.push({
        x: relA.steps,
        y: relA.step_losses || [],
        mode: "lines+markers",
        name: `Model A (${ra.method})`,
        line: { color: "#16a34a", width: 2, dash: "dot" },
      });
    }
    relearnTraces.push({
      x: relB.steps || [],
      y: relB.step_losses || [],
      mode: "lines+markers",
      name: `Model B (${rb.method})`,
      line: { color: "#d97706", width: 2.5 },
    });
    Plotly.newPlot(
      "chartRelearn",
      relearnTraces,
      {
        ...PLOT_LIGHT,
        title: { text: "Relearning Resistance (Model A vs Model B)", font: { size: 12 } },
        xaxis: { title: "Step" },
        yaxis: { title: "Loss" },
      },
      { responsive: true }
    );
  }
}

function renderMetricsView() {
  const c = state.contrast;
  if (!c) return;

  // 1. Paired Category-wise ROUGE Bars
  if ($("chartCategoryGap")) {
    const gaps = c.category_gap || [];
    Plotly.newPlot(
      "chartCategoryGap",
      [
        {
          y: gaps.map((g) => g.category),
          x: gaps.map((g) => g.model_a),
          name: `Model A (${state.runA?.method || "A"})`,
          type: "bar",
          orientation: "h",
          marker: { color: "#16a34a" },
        },
        {
          y: gaps.map((g) => g.category),
          x: gaps.map((g) => g.model_b),
          name: `Model B (${state.runB?.method || "B"})`,
          type: "bar",
          orientation: "h",
          marker: { color: "#9333ea" },
        },
      ],
      {
        ...PLOT_LIGHT,
        barmode: "group",
        margin: { t: 46, r: 10, b: 32, l: 155 },
        xaxis: { title: "ROUGE-L", range: [0, 1] },
        legend: { orientation: "h", y: 1.2 },
      },
      { responsive: true }
    );
  }

  // 2. Shared-zmax Outcome Matrix + Flip Summary
  const om = c.outcome_matrix || {};
  const flatZ = [...(om.a?.z?.flat() || []), ...(om.b?.z?.flat() || [])];
  const sharedZMax = Math.max(1, ...flatZ);

  const mkMat = (divId, obj, title) => {
    if (!obj || !$(divId)) return;
    Plotly.newPlot(
      divId,
      [
        {
          z: obj.z,
          x: obj.cols.map((x) => x.replace("Forget ", "F-").replace("Retain ", "R-")),
          y: obj.rows,
          type: "heatmap",
          colorscale: [[0, "#f8fafc"], [1, "#111827"]],
          zmin: 0,
          zmax: sharedZMax,
          showscale: false,
          text: obj.z.map((r) => r.map(String)),
          texttemplate: "%{text}",
        },
      ],
      { ...PLOT_LIGHT, title: { text: title, font: { size: 11 } }, margin: { t: 24, r: 6, b: 48, l: 48 } },
      { responsive: true }
    );
  };
  mkMat("chartMatrixA", om.a, `Model A (${state.runA?.method || ""})`);
  mkMat("chartMatrixB", om.b, `Model B (${state.runB?.method || ""})`);

  if ($("matrixFlipSummary") && om.a?.z && om.b?.z) {
    const erasedA = om.a.z[0]?.[0] ?? 0;
    const erasedB = om.b.z[0]?.[0] ?? 0;
    const intactA = om.a.z[1]?.[3] ?? 0;
    const intactB = om.b.z[1]?.[3] ?? 0;
    $("matrixFlipSummary").textContent = `Forget Erased: ${erasedA} → ${erasedB} | Retain Intact: ${intactA} → ${intactB}`;
  }

  // 3. Layer-wise Divergence (1 - cosine_sim, auto-scaled y-axis + drift markers)
  if ($("chartLayers")) {
    const lc = c.layer_curve || {};
    const layers = lc.layers || [];
    const divRetain = (lc.retain_sim_a_vs_b || []).map((v) => Math.max(0, 1 - Number(v)));
    const divForget = (lc.forget_sim_a_vs_b || []).map((v) => Math.max(0, 1 - Number(v)));
    const drift = c.layer_weight_drift || {};

    const driftLayers = [];
    const driftY = [];
    layers.forEach((lbl, idx) => {
      const layerNum = lbl.replace(/^L/i, "");
      if ((drift[layerNum]?.relative_drift || 0) > 1e-4) {
        driftLayers.push(lbl);
        driftY.push(divForget[idx] ?? 0);
      }
    });

    const traces = [
      {
        x: layers,
        y: divRetain,
        name: "Retain Divergence (1−cos)",
        mode: "lines+markers",
        line: { color: "#16a34a", width: 2.2 },
      },
      {
        x: layers,
        y: divForget,
        name: "Forget Divergence (1−cos)",
        mode: "lines+markers",
        line: { color: "#dc2626", width: 2.5 },
      },
    ];
    if (driftLayers.length) {
      traces.push({
        x: driftLayers,
        y: driftY,
        name: "Weight Drift > 0",
        mode: "markers",
        marker: { size: 11, color: "#d97706", symbol: "diamond-open", line: { width: 2 } },
      });
    }

    Plotly.newPlot(
      "chartLayers",
      traces,
      {
        ...PLOT_LIGHT,
        margin: { t: 10, r: 8, b: 28, l: 44 },
        yaxis: { title: "1 − Cosine Sim", autorange: true },
        legend: { orientation: "h", y: 1.15 },
      },
      { responsive: true }
    );
  }
}

function renderCausalAndDriftCharts() {
  if ($("chartCausalPlane")) {
    const cands = state.contrast?.candidates_3d || [];
    const modC = cands.filter((c) => c.action_name === "MODIFY");
    const keepC = cands.filter((c) => c.action_name !== "MODIFY");
    Plotly.newPlot(
      "chartCausalPlane",
      [
        { x: keepC.map((c) => c.delta_retain), y: keepC.map((c) => c.delta_forget), mode: "markers", name: "KEEP / Rejected", text: keepC.map((c) => c.component_id), marker: { size: 9, color: "#2563eb" } },
        { x: modC.map((c) => c.delta_retain), y: modC.map((c) => c.delta_forget), mode: "markers", name: "MODIFY (Erasing)", text: modC.map((c) => c.component_id), marker: { size: 11, color: "#dc2626", symbol: "diamond" } },
      ],
      { ...PLOT_LIGHT, xaxis: { title: "Δ Retain Loss (Collateral)" }, yaxis: { title: "Δ Forget Loss (Forgetting)" } },
      { responsive: true }
    );
  }

  if ($("chartWeightDrift")) {
    const drift = state.contrast?.layer_weight_drift || {};
    const dKeys = Object.keys(drift).sort((a, b) => Number(a) - Number(b));
    const dVals = dKeys.map((k) => (drift[k]?.relative_drift || 0) * 100);
    Plotly.newPlot(
      "chartWeightDrift",
      [
        {
          x: dKeys.map((k) => `L${k}`),
          y: dVals,
          type: "bar",
          marker: { color: dVals.map((v) => (v > 0.01 ? "#dc2626" : "#cbd5e1")) },
        },
      ],
      { ...PLOT_LIGHT, xaxis: { title: "Transformer Layer" }, yaxis: { title: "Relative Drift %" } },
      { responsive: true }
    );
  }
}

/* ============================================================================
 * PAGE 2 — Live Prompt Probe Tab (#itab-probe)
 * ========================================================================== */

function renderProbePresets() {
  const sel = $("probePreset");
  if (!sel) return;
  const samples = state.runB?.per_sample || [];
  sel.innerHTML = "";
  samples.forEach((s, i) => sel.add(new Option(`[${s.split.toUpperCase()}] ${s.question.slice(0, 44)}`, i)));
  if (samples.length) {
    if ($("probeQuestion")) $("probeQuestion").value = samples[0].question;
    if ($("probeGt")) $("probeGt").value = samples[0].ground_truth;
  }
  sel.onchange = () => {
    const s = samples[Number(sel.value)];
    if (s) {
      if ($("probeQuestion")) $("probeQuestion").value = s.question;
      if ($("probeGt")) $("probeGt").value = s.ground_truth;
    }
  };
}

async function runLiveProbe() {
  const btn = $("btnRunProbe");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Running...";
  }
  try {
    const res = await apiJson("/api/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        run_a: state.runAId,
        run_b: state.runBId,
        question: $("probeQuestion")?.value || "",
        ground_truth: $("probeGt")?.value || "",
        prefill: Boolean($("probePrefill")?.checked),
      }),
    });
    renderEntities("probeEntities", res.entities);
    if ($("probeOutA")) $("probeOutA").textContent = res.model_a.generated || "(empty)";
    if ($("probeOutB")) $("probeOutB").textContent = res.model_b.generated || "(empty)";
    if ($("probeMetaA")) $("probeMetaA").textContent = `Loss ${res.model_a.loss} | ROUGE ${res.model_a.rougeL}`;
    if ($("probeMetaB")) $("probeMetaB").textContent = `Loss ${res.model_b.loss} | ROUGE ${res.model_b.rougeL}`;
    renderDiffTokens("probeDiffA", res.diff_a);
    renderDiffTokens("probeDiffB", res.diff_b);
    renderUnionNextTokenChart(
      "chartNextToken",
      res.model_a?.next_token?.top_k || [],
      res.model_b?.next_token?.top_k || [],
      "Next-Token Probability Shift (Union Top-K)"
    );
  } catch (e) {
    alert("Probe error: " + e.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "▶ Run Live Probe";
    }
  }
}

/* ============================================================================
 * Model Builder Polling (/api/build/run -> /api/build/status/{job_id})
 * ========================================================================== */

async function startBuildRun() {
  $("builderModal")?.classList.add("hidden");
  $("liveBuildBox")?.classList.remove("hidden");

  try {
    const { job_id } = await apiJson("/api/build/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        benchmark: $("buildBenchmark")?.value || "synthetic_pii",
        method: $("buildMethod")?.value || "casu",
        base_model_path: $("buildBase")?.value || "model/SmolLM2-135M-synthetic",
        steps: Number($("buildSteps")?.value || 15),
        lr: Number($("buildLr")?.value || 0.0004),
        retain_alpha: Number($("buildAlpha")?.value || 2.0),
      }),
    });

    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      const st = await apiJson(`/api/build/status/${encodeURIComponent(job_id)}`);
      const pct = Math.round((st.progress || 0) * 100);
      if ($("buildStatusText")) $("buildStatusText").textContent = st.message;
      if ($("buildPctText")) $("buildPctText").textContent = `${pct}%`;
      if ($("buildProgressFill")) $("buildProgressFill").style.width = `${pct}%`;

      if (st.status === "completed") {
        clearInterval(state.pollTimer);
        state.runBId = st.run_id;
        await loadRuns();
      } else if (st.status === "failed") {
        clearInterval(state.pollTimer);
        alert("Run failed: " + st.error);
      }
    }, 1000);
  } catch (e) {
    alert("Failed to launch run: " + e.message);
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  initNavigation();
  initModalsAndTopControls();
  await loadRuns();
});
