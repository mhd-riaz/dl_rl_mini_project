"use strict";

const TOPIC_COLORS = ["#2563eb", "#0891b2", "#059669", "#d97706", "#7c3aed", "#dc2626"];

let appState = null;

function setStatus(text, busy = false) {
  const el = document.getElementById("global-status");
  const txt = document.getElementById("status-text");
  txt.textContent = text;
  el.classList.toggle("busy", busy);
}

/* Accessible Tabs */
function initTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function selectTab(tab) {
    tabs.forEach((t) => t.setAttribute("aria-selected", t === tab ? "true" : "false"));
    const targetId = tab.getAttribute("aria-controls") || `panel-${tab.id.replace("tab-", "")}`;
    panels.forEach((p) => {
      p.hidden = p.id !== targetId;
    });
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        const next = tabs[(idx + 1) % tabs.length];
        next.focus();
        selectTab(next);
      } else if (e.key === "ArrowLeft") {
        const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
        prev.focus();
        selectTab(prev);
      }
    });
  });
}

/* Bind range sliders to <output> */
function bindSliderOutput(inputId, outputId, decimals = 2) {
  const inp = document.getElementById(inputId);
  const out = document.getElementById(outputId);
  if (!inp || !out) return;
  const update = () => {
    out.textContent = decimals === 0 ? String(inp.value) : Number(inp.value).toFixed(decimals);
  };
  inp.addEventListener("input", update);
  update();
}

function buildTopicSliders(topics) {
  const container = document.getElementById("topic-sliders");
  container.innerHTML = "";
  topics.forEach((t) => {
    const row = document.createElement("div");
    row.className = "slider-row";
    row.innerHTML = `
      <div class="slider-label-row">
        <label for="slider-T${t.id}">${t.code}: ${t.name}</label>
        <output id="val-T${t.id}">0.25</output>
      </div>
      <input type="range" id="slider-T${t.id}" min="0.05" max="0.95" step="0.05" value="0.25" />
    `;
    container.appendChild(row);
    bindSliderOutput(`slider-T${t.id}`, `val-T${t.id}`, 2);
  });
}

function applyArchetypePreset(archKey) {
  if (!appState || !appState.archetypes[archKey]) return;
  const prof = appState.archetypes[archKey];
  appState.topics.forEach((t) => {
    const inp = document.getElementById(`slider-T${t.id}`);
    const out = document.getElementById(`val-T${t.id}`);
    const v = Number(prof[`init_T${t.id}`]).toFixed(2);
    inp.value = v;
    out.textContent = v;
  });
  document.getElementById("study-hours").value = Number(prof.study_hours_per_week).toFixed(1);
  document.getElementById("study-hours-val").textContent = Number(prof.study_hours_per_week).toFixed(1);
  document.getElementById("engagement-rate").value = Number(prof.engagement_rate).toFixed(2);
  document.getElementById("engagement-rate-val").textContent = Number(prof.engagement_rate).toFixed(2);
  document.getElementById("learning-pace").value = Number(prof.learning_pace).toFixed(2);
  document.getElementById("learning-pace-val").textContent = Number(prof.learning_pace).toFixed(2);
}

function getLearnerPayload() {
  const payload = {
    archetype: document.getElementById("archetype-select").value,
    study_hours_per_week: Number(document.getElementById("study-hours").value),
    engagement_rate: Number(document.getElementById("engagement-rate").value),
    learning_pace: Number(document.getElementById("learning-pace").value),
    practice_completion_rate: Math.min(1.0, Number(document.getElementById("engagement-rate").value) * 0.95),
  };
  appState.topics.forEach((t) => {
    payload[`init_T${t.id}`] = Number(document.getElementById(`slider-T${t.id}`).value);
  });
  return payload;
}

/* SVG Line Chart Helper */
function renderLineChartSVG(containerId, seriesList, options = {}) {
  const container = document.getElementById(containerId);
  const width = options.width || 620;
  const height = options.height || 260;
  const padL = 48, padR = 18, padT = 20, padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const allVals = seriesList.flatMap((s) => s.values);
  const yMin = options.yMin !== undefined ? options.yMin : Math.min(...allVals);
  const yMax = options.yMax !== undefined ? options.yMax : Math.max(...allVals);
  const ySpan = Math.max(1e-6, yMax - yMin);
  const maxLen = Math.max(...seriesList.map((s) => s.values.length), 2);

  const xPos = (i, len) => padL + (i / Math.max(1, len - 1)) * plotW;
  const yPos = (v) => padT + plotH - ((v - yMin) / ySpan) * plotH;

  let gridLines = "";
  for (let g = 0; g <= 4; g++) {
    const val = yMin + (g / 4) * ySpan;
    const y = yPos(val);
    gridLines += `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1" />
      <text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#64748b">${val.toFixed(2)}</text>
    `;
  }

  let thresholdSvg = "";
  if (options.thresholdY !== undefined) {
    const ty = yPos(options.thresholdY);
    thresholdSvg = `
      <line x1="${padL}" y1="${ty.toFixed(1)}" x2="${width - padR}" y2="${ty.toFixed(1)}" stroke="#0f172a" stroke-dasharray="5,4" stroke-width="1.4" />
      <text x="${width - padR - 4}" y="${(ty - 5).toFixed(1)}" text-anchor="end" font-size="10" font-weight="700" fill="#0f172a">Goal (${options.thresholdY.toFixed(2)})</text>
    `;
  }

  let pathsSvg = "";
  seriesList.forEach((s) => {
    if (!s.values.length) return;
    const pts = s.values.map((v, idx) => `${xPos(idx, s.values.length).toFixed(1)},${yPos(v).toFixed(1)}`).join(" ");
    const dash = s.dashed ? 'stroke-dasharray="5,4"' : "";
    pathsSvg += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2.2}" ${dash} points="${pts}" />`;
  });

  const legendItems = seriesList
    .map(
      (s, idx) => `
      <span style="display:inline-flex;align-items:center;gap:5px;font-size:11px;color:#334155;margin-right:12px;">
        <span style="display:inline-block;width:12px;height:3px;background:${s.color};"></span>${s.label}
      </span>`
    )
    .join("");

  container.innerHTML = `
    <div style="margin-bottom:6px;display:flex;flex-wrap:wrap;gap:4px;">${legendItems}</div>
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${options.ariaLabel || 'Chart'}">
      ${gridLines}
      ${thresholdSvg}
      <line x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}" stroke="#94a3b8" stroke-width="1" />
      ${pathsSvg}
      <text x="${padL + plotW / 2}" y="${height - 6}" text-anchor="middle" font-size="11" fill="#475569">${options.xLabel || "Step"}</text>
    </svg>
  `;
}

/* Curriculum Prerequisite DAG SVG */
function renderCurriculumDAG(finalMastery) {
  const container = document.getElementById("dag-container");
  const coords = [
    { id: 0, x: 75, y: 120 },
    { id: 1, x: 205, y: 60 },
    { id: 2, x: 205, y: 180 },
    { id: 3, x: 345, y: 180 },
    { id: 4, x: 345, y: 60 },
    { id: 5, x: 485, y: 120 },
  ];

  const edges = [
    [0, 1], [0, 2], [2, 3], [1, 4], [2, 4], [3, 5], [4, 5],
  ];

  const edgeSvg = edges
    .map(([u, v]) => {
      const a = coords[u], b = coords[v];
      return `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#94a3b8" stroke-width="2" marker-end="url(#arrow)" />`;
    })
    .join("");

  const nodeSvg = coords
    .map((c) => {
      const t = appState.topics[c.id];
      const m = finalMastery ? finalMastery[c.id] : 0;
      const fill = m >= 0.80 ? "#d1fae5" : m >= 0.50 ? "#fef3c7" : "#fee2e2";
      const stroke = m >= 0.80 ? "#059669" : m >= 0.50 ? "#d97706" : "#dc2626";
      return `
        <g transform="translate(${c.x}, ${c.y})">
          <rect x="-46" y="-26" width="92" height="52" rx="10" fill="${fill}" stroke="${stroke}" stroke-width="2" />
          <text x="0" y="-5" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">${t.code}</text>
          <text x="0" y="13" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">${(m * 100).toFixed(0)}%</text>
        </g>
      `;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 560 240" role="img" aria-label="Curriculum Prerequisite DAG">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="27" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
        </marker>
      </defs>
      ${edgeSvg}
      ${nodeSvg}
    </svg>
  `;
}

function renderDemoResults(rollouts) {
  const activeKey = document.getElementById("policy-select").value;
  const active = rollouts[activeKey] || rollouts.q_learning_decay;

  // KPI cards
  document.getElementById("kpi-policy").textContent = active.policy;
  const compEl = document.getElementById("kpi-completed");
  compEl.textContent = active.completed ? "Completed (100%)" : "Incomplete";
  compEl.style.color = active.completed ? "#059669" : "#e11d48";
  document.getElementById("kpi-steps").textContent = `${active.total_steps} steps`;
  document.getElementById("kpi-return").textContent = active.total_return.toFixed(2);
  document.getElementById("kpi-violations").textContent = String(active.prereq_violations);

  // ANN Readiness Diagnostic Bars
  const barsContainer = document.getElementById("ann-readiness-bars");
  barsContainer.innerHTML = "";
  appState.topics.forEach((t, i) => {
    const r = active.init_ann_readiness[i];
    const pct = Math.round(r * 100);
    const color = r >= 0.70 ? "#059669" : r >= 0.45 ? "#d97706" : "#e11d48";
    const badge = r >= 0.70 ? "High Readiness" : r >= 0.45 ? "Developing" : "Prereq Gap";
    const item = document.createElement("div");
    item.className = "readiness-item";
    item.innerHTML = `
      <div class="readiness-top">
        <span>${t.code}: ${t.name}</span>
        <span style="color:${color}">${pct}% (${badge})</span>
      </div>
      <div class="progress-track">
        <div class="progress-fill" style="width:${pct}%;background:${color};"></div>
      </div>
    `;
    barsContainer.appendChild(item);
  });

  // Curriculum DAG
  renderCurriculumDAG(active.final_mastery);

  // Trajectory Chart
  const series = appState.topics.map((t, i) => ({
    label: `${t.code}: ${t.name.split(" ")[0]}`,
    color: TOPIC_COLORS[i],
    values: [active.init_mastery[i], ...active.trajectory.map((s) => s.mastery_snapshot[i])],
  }));
  renderLineChartSVG("trajectory-chart", series, {
    yMin: 0,
    yMax: 1.02,
    thresholdY: Number(document.getElementById("rl-threshold")?.value || 0.80),
    xLabel: "Recommendation Step",
    ariaLabel: "Topic mastery trajectory over recommended steps",
  });

  // Same-Learner Comparison Table
  const compBody = document.getElementById("same-learner-table-body");
  compBody.innerHTML = "";
  const order = ["q_learning_decay", "q_learning_fixed", "value_iteration", "heuristic", "random"];
  order.forEach((k) => {
    const r = rollouts[k];
    if (!r) return;
    const meanFinal = (r.final_mastery.reduce((a, b) => a + b, 0) / r.final_mastery.length) * 100;
    const tr = document.createElement("tr");
    if (k === activeKey) tr.className = "highlight-row";
    tr.innerHTML = `
      <td>${r.policy}</td>
      <td><span class="pill ${r.completed ? "pill-emerald" : "pill-rose"}">${r.completed ? "Yes" : "No"}</span></td>
      <td>${r.total_steps}</td>
      <td>${r.total_return.toFixed(2)}</td>
      <td>${r.prereq_violations}</td>
      <td>${meanFinal.toFixed(1)}%</td>
    `;
    compBody.appendChild(tr);
  });

  // Step-by-step Table
  const stepsBody = document.getElementById("path-steps-body");
  stepsBody.innerHTML = "";
  active.trajectory.forEach((s) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>#${s.step}</td>
      <td><strong>${s.topic_code}</strong> — ${s.topic_name}</td>
      <td><span class="pill ${s.mode.includes("Practice") ? "pill-indigo" : "pill-slate"}">${s.mode}</span></td>
      <td>${s.old_mastery.toFixed(2)} → <strong>${s.new_mastery.toFixed(2)}</strong> (+${s.gain.toFixed(2)})</td>
      <td>${(s.ann_readiness * 100).toFixed(0)}%</td>
      <td>${s.reward >= 0 ? "+" : ""}${s.reward.toFixed(2)}</td>
      <td><span class="pill ${s.prereq_violated ? "pill-rose" : "pill-emerald"}">${s.prereq_violated ? "Prereq Gap" : "On Track"}</span></td>
    `;
    stepsBody.appendChild(tr);
  });
}

/* Render ANN Live Curves & Confusion Matrix */
function renderANNLive(annModelData) {
  if (!annModelData) return;
  const hist = annModelData.history;
  renderLineChartSVG(
    "ann-curves-chart",
    [
      { label: "Val Accuracy", color: "#4f46e5", values: hist.val_accuracy },
      { label: "Train Accuracy", color: "#93c5fd", values: hist.accuracy, dashed: true },
      { label: "Val Loss", color: "#e11d48", values: hist.val_loss },
    ],
    { yMin: 0, yMax: 1.0, xLabel: "Epoch", ariaLabel: "ANN training and validation curves" }
  );

  const m = annModelData.metrics;
  document.getElementById("ann-live-badge").textContent = annModelData.name;
  document.getElementById("ann-acc-badge").textContent = `Test Acc ${(m.test_accuracy * 100).toFixed(1)}%`;

  const cm = annModelData.confusion_matrix;
  const maxVal = Math.max(...cm.flat(), 1);
  const labels = ["Low", "Medium", "High"];
  let cellsHtml = `
    <div class="cm-head"></div>
    <div class="cm-head">Pred: Low</div>
    <div class="cm-head">Pred: Med</div>
    <div class="cm-head">Pred: High</div>
  `;
  cm.forEach((row, rIdx) => {
    cellsHtml += `<div class="cm-head">True: ${labels[rIdx]}</div>`;
    row.forEach((val, cIdx) => {
      const alpha = (0.15 + 0.75 * (val / maxVal)).toFixed(2);
      const bg = rIdx === cIdx ? `rgba(79, 70, 229, ${alpha})` : `rgba(225, 29, 72, ${(0.08 + 0.45 * (val / maxVal)).toFixed(2)})`;
      const fg = val / maxVal > 0.45 && rIdx === cIdx ? "#ffffff" : "#0f172a";
      cellsHtml += `<div class="cm-cell" style="background:${bg};color:${fg};">${val}</div>`;
    });
  });

  document.getElementById("ann-cm-box").innerHTML = `
    <div class="cm-metrics-strip">
      <div class="cm-metric-chip">Train Acc: <strong>${(m.train_accuracy * 100).toFixed(2)}%</strong></div>
      <div class="cm-metric-chip">Val Acc: <strong>${(m.val_accuracy * 100).toFixed(2)}%</strong></div>
      <div class="cm-metric-chip">Test Acc: <strong>${(m.test_accuracy * 100).toFixed(2)}%</strong></div>
      <div class="cm-metric-chip">Macro F1: <strong>${(m.macro_f1 * 100).toFixed(2)}%</strong></div>
      <div class="cm-metric-chip">Overfit Gap: <strong>${(m.overfit_gap * 100).toFixed(2)}%</strong></div>
    </div>
    <div class="cm-grid">${cellsHtml}</div>
  `;
}

function downsample(arr, maxPts = 120) {
  if (!arr || arr.length <= maxPts) return arr || [];
  const step = Math.ceil(arr.length / maxPts);
  const out = [];
  for (let i = 0; i < arr.length; i += step) {
    const slice = arr.slice(i, i + step);
    out.push(slice.reduce((a, b) => a + b, 0) / slice.length);
  }
  return out;
}

function renderRLLive(rlData) {
  if (!rlData) return;
  renderLineChartSVG(
    "rl-reward-chart",
    [
      { label: "Fixed ε (0.20)", color: "#d97706", values: downsample(rlData.q_fixed_rewards, 90) },
      { label: "Decaying ε (1.0 → min)", color: "#059669", values: downsample(rlData.q_decay_rewards, 90) },
    ],
    { xLabel: "Training Progress (Binned Episodes)", ariaLabel: "Fixed vs decaying epsilon rewards" }
  );

  renderLineChartSVG(
    "rl-qconv-chart",
    [
      { label: "Fixed ε Mean max Q", color: "#d97706", values: downsample(rlData.q_fixed_mean_max_q, 90) },
      { label: "Decaying ε Mean max Q", color: "#2563eb", values: downsample(rlData.q_decay_mean_max_q, 90) },
    ],
    { xLabel: "Training Progress (Binned Episodes)", ariaLabel: "Q-value convergence" }
  );

  const rlBody = document.getElementById("rl-bench-body");
  rlBody.innerHTML = "";
  (rlData.evaluation || []).forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${r.policy}</strong></td>
      <td>${r.mean_return.toFixed(2)} ± ${r.std_return.toFixed(2)}</td>
      <td>${r.completion_rate_pct.toFixed(1)}%</td>
      <td>${r.mean_steps.toFixed(1)}</td>
      <td>${r.prereq_violation_rate_pct.toFixed(1)}%</td>
      <td>${r.mean_final_mastery_pct.toFixed(1)}%</td>
    `;
    rlBody.appendChild(tr);
  });
}

function renderANNBenchmarks(annResults) {
  const body = document.getElementById("ann-bench-body");
  body.innerHTML = "";
  (annResults.core_models || []).forEach((m) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${m.name}</strong></td>
      <td>${(m.metrics.train_accuracy * 100).toFixed(2)}%</td>
      <td>${(m.metrics.val_accuracy * 100).toFixed(2)}%</td>
      <td>${(m.metrics.test_accuracy * 100).toFixed(2)}%</td>
      <td>${(m.metrics.macro_f1 * 100).toFixed(2)}%</td>
      <td>${(m.metrics.overfit_gap * 100).toFixed(2)}%</td>
    `;
    body.appendChild(tr);
  });
}

/* API Actions */
async function runDemoSimulation() {
  setStatus("Running ANN readiness & RL path rollout...", true);
  try {
    const res = await fetch("/api/simulate-path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getLearnerPayload()),
    });
    const data = await res.json();
    appState.lastRollouts = data.rollouts;
    renderDemoResults(data.rollouts);
    setStatus("Adaptive path generated successfully");
  } catch (err) {
    setStatus(`Error: ${err.message}`);
  }
}

async function trainANNFromStudio() {
  const btn = document.getElementById("btn-train-ann");
  btn.disabled = true;
  setStatus("Training TensorFlow/Keras ANN with selected hyperparameters...", true);
  try {
    const payload = {
      activation: document.getElementById("ann-activation").value,
      optimizer: document.getElementById("ann-optimizer").value,
      learning_rate: Number(document.getElementById("ann-lr").value),
      batch_size: Number(document.getElementById("ann-batch-size").value),
      epochs: Number(document.getElementById("ann-epochs").value),
      depth_preset: document.getElementById("ann-depth").value,
      initializer: document.getElementById("ann-init").value,
      use_batch_norm: document.getElementById("ann-batchnorm").checked,
      dropout_rate: Number(document.getElementById("ann-dropout").value),
    };
    const res = await fetch("/api/train-ann", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    renderANNLive(data);
    await runDemoSimulation();
    setStatus(`ANN trained & learner path refreshed — Test Acc: ${(data.metrics.test_accuracy * 100).toFixed(2)}%`);
  } catch (err) {
    setStatus(`ANN Training Error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

async function trainRLFromStudio() {
  const btn = document.getElementById("btn-train-rl");
  btn.disabled = true;
  setStatus("Running Value Iteration & Tabular Q-Learning...", true);
  try {
    const payload = {
      gamma: Number(document.getElementById("rl-gamma").value),
      mastery_threshold: Number(document.getElementById("rl-threshold").value),
      max_steps: Number(document.getElementById("rl-max-steps").value),
      fixed_epsilon: Number(document.getElementById("rl-fixed-eps").value),
      epsilon_min: Number(document.getElementById("rl-eps-min").value),
      epsilon_decay: Number(document.getElementById("rl-eps-decay").value),
      alpha: Number(document.getElementById("rl-alpha").value),
      q_episodes: Number(document.getElementById("rl-episodes").value),
    };
    const res = await fetch("/api/train-rl", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    renderRLLive(data);
    await runDemoSimulation();
    setStatus(`RL agents & learner path updated (VI converged in ${data.vi_iterations} iters)`);
  } catch (err) {
    setStatus(`RL Training Error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

async function initApp() {
  initTabs();
  bindSliderOutput("study-hours", "study-hours-val", 1);
  bindSliderOutput("engagement-rate", "engagement-rate-val", 2);
  bindSliderOutput("learning-pace", "learning-pace-val", 2);
  bindSliderOutput("ann-epochs", "ann-epochs-val", 0);
  bindSliderOutput("ann-dropout", "ann-dropout-val", 2);
  bindSliderOutput("rl-gamma", "rl-gamma-val", 2);
  bindSliderOutput("rl-threshold", "rl-threshold-val", 2);
  bindSliderOutput("rl-fixed-eps", "rl-fixed-eps-val", 2);
  bindSliderOutput("rl-alpha", "rl-alpha-val", 2);
  bindSliderOutput("rl-episodes", "rl-episodes-val", 0);
  bindSliderOutput("rl-max-steps", "rl-max-steps-val", 0);

  setStatus("Loading models & benchmarks...", true);
  const res = await fetch("/api/state");
  appState = await res.json();

  buildTopicSliders(appState.topics);
  applyArchetypePreset(document.getElementById("archetype-select").value);

  renderANNBenchmarks(appState.ann_results);
  const tunedModel =
    appState.ann_results.core_models.find((m) => m.name.includes("Tuned")) ||
    appState.ann_results.core_models[0];
  renderANNLive(tunedModel);
  renderRLLive(appState.rl_results);

  document.getElementById("archetype-select").addEventListener("change", (e) => {
    applyArchetypePreset(e.target.value);
    runDemoSimulation();
  });
  document.getElementById("policy-select").addEventListener("change", () => {
    if (appState.lastRollouts) renderDemoResults(appState.lastRollouts);
  });
  document.getElementById("btn-run-demo").addEventListener("click", runDemoSimulation);
  document.getElementById("btn-train-ann").addEventListener("click", trainANNFromStudio);
  document.getElementById("btn-train-rl").addEventListener("click", trainRLFromStudio);

  await runDemoSimulation();
}

initApp();
