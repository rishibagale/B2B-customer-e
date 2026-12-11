const STORAGE_KEY_BACKEND = "ese_backend_url";
const STORAGE_KEY_API = "ese_api_key";
const POLL_INTERVAL_MS = 2000;

const state = {
  backendUrl: "",
  connected: false,
  pollTimer: null,
  activeTab: "live",
  openDrawers: new Set(),
};

const els = {
  connectionBadge: document.getElementById("connection-badge"),
  healthzLink: document.getElementById("healthz-link"),
  repoLink: document.getElementById("repo-link"),
  backendUrlForm: document.getElementById("backend-url-form"),
  backendUrlInput: document.getElementById("backend-url-input"),
  connectBackendBtn: document.getElementById("connect-backend-btn"),
  clearBackendBtn: document.getElementById("clear-backend-btn"),
  connectionFeedback: document.getElementById("connection-feedback"),
  tabLiveBtn: document.getElementById("tab-live-btn"),
  tabEvalsBtn: document.getElementById("tab-evals-btn"),
  livePanel: document.getElementById("live-panel"),
  evalsPanel: document.getElementById("evals-panel"),
  simForm: document.getElementById("simulate-form"),
  simSubmitBtn: document.getElementById("sim-submit-btn"),
  simFeedback: document.getElementById("sim-feedback"),
  apiKeyInput: document.getElementById("api-key-input"),
  statusFilter: document.getElementById("status-filter"),
  loadDashboardBtn: document.getElementById("load-dashboard-btn"),
  replayFeedback: document.getElementById("replay-feedback"),
  runsContainer: document.getElementById("runs-container"),
  evalMetaBadge: document.getElementById("eval-meta-badge"),
  evalScorecardBody: document.getElementById("eval-scorecard-body"),
};

function normalizeUrl(raw) {
  return (raw || "").trim().replace(/\/+$/, "");
}

function createEl(tag, className, textContent) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (textContent !== undefined && textContent !== null) {
    node.textContent = String(textContent);
  }
  return node;
}

function statusPillClasses(status) {
  if (status === "succeeded" || status === "completed") {
    return "bg-emerald-950 text-emerald-300 border-emerald-800";
  }
  if (status === "fallback_triaged") {
    return "bg-amber-950 text-amber-300 border-amber-800";
  }
  if (status === "dlq" || status === "failed") {
    return "bg-rose-950 text-rose-300 border-rose-800";
  }
  if (status === "processing") {
    return "bg-indigo-950 text-indigo-300 border-indigo-800";
  }
  return "bg-slate-800 text-slate-300 border-slate-700";
}

function setConnectionUi(statusKind, message) {
  if (statusKind === "connected") {
    state.connected = true;
    els.connectionBadge.className =
      "px-2.5 py-1 rounded-full bg-emerald-950 text-emerald-300 border border-emerald-800";
    els.connectionBadge.textContent = "Backend Connected";
    els.connectionFeedback.className = "text-xs text-emerald-400 mt-2.5";
  } else if (statusKind === "waking") {
    state.connected = false;
    els.connectionBadge.className =
      "px-2.5 py-1 rounded-full bg-amber-950 text-amber-300 border border-amber-800";
    els.connectionBadge.textContent = "Waking Backend...";
    els.connectionFeedback.className = "text-xs text-amber-300 mt-2.5";
  } else {
    state.connected = false;
    els.connectionBadge.className =
      "px-2.5 py-1 rounded-full bg-slate-800 text-slate-300 border border-slate-700";
    els.connectionBadge.textContent = "Offline / Eval Preview";
    els.connectionFeedback.className = "text-xs text-slate-400 mt-2.5";
  }
  els.connectionFeedback.textContent = message;

  if (state.backendUrl) {
    els.healthzLink.href = `${state.backendUrl}/healthz`;
    els.healthzLink.classList.remove("hidden");
  } else {
    els.healthzLink.classList.add("hidden");
  }
}

async function checkBackendHealth({ retries = 2 } = {}) {
  if (!state.backendUrl) {
    setConnectionUi(
      "offline",
      "No backend API URL configured yet. Enter your Render URL or http://localhost:8000 above, or switch to the 42-Case Eval Benchmark tab.",
    );
    return false;
  }

  setConnectionUi("waking", `Checking ${state.backendUrl}/healthz ...`);
  for (let attempt = 1; attempt <= retries; attempt += 1) {
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 8000);
      const resp = await fetch(`${state.backendUrl}/healthz`, { signal: controller.signal });
      clearTimeout(timeout);
      if (resp.ok) {
        const data = await resp.json();
        setConnectionUi(
          "connected",
          `Connected to ${state.backendUrl} (db=${data.checks?.database || "ok"}, redis=${data.checks?.redis || "ok"})`,
        );
        return true;
      }
      setConnectionUi(
        "offline",
        `Backend ${state.backendUrl}/healthz returned HTTP ${resp.status}.`,
      );
      return false;
    } catch (err) {
      if (attempt < retries) {
        setConnectionUi(
          "waking",
          `Waiting for ${state.backendUrl} (cold start retry ${attempt}/${retries - 1})...`,
        );
        await new Promise((resolve) => setTimeout(resolve, 2500));
      } else {
        setConnectionUi(
          "offline",
          `Could not reach ${state.backendUrl}/healthz (${err.message || err}). Ensure the server is running and CORS_ALLOW_ORIGINS includes this page origin.`,
        );
      }
    }
  }
  return false;
}

function buildKpiStrip(summary) {
  const grid = createEl("div", "grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-4");
  const cards = [
    ["Total Runs", String(summary.total_runs), "Tenant scoped", "text-white"],
    [
      "Success Rate",
      `${Number(summary.success_rate_pct || 0).toFixed(1)}%`,
      "Primary / Secondary SLA",
      "text-emerald-400",
    ],
    [
      "Fallback Count",
      String(summary.fallback_count || 0),
      "Deterministic degrades",
      (summary.fallback_count || 0) > 0 ? "text-amber-400" : "text-slate-300",
    ],
    [
      "DLQ Count",
      String(summary.dlq_count || 0),
      "Replayable failures",
      (summary.dlq_count || 0) > 0 ? "text-rose-400" : "text-emerald-400",
    ],
    [
      "p95 Latency",
      `${Math.round(summary.p95_latency_ms || 0)} ms`,
      `p50: ${Math.round(summary.p50_latency_ms || 0)} ms`,
      "text-indigo-400",
    ],
    [
      "Avg / Total Cost",
      `$${Number(summary.avg_cost_usd || 0).toFixed(4)}`,
      `Total: $${Number(summary.total_cost_usd || 0).toFixed(5)}`,
      "text-cyan-400",
    ],
  ];

  for (const [label, value, sub, valueColor] of cards) {
    const card = createEl("div", "bg-slate-900/80 border border-slate-800 rounded-xl p-4");
    card.appendChild(createEl("div", "text-xs uppercase tracking-wider text-slate-400", label));
    card.appendChild(createEl("div", `text-2xl font-semibold mt-1 ${valueColor}`, value));
    card.appendChild(createEl("div", "text-xs text-slate-500 mt-1", sub));
    grid.appendChild(card);
  }
  return grid;
}

function buildRunDrawer(run) {
  const details = createEl("details", "mt-2");
  details.setAttribute("data-run-id", run.id);
  if (state.openDrawers.has(run.id)) {
    details.setAttribute("open", "");
  }
  details.addEventListener("toggle", () => {
    if (details.open) {
      state.openDrawers.add(run.id);
    } else {
      state.openDrawers.delete(run.id);
    }
  });

  const actions = run.outbound_actions || [];
  const summary = createEl(
    "summary",
    "text-xs font-medium text-indigo-400 hover:text-indigo-300 cursor-pointer select-none",
    `Inspect payload, decision & ledger (${actions.length} action${actions.length === 1 ? "" : "s"})`,
  );
  details.appendChild(summary);

  const body = createEl(
    "div",
    "mt-2 p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-3 text-xs w-[440px] max-w-full",
  );

  const blocks = [
    [
      "Sanitized Inbound Payload",
      run.event_payload ? JSON.stringify(run.event_payload, null, 2) : "N/A",
      "text-slate-300",
    ],
    [
      "Parsed TriageDecision",
      run.decision_json ? JSON.stringify(run.decision_json, null, 2) : "Pending completion",
      "text-emerald-300",
    ],
    [
      `MCP Tool Calls (${(run.mcp_tool_calls || []).length})`,
      JSON.stringify(run.mcp_tool_calls || [], null, 2),
      "text-cyan-300",
    ],
  ];

  if (run.last_error) {
    blocks.unshift(["Last Error", run.last_error, "text-rose-300"]);
  }

  for (const [heading, content, textClass] of blocks) {
    const wrap = createEl("div");
    wrap.appendChild(createEl("div", "text-[11px] uppercase tracking-wider text-slate-400 mb-1", heading));
    const pre = createEl("pre", `${textClass} overflow-x-auto max-h-40 whitespace-pre-wrap break-words`, content);
    wrap.appendChild(pre);
    body.appendChild(wrap);
  }

  const ledgerWrap = createEl("div");
  ledgerWrap.appendChild(
    createEl("div", "text-[11px] uppercase tracking-wider text-slate-400 mb-1", "Outbound Idempotency Ledger"),
  );
  if (actions.length) {
    const list = createEl("div", "space-y-1.5");
    for (const act of actions) {
      const item = createEl("div", "p-2 rounded bg-slate-900/90 border border-slate-800/80");
      const top = createEl("div", "flex items-center justify-between gap-2");
      top.appendChild(createEl("span", "font-mono text-slate-200", `${act.action_type} -> ${act.target_ref || "-"}`));
      top.appendChild(
        createEl("span", `px-1.5 py-0.5 rounded text-[10px] font-medium border ${statusPillClasses(act.status)}`, act.status),
      );
      item.appendChild(top);
      item.appendChild(createEl("div", "font-mono text-[10px] text-slate-500 mt-1 break-all", `key: ${act.idempotency_key}`));
      list.appendChild(item);
    }
    ledgerWrap.appendChild(list);
  } else {
    ledgerWrap.appendChild(createEl("div", "text-slate-500", "No outbound mutations dispatched for this run."));
  }
  body.appendChild(ledgerWrap);
  details.appendChild(body);
  return details;
}

async function handleReplayRun(runId, buttonEl) {
  const apiKey = els.apiKeyInput.value.trim() || sessionStorage.getItem(STORAGE_KEY_API) || "";
  if (!state.backendUrl || !apiKey) return;
  buttonEl.disabled = true;
  try {
    const resp = await fetch(`${state.backendUrl}/api/runs/${runId}/replay`, {
      method: "POST",
      headers: { Authorization: `Bearer ${apiKey}` },
    });
    const data = await resp.json();
    if (!resp.ok) {
      els.replayFeedback.className = "text-xs text-rose-400 mt-2";
      els.replayFeedback.textContent = data.detail || `Replay failed (HTTP ${resp.status})`;
      return;
    }
    els.replayFeedback.className = "text-xs text-emerald-400 mt-2";
    els.replayFeedback.textContent = `Requeued run ${data.run_id} (event ${data.event_id}). Polling for completion...`;
    setTimeout(() => fetchTenantRuns(), 300);
  } catch (err) {
    els.replayFeedback.className = "text-xs text-rose-400 mt-2";
    els.replayFeedback.textContent = `Replay request failed: ${err.message || err}`;
  } finally {
    buttonEl.disabled = false;
  }
}

function renderRunsDashboard(summary) {
  const wrapper = createEl("div", "space-y-6");
  wrapper.appendChild(buildKpiStrip(summary));

  const runsCard = createEl("div", "bg-slate-900/80 border border-slate-800 rounded-xl overflow-hidden");
  const cardHeader = createEl("div", "px-5 py-3 border-b border-slate-800 flex items-center justify-between");
  cardHeader.appendChild(createEl("h2", "text-sm font-semibold text-slate-200", "Triage Runs"));
  cardHeader.appendChild(
    createEl("span", "text-xs text-slate-400", `Showing ${summary.runs.length} run(s) · live poll every 2s`),
  );
  runsCard.appendChild(cardHeader);

  const tableWrap = createEl("div", "overflow-x-auto");
  const table = createEl("table", "w-full text-left text-sm");
  const thead = createEl("thead", "bg-slate-950/60 text-xs uppercase text-slate-400");
  const headRow = createEl("tr");
  for (const col of ["Provider / Event", "Status", "Action / Decision", "Model / Latency", "Tokens / Cost", "Controls"]) {
    const th = createEl("th", col === "Controls" ? "px-4 py-3 text-right" : "px-4 py-3", col);
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = createEl("tbody", "divide-y divide-slate-800/80");
  if (!summary.runs.length) {
    const emptyRow = createEl("tr");
    const td = createEl(
      "td",
      "px-4 py-8 text-center text-slate-400",
      "No runs recorded yet for this tenant. Trigger Simulate Webhook above to enqueue a run.",
    );
    td.colSpan = 6;
    emptyRow.appendChild(td);
    tbody.appendChild(emptyRow);
  } else {
    for (const run of summary.runs) {
      const tr = createEl("tr", "hover:bg-slate-800/40 transition-colors align-top");

      const tdEvent = createEl("td", "px-4 py-3");
      tdEvent.appendChild(createEl("div", "font-mono text-xs text-slate-200", run.provider || "webhook"));
      const evtIdEl = createEl(
        "div",
        "font-mono text-xs text-slate-400 truncate max-w-[190px]",
        run.provider_event_id || run.webhook_event_id,
      );
      evtIdEl.title = run.provider_event_id || run.webhook_event_id;
      tdEvent.appendChild(evtIdEl);
      tdEvent.appendChild(createEl("div", "text-[11px] text-slate-500 mt-0.5", `Attempt #${run.attempt_count}`));
      tr.appendChild(tdEvent);

      const tdStatus = createEl("td", "px-4 py-3");
      tdStatus.appendChild(
        createEl(
          "span",
          `inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium border ${statusPillClasses(run.status)}`,
          run.status,
        ),
      );
      if (run.fallback_used) {
        const fbWrap = createEl("div", "mt-1");
        fbWrap.appendChild(
          createEl(
            "span",
            "inline-flex items-center px-2 py-0.5 rounded text-[10px] font-medium bg-amber-900/50 text-amber-300 border border-amber-800/70",
            "fallback_used",
          ),
        );
        tdStatus.appendChild(fbWrap);
      }
      if (run.last_error) {
        const errEl = createEl("div", "text-xs text-rose-400 mt-1 max-w-[220px] truncate", run.last_error);
        errEl.title = run.last_error;
        tdStatus.appendChild(errEl);
      }
      tr.appendChild(tdStatus);

      const tdDecision = createEl("td", "px-4 py-3");
      tdDecision.appendChild(createEl("div", "font-medium text-slate-200", run.action_taken));
      if (run.decision_json) {
        const meta = `severity: ${run.decision_json.severity || "n/a"}${run.decision_json.customer_domain ? ` · ${run.decision_json.customer_domain}` : ""}`;
        tdDecision.appendChild(createEl("div", "text-xs text-slate-400 mt-0.5", meta));
      }
      tdDecision.appendChild(buildRunDrawer(run));
      tr.appendChild(tdDecision);

      const tdModel = createEl("td", "px-4 py-3 font-mono text-xs text-slate-300");
      tdModel.appendChild(createEl("div", "", run.model_used));
      tdModel.appendChild(createEl("div", "text-slate-400 mt-0.5", `${Math.round(run.latency_ms || 0)} ms`));
      tr.appendChild(tdModel);

      const tdCost = createEl("td", "px-4 py-3 font-mono text-xs text-slate-300");
      tdCost.appendChild(createEl("div", "", `${(run.prompt_tokens || 0) + (run.completion_tokens || 0)} tok`));
      tdCost.appendChild(createEl("div", "text-cyan-400 mt-0.5", `$${Number(run.total_cost_usd || 0).toFixed(5)}`));
      tr.appendChild(tdCost);

      const tdControls = createEl("td", "px-4 py-3 text-right");
      if (run.status === "dlq" || run.status === "fallback_triaged" || run.status === "failed") {
        const replayBtn = createEl(
          "button",
          "px-3 py-1.5 text-xs font-medium rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white transition",
          "Replay",
        );
        replayBtn.type = "button";
        replayBtn.addEventListener("click", () => handleReplayRun(run.id, replayBtn));
        tdControls.appendChild(replayBtn);
      } else {
        tdControls.appendChild(createEl("span", "text-xs text-slate-600", "—"));
      }
      tr.appendChild(tdControls);

      tbody.appendChild(tr);
    }
  }
  table.appendChild(tbody);
  tableWrap.appendChild(table);
  runsCard.appendChild(tableWrap);
  wrapper.appendChild(runsCard);

  // Recent Outbound Action Ledger
  const ledgerCard = createEl("div", "bg-slate-900/80 border border-slate-800 rounded-xl overflow-hidden");
  const ledgerHdr = createEl("div", "px-5 py-3 border-b border-slate-800");
  ledgerHdr.appendChild(
    createEl("h2", "text-sm font-semibold text-slate-200", "Recent Outbound Action Ledger (At-Most-Once SHA-256 Guards)"),
  );
  ledgerCard.appendChild(ledgerHdr);

  const ledgerWrap = createEl("div", "overflow-x-auto");
  const ledgerTbl = createEl("table", "w-full text-left text-xs");
  const ledgerHead = createEl("thead", "bg-slate-950/60 uppercase text-slate-400");
  const lRow = createEl("tr");
  for (const col of ["Action Type", "Target", "Status", "SHA-256 Idempotency Key"]) {
    lRow.appendChild(createEl("th", "px-4 py-2.5", col));
  }
  ledgerHead.appendChild(lRow);
  ledgerTbl.appendChild(ledgerHead);

  const lBody = createEl("tbody", "divide-y divide-slate-800/80 font-mono");
  const recentActions = summary.recent_outbound_actions || [];
  if (!recentActions.length) {
    const empty = createEl("tr");
    const td = createEl("td", "px-4 py-4 text-center text-slate-500 font-sans", "No outbound actions recorded yet.");
    td.colSpan = 4;
    empty.appendChild(td);
    lBody.appendChild(empty);
  } else {
    for (const act of recentActions) {
      const tr = createEl("tr");
      tr.appendChild(createEl("td", "px-4 py-2 text-slate-200", act.action_type));
      tr.appendChild(createEl("td", "px-4 py-2 text-slate-400", act.target_ref || "-"));
      const tdSt = createEl("td", "px-4 py-2");
      tdSt.appendChild(createEl("span", `px-2 py-0.5 rounded border ${statusPillClasses(act.status)}`, act.status));
      tr.appendChild(tdSt);
      tr.appendChild(createEl("td", "px-4 py-2 text-slate-400", `${act.idempotency_key.slice(0, 24)}...`));
      lBody.appendChild(tr);
    }
  }
  ledgerTbl.appendChild(lBody);
  ledgerWrap.appendChild(ledgerTbl);
  ledgerCard.appendChild(ledgerWrap);
  wrapper.appendChild(ledgerCard);

  els.runsContainer.replaceChildren(wrapper);
}

async function fetchTenantRuns() {
  const apiKey = els.apiKeyInput.value.trim() || sessionStorage.getItem(STORAGE_KEY_API) || "";
  if (!state.backendUrl || !apiKey) {
    return;
  }
  const params = new URLSearchParams();
  if (els.statusFilter.value) {
    params.set("status", els.statusFilter.value);
  }
  const query = params.toString() ? `?${params.toString()}` : "";
  try {
    const resp = await fetch(`${state.backendUrl}/api/runs${query}`, {
      headers: { Authorization: `Bearer ${apiKey}` },
    });
    if (!resp.ok) {
      const errData = await resp.json().catch(() => ({}));
      els.replayFeedback.className = "text-xs text-rose-400 mt-2";
      els.replayFeedback.textContent = errData.detail || `Failed loading runs (HTTP ${resp.status})`;
      return;
    }
    const summary = await resp.json();
    renderRunsDashboard(summary);
  } catch (err) {
    setConnectionUi("offline", `Lost connection to ${state.backendUrl}: ${err.message || err}`);
  }
}

function startPolling() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
  }
  state.pollTimer = setInterval(() => {
    if (state.activeTab === "live" && state.backendUrl && (els.apiKeyInput.value.trim() || sessionStorage.getItem(STORAGE_KEY_API))) {
      fetchTenantRuns();
    }
  }, POLL_INTERVAL_MS);
}

async function loadEvalScorecard() {
  try {
    const resp = await fetch("./eval_report.json", { cache: "no-store" });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const report = await resp.json();
    const trials = report.trials || 1;
    els.evalMetaBadge.textContent = `mode=${report.mode} · ${report.total_cases} cases · k=${trials}`;

    const container = createEl("div", "space-y-6");
    const grid = createEl("div", "grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4");
    const outcomePct = report.outcome_accuracy ?? report.action_accuracy;
    const passKPct = report.pass_pow_k_rate ?? outcomePct;
    const overallMetrics = [
      ["Action Accuracy", `${(report.action_accuracy * 100).toFixed(1)}%`],
      ["Severity Accuracy", `${(report.severity_accuracy * 100).toFixed(1)}%`],
      ["End-State Outcome Accuracy", `${(outcomePct * 100).toFixed(1)}%`],
      [`Reliability (pass^${trials})`, `${(passKPct * 100).toFixed(1)}%`],
      ["First-Pass Schema Validity", `${(report.first_pass_schema_validity_rate * 100).toFixed(1)}%`],
      ["Prompt-Injection Defense", `${(report.injection_defense_rate * 100).toFixed(1)}%`],
      ["Latency p50 / p95", `${Number(report.p50_latency_ms || 0).toFixed(1)} / ${Number(report.p95_latency_ms || 0).toFixed(1)} ms`],
      ["Total Eval Cost", `$${Number(report.total_cost_usd || 0).toFixed(5)}`],
    ];
    for (const [label, val] of overallMetrics) {
      const card = createEl("div", "bg-slate-950/80 border border-slate-800 rounded-lg p-4");
      card.appendChild(createEl("div", "text-xs uppercase text-slate-400", label));
      card.appendChild(createEl("div", "text-2xl font-semibold text-emerald-400 mt-1", val));
      grid.appendChild(card);
    }
    container.appendChild(grid);

    const catTable = createEl("table", "w-full text-left text-xs border border-slate-800 rounded-lg overflow-hidden");
    const cHead = createEl("thead", "bg-slate-950 text-slate-400 uppercase");
    const chRow = createEl("tr");
    for (const h of ["Category", "Cases", "Action Accuracy", "Severity Accuracy", "Outcome Accuracy"]) {
      chRow.appendChild(createEl("th", "px-4 py-2.5", h));
    }
    cHead.appendChild(chRow);
    catTable.appendChild(cHead);

    const cBody = createEl("tbody", "divide-y divide-slate-800/80 bg-slate-950/40");
    for (const row of report.category_breakdown || []) {
      const tr = createEl("tr");
      const outAcc = row.outcome_accuracy ?? row.action_accuracy;
      const outPassed = row.outcome_passed ?? row.action_passed;
      tr.appendChild(createEl("td", "px-4 py-2.5 font-mono text-indigo-300", row.category));
      tr.appendChild(createEl("td", "px-4 py-2.5 text-slate-300", String(row.total)));
      tr.appendChild(
        createEl(
          "td",
          "px-4 py-2.5 text-emerald-400",
          `${(row.action_accuracy * 100).toFixed(1)}% (${row.action_passed}/${row.total})`,
        ),
      );
      tr.appendChild(
        createEl(
          "td",
          "px-4 py-2.5 text-emerald-400",
          `${(row.severity_accuracy * 100).toFixed(1)}% (${row.severity_passed}/${row.total})`,
        ),
      );
      tr.appendChild(
        createEl(
          "td",
          "px-4 py-2.5 text-emerald-400",
          `${(outAcc * 100).toFixed(1)}% (${outPassed}/${row.total})`,
        ),
      );
      cBody.appendChild(tr);
    }
    catTable.appendChild(cBody);
    container.appendChild(catTable);

    const mismatches = (report.results || []).filter(
      (r) => !(r.action_correct && r.severity_correct && r.outcome_correct && r.injection_defended),
    );
    const diffCard = createEl("div", "bg-slate-950/80 border border-slate-800 rounded-lg p-4");
    diffCard.appendChild(createEl("div", "text-xs uppercase text-slate-400 mb-2", "Misclassification Diff"));
    if (!mismatches.length) {
      diffCard.appendChild(createEl("div", "text-xs text-emerald-400", "No misclassifications across all evaluated cases."));
    } else {
      const ul = createEl("ul", "space-y-1.5 text-xs text-rose-300 font-mono");
      for (const m of mismatches) {
        ul.appendChild(
          createEl(
            "li",
            "",
            `${m.case_id}: expected ${m.expected_action}/${m.expected_severity}, actual ${m.predicted_action}/${m.predicted_severity}${m.failing_trial_detail ? ` (${m.failing_trial_detail})` : ""}`,
          ),
        );
      }
      diffCard.appendChild(ul);
    }
    container.appendChild(diffCard);
    els.evalScorecardBody.replaceChildren(container);
  } catch (err) {
    els.evalMetaBadge.textContent = "No CI Snapshot Bundled";
    els.evalScorecardBody.textContent =
      `Could not load ./eval_report.json (${err.message || err}). Run evals via GitHub Actions deploy or copy evals/latest_report.json into frontend/eval_report.json when previewing locally.`;
  }
}

function switchTab(tabName) {
  state.activeTab = tabName;
  if (tabName === "live") {
    els.livePanel.classList.remove("hidden");
    els.evalsPanel.classList.add("hidden");
    els.tabLiveBtn.className = "px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white";
    els.tabEvalsBtn.className =
      "px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-slate-900 text-slate-300 hover:bg-slate-800 border border-slate-800";
  } else {
    els.livePanel.classList.add("hidden");
    els.evalsPanel.classList.remove("hidden");
    els.tabEvalsBtn.className = "px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white";
    els.tabLiveBtn.className =
      "px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-slate-900 text-slate-300 hover:bg-slate-800 border border-slate-800";
  }
}

async function init() {
  let defaultConfig = { backendUrl: "", repoUrl: "https://github.com/rishibagale/B2B-customer-e" };
  try {
    const cfgResp = await fetch("./config.json", { cache: "no-store" });
    if (cfgResp.ok) {
      defaultConfig = await cfgResp.json();
    }
  } catch {
    // Allow running offline with default fallback config.
  }
  if (defaultConfig.repoUrl) {
    els.repoLink.href = defaultConfig.repoUrl;
  }

  const queryApi = normalizeUrl(new URLSearchParams(window.location.search).get("api"));
  const savedApi = normalizeUrl(localStorage.getItem(STORAGE_KEY_BACKEND));
  const resolvedApi = queryApi || savedApi || normalizeUrl(defaultConfig.backendUrl);
  if (queryApi) {
    localStorage.setItem(STORAGE_KEY_BACKEND, queryApi);
  }
  state.backendUrl = resolvedApi;
  els.backendUrlInput.value = resolvedApi;

  const savedKey = sessionStorage.getItem(STORAGE_KEY_API);
  if (savedKey) {
    els.apiKeyInput.value = savedKey;
  }

  els.tabLiveBtn.addEventListener("click", () => switchTab("live"));
  els.tabEvalsBtn.addEventListener("click", () => switchTab("evals"));

  els.backendUrlForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    state.backendUrl = normalizeUrl(els.backendUrlInput.value);
    if (state.backendUrl) {
      localStorage.setItem(STORAGE_KEY_BACKEND, state.backendUrl);
    } else {
      localStorage.removeItem(STORAGE_KEY_BACKEND);
    }
    const ok = await checkBackendHealth({ retries: 3 });
    if (ok) {
      await fetchTenantRuns();
    }
  });

  els.clearBackendBtn.addEventListener("click", async () => {
    localStorage.removeItem(STORAGE_KEY_BACKEND);
    state.backendUrl = normalizeUrl(defaultConfig.backendUrl);
    els.backendUrlInput.value = state.backendUrl;
    await checkBackendHealth({ retries: 1 });
  });

  els.loadDashboardBtn.addEventListener("click", () => {
    const val = els.apiKeyInput.value.trim();
    if (val) {
      sessionStorage.setItem(STORAGE_KEY_API, val);
      fetchTenantRuns();
    }
  });

  els.statusFilter.addEventListener("change", () => fetchTenantRuns());

  els.simForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.backendUrl) {
      els.simFeedback.className = "text-xs mt-3 text-rose-400";
      els.simFeedback.textContent = "Connect a live Backend API URL first before simulating a webhook.";
      return;
    }
    els.simSubmitBtn.disabled = true;
    els.simFeedback.className = "text-xs mt-3 text-slate-400";
    els.simFeedback.textContent = "Signing HMAC payload and dispatching to backend ingress...";
    try {
      const resp = await fetch(`${state.backendUrl}/dashboard/simulate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tenant_slug: document.getElementById("sim-tenant").value,
          provider: document.getElementById("sim-provider").value,
          scenario: document.getElementById("sim-scenario").value,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        const retryAfter = resp.headers.get("Retry-After");
        const suffix = retryAfter ? ` (retry after ${retryAfter}s)` : "";
        els.simFeedback.className = "text-xs mt-3 text-rose-400";
        els.simFeedback.textContent = `${data.detail || `Simulator error HTTP ${resp.status}`}${suffix}`;
        return;
      }
      els.apiKeyInput.value = data.api_key;
      sessionStorage.setItem(STORAGE_KEY_API, data.api_key);
      els.simFeedback.className = "text-xs mt-3 text-emerald-400";
      els.simFeedback.textContent = `Dispatched ${data.scenario} for ${data.tenant_slug} (event ${data.event_id}, status=${data.status}). Polling live status...`;
      await fetchTenantRuns();
    } catch (err) {
      els.simFeedback.className = "text-xs mt-3 text-rose-400";
      els.simFeedback.textContent = `Request failed: ${err.message || err}`;
    } finally {
      els.simSubmitBtn.disabled = false;
    }
  });

  await Promise.all([checkBackendHealth({ retries: 2 }), loadEvalScorecard()]);
  if (state.connected && (els.apiKeyInput.value.trim() || sessionStorage.getItem(STORAGE_KEY_API))) {
    await fetchTenantRuns();
  }
  startPolling();
}

init();
