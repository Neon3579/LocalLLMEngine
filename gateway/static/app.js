/* LocalLLMEngine Dashboard Client */
(() => {
  "use strict";

  const state = {
    server: null,
    engine: null,
    telemetry: null,
    updater: null,
    devices: [],
    globalDefaults: null,
    models: [],
    loras: [],
    logs: [],
    lastLogId: 0,
    logFilter: "all",
    logSearch: "",
    logPaused: false,
    downloads: [],
    hfRepos: [],
    hfSelectedRepo: null,
    chatHistory: [],
    editingModelId: null,
    settingsTarget: null,
    registryRevision: null,
    settingsRevision: null,
    settingsDirty: false,
    settingsSaving: false,
    jcfg: {
      baseText: "", draft: "", revision: "", ok: true, problems: [], mode: "edit",
      checkTimer: 0, saving: false, conflict: false, error: "",
    },
    ws: null,
    wsRetryMs: 1000,
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function toast(msg, kind = "info") {
    const root = $("#toast-root");
    const el = document.createElement("div");
    el.className = "toast";
    el.dataset.kind = kind;
    el.textContent = msg;
    root.appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  async function api(url, options = {}) {
    const opts = {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    };
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const j = await res.json();
        detail = j.detail || j.error || detail;
      } catch {}
      const error = new Error(typeof detail === "string" ? detail : detail.message || JSON.stringify(detail));
      error.status = res.status;
      throw error;
    }
    return res.json();
  }

  function fmtNum(v, decimals = 1) {
    const n = Number(v || 0);
    return Number.isFinite(n) ? n.toFixed(decimals) : "0.0";
  }

  function fmtBytes(bytes) {
    const b = Number(bytes || 0);
    if (b >= 1024 ** 3) return `${(b / 1024 ** 3).toFixed(2)} GB`;
    if (b >= 1024 ** 2) return `${(b / 1024 ** 2).toFixed(1)} MB`;
    if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`;
    return `${b} B`;
  }

  function fmtEta(sec) {
    if (sec == null || !Number.isFinite(sec) || sec <= 0) return "--";
    if (sec < 60) return `${Math.ceil(sec)}s`;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}m ${s}s`;
  }

  function fmtUptime(sec) {
    const s = Math.floor(Number(sec || 0));
    if (s <= 0) return "0s";
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    if (h > 0) return `${h}h ${m}m`;
    if (m > 0) return `${m}m ${r}s`;
    return `${r}s`;
  }

  /* ===================== Theme Toggle ===================== */
  function initTheme() {
    const saved = localStorage.getItem("lle-theme") || "dark";
    applyTheme(saved);
    $("#btn-theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      localStorage.setItem("lle-theme", next);
      applyTheme(next);
    });
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    $("#theme-icon").textContent = theme === "light" ? "☾" : "☀";
    drawSpeedChart();
  }

  /* ===================== Accessible Tabs ===================== */
  function selectTab(tabEl, focusTab = false) {
    const tabs = $$('[role="tab"]');
    const panels = $$('[role="tabpanel"]');
    for (const t of tabs) {
      const active = t === tabEl;
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
    }
    for (const p of panels) {
      const active = p.id === tabEl.dataset.panel;
      if (active) {
        p.removeAttribute("hidden");
      } else {
        p.hidden = "until-found";
      }
    }
    if (focusTab) tabEl.focus();
    tabEl.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (tabEl.dataset.panel === "panel-monitor") {
      requestAnimationFrame(drawSpeedChart);
    }
  }

  function initTabs() {
    const tabs = $$('[role="tab"]');
    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => selectTab(tab));
      tab.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") {
          e.preventDefault();
          selectTab(tabs[(idx + 1) % tabs.length], true);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          selectTab(tabs[(idx - 1 + tabs.length) % tabs.length], true);
        } else if (e.key === "Home") {
          e.preventDefault();
          selectTab(tabs[0], true);
        } else if (e.key === "End") {
          e.preventDefault();
          selectTab(tabs[tabs.length - 1], true);
        }
      });
    });

    // Sync tab selection if browser Find-in-Page reveals a hidden="until-found" panel
    $$('[role="tabpanel"]').forEach((panel) => {
      panel.addEventListener("beforematch", () => {
        const owner = $(`[data-panel="${panel.id}"]`);
        if (owner) selectTab(owner);
      });
    });
  }

  /* ===================== Native <dialog> Light-Dismiss Fallback ===================== */
  function initDialogFallback() {
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e, dialog) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      for (const dialog of $$('dialog[closedby="any"]')) {
        let pressedOutside = false;
        dialog.addEventListener("pointerdown", (e) => { pressedOutside = outside(e, dialog); });
        dialog.addEventListener("pointerup", (e) => {
          if (pressedOutside && outside(e, dialog)) dialog.close();
        });
      }
    }
  }

  /* ===================== WebSocket Telemetry Stream ===================== */
  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
    state.ws = ws;

    ws.onopen = () => {
      state.wsRetryMs = 1000;
      $("#ws-status").dataset.connected = "true";
    };

    ws.onmessage = (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }

      if (msg.type === "init") {
        state.engine = msg.engine;
        state.telemetry = msg.telemetry;
        state.updater = msg.updater || null;
        state.logs = msg.logs || [];
        state.lastLogId = state.logs.length ? state.logs[state.logs.length - 1].id : 0;
        state.downloads = msg.downloads || [];
        renderTelemetry();
        renderUpdater();
        renderLogsFull();
        renderDownloads();
      } else if (msg.type === "update_status") {
        state.updater = msg.updater;
        renderUpdater();
      } else if (msg.type === "telemetry") {
        state.telemetry = msg.telemetry;
        state.engine = msg.engine;
        renderTelemetry();
      } else if (msg.type === "engine_state") {
        state.engine = msg.engine;
        renderTelemetry();
        refreshModelsAndLoras();
      } else if (msg.type === "logs") {
        if (Array.isArray(msg.entries)) {
          const fresh = msg.entries.filter((e) => (e.id || 0) > state.lastLogId);
          if (fresh.length) {
            state.lastLogId = fresh[fresh.length - 1].id;
            state.logs.push(...fresh);
            if (state.logs.length > 2500) state.logs.splice(0, state.logs.length - 2500);
            if (!state.logPaused) appendLogEntries(fresh);
          }
        }
      } else if (msg.type === "request_done") {
        if (state.telemetry && msg.record) {
          state.telemetry.recent_requests = [...(state.telemetry.recent_requests || []), msg.record].slice(-30);
          renderRecentRequests();
        }
      } else if (msg.type === "hf_downloads") {
        state.downloads = msg.downloads || [];
        renderDownloads();
      } else if (msg.type === "registry_updated") {
        refreshModelsAndLoras();
      }
    };

    ws.onclose = () => {
      $("#ws-status").dataset.connected = "false";
      setTimeout(connectWS, state.wsRetryMs);
      state.wsRetryMs = Math.min(state.wsRetryMs * 1.5, 8000);
    };

    ws.onerror = () => ws.close();
  }

  /* ===================== Telemetry & KPI Rendering ===================== */
  function renderEngineHeader() {
    const eng = state.engine;
    if (!eng) return;

    const dot = $("#status-dot");
    dot.dataset.status = eng.status || "stopped";
    const statusMap = {
      ready: "READY",
      loading: "LOADING…",
      switching: "SWITCHING…",
      stopped: "STOPPED",
      error: "ERROR",
    };
    $("#status-badge").textContent = statusMap[eng.status] || eng.status;

    $("#eng-reload-required").hidden = !eng.reload_required;
    const selected = $("#quick-model-select").value;
    const quickLoad = $("#btn-quick-load");
    quickLoad.textContent = selected === eng.current_model_id && eng.reload_required ? "재로드" : "전환";
    quickLoad.disabled = !selected || ["loading", "switching"].includes(eng.status);
    updateSettingsStatus();

    // Active LoRA strip in tabbar
    const strip = $("#active-lora-strip");
    const activeLoras = (eng.loaded_loras || []).filter((l) => l.enabled && Number(l.scale) !== 0);
    if (activeLoras.length) {
      strip.innerHTML = activeLoras
        .map((l) => `<span class="badge badge-violet">LoRA: ${esc(l.lora_id)} ×${fmtNum(l.scale, 2)}</span>`)
        .join("");
    } else {
      strip.innerHTML = "";
    }

    // Engine info card
    $("#eng-model-name").textContent = eng.target_model_id || eng.current_model_id || "없음";
    $("#eng-model-name").title = eng.target_model_id || eng.current_model_id || "";
    $("#engine-uptime").textContent = eng.status === "ready" ? `UP ${fmtUptime(eng.uptime_s)}` : eng.status.toUpperCase();
    $("#eng-load-pid").textContent = eng.pid
      ? `${(eng.load_time_ms / 1000).toFixed(2)}s · PID ${eng.pid}`
      : "-";
    $("#eng-loras-summary").textContent = activeLoras.length
      ? activeLoras.map((l) => `${l.lora_id} (${fmtNum(l.scale, 2)})`).join(", ")
      : "없음";
    $("#engine-meta-sub").textContent = eng.last_error
      ? `오류: ${eng.last_error}`
      : eng.binary_path
        ? eng.binary_path.split(/[\\/]/).slice(-2).join("/")
        : "llama-server 미감지";
  }

  function renderTelemetry() {
    renderEngineHeader();
    const t = state.telemetry;
    if (!t) return;

    const live = t.live || {};
    const sum = t.summary || {};
    const gpu = t.gpu || {};
    const ready = state.engine?.status === "ready";
    const hw = ready ? (t.engine_hw || {}) : {};

    const prefillDisplay = live.prefill_active && live.prefill_tps > 0
      ? live.prefill_tps
      : (sum.last_prefill_tps || live.prefill_tps || 0);
    const decodeDisplay = live.decode_active && live.decode_tps > 0
      ? live.decode_tps
      : (sum.last_decode_tps || live.decode_tps || 0);

    // Topbar pills
    $("#top-prefill").textContent = fmtNum(prefillDisplay, 1);
    $("#top-decode").textContent = fmtNum(decodeDisplay, 1);
    const vUsedGb = (gpu.vram_used_mb || 0) / 1024;
    const vTotGb = (gpu.vram_total_mb || 16384) / 1024;
    $("#top-vram").textContent = `${vUsedGb.toFixed(1)} / ${vTotGb.toFixed(1)}`;
    $("#top-gpu-util").textContent = `${Math.round(gpu.gpu_util_pct || 0)}%`;
    $("#top-gpu-temp").textContent = gpu.available ? `${Math.round(gpu.temp_c || 0)}°C` : "--°C";

    // Active requests badge
    const reqChip = $("#chip-active-reqs");
    if (live.active_requests > 0) {
      reqChip.hidden = false;
      reqChip.textContent = `${live.active_requests} active`;
    } else {
      reqChip.hidden = true;
    }

    // KPI cards
    $("#kpi-prefill-val").textContent = fmtNum(prefillDisplay, 1);
    $("#kpi-prefill-avg").textContent = fmtNum(sum.avg_prefill_tps, 1);
    $("#kpi-prefill-peak").textContent = fmtNum(sum.peak_prefill_tps, 1);
    $("#kpi-prefill-state").textContent = live.prefill_active ? "PROCESSING" : "READY";

    const pWrap = $("#prefill-progress-wrap");
    if (live.prefill_active) {
      pWrap.hidden = false;
      const pct = Math.round((live.prefill_progress || 0) * 100);
      $("#prefill-progress").value = pct;
      $("#prefill-progress-label").textContent = `${live.prefill_tokens || 0} tok (${pct}%)`;
    } else {
      pWrap.hidden = true;
    }

    $("#kpi-decode-val").textContent = fmtNum(decodeDisplay, 1);
    $("#kpi-decode-avg").textContent = fmtNum(sum.avg_decode_tps, 1);
    $("#kpi-decode-peak").textContent = fmtNum(sum.peak_decode_tps, 1);
    $("#kpi-decode-state").textContent = live.decode_active ? "STREAMING" : "READY";

    $("#kpi-ttft-val").textContent = Math.round(sum.last_ttft_ms || 0);
    $("#kpi-req-count").textContent = `${sum.total_requests || 0} reqs`;
    $("#kpi-cache-hit").textContent = `${fmtNum(sum.avg_cache_hit_ratio, 1)}%`;
    $("#kpi-total-gen").textContent = (sum.total_generated_tokens || 0).toLocaleString();

    $("#kpi-gpu-name").textContent = gpu.available ? gpu.name : "GPU Telemetry N/A";
    $("#kpi-gpu-power").textContent = gpu.available ? `${Math.round(gpu.power_w || 0)}W` : "--";
    $("#kpi-vram-val").textContent = vUsedGb.toFixed(2);
    $("#kpi-vram-total").textContent = `/ ${vTotGb.toFixed(1)} GB`;
    $("#vram-progress").value = Math.min(100, Math.round(gpu.vram_pct || 0));
    $("#kpi-gpu-util").textContent = `${Math.round(gpu.gpu_util_pct || 0)}%`;
    $("#kpi-gpu-temp").textContent = `${Math.round(gpu.temp_c || 0)}°C`;
    $("#kpi-kv-ratio").textContent = `${fmtNum(hw.kv_cache_ratio, 1)}%`;

    const ac = ready && state.engine.active_config;
    if (ac) {
      $("#eng-layers").textContent = `FA:${ac.flash_attn} · KV:${ac.cache_type_k}/${ac.cache_type_v} · ${ac.quantization}`;
      $("#eng-vram-split").textContent = `${Number(ac.ctx_size || 0).toLocaleString()} ctx · ${ac.parallel_slots} slot${ac.kv_unified ? " (KVU)" : ""}`;
    } else {
      $("#eng-layers").textContent = hw.offloaded_layers || "-";
      $("#eng-vram-split").textContent = hw.vram_model_mb > 0
        ? `${(hw.vram_model_mb / 1024).toFixed(2)}G / ${(hw.vram_kv_mb / 1024).toFixed(2)}G`
        : "-";
    }

    $("#total-tokens-summary").textContent =
      `Prompt ${(sum.total_prompt_tokens || 0).toLocaleString()} · Cached ${(sum.total_cached_tokens || 0).toLocaleString()} · Generated ${(sum.total_generated_tokens || 0).toLocaleString()}`;

    // Slots
    const slotsEl = $("#slots-list");
    const slots = ready ? (t.slots || []) : [];
    if (!slots.length) {
      slotsEl.innerHTML = `<div class="empty-inline">활성 슬롯 없음 (모델 로드 시 표시)</div>`;
    } else {
      slotsEl.innerHTML = slots
        .map((s) => {
          const pct = s.n_ctx > 0 ? Math.min(100, Math.round((s.n_past / s.n_ctx) * 100)) : 0;
          return `
            <div class="slot-row mono" data-busy="${s.is_processing}">
              <span>Slot #${s.id}</span>
              <span class="badge ${s.is_processing ? "badge-emerald" : ""}">${s.is_processing ? "RUNNING" : "IDLE"}</span>
              <span>${(s.n_past || 0).toLocaleString()} / ${(s.n_ctx || 0).toLocaleString()} (${pct}%)</span>
            </div>
          `;
        })
        .join("");
    }

    renderRecentRequests();
    drawSpeedChart();
  }

  function renderRecentRequests() {
    const tbody = $("#recent-requests-body");
    const list = (state.telemetry && state.telemetry.recent_requests) || [];
    if (!list.length) return;

    tbody.innerHTML = [...list]
      .reverse()
      .map((r) => `
        <tr>
          <td>${esc(r.ts)}</td>
          <td title="${esc(r.model)}">${esc(r.model.length > 34 ? r.model.slice(0, 34) + "…" : r.model)}</td>
          <td>${esc(r.endpoint)} ${r.stream ? '<span class="badge badge-sky">SSE</span>' : ""}</td>
          <td class="num">${(r.prompt_tokens || 0).toLocaleString()}</td>
          <td class="num">${(r.cached_tokens || 0).toLocaleString()} (${fmtNum(r.cache_hit_ratio, 0)}%)</td>
          <td class="num">${(r.generated_tokens || 0).toLocaleString()}</td>
          <td class="num accent-sky"><b>${fmtNum(r.prefill_tps, 1)}</b></td>
          <td class="num accent-emerald"><b>${fmtNum(r.decode_tps, 1)}</b></td>
          <td class="num">${Math.round(r.ttft_ms || 0)} ms</td>
          <td class="num">${(Number(r.total_ms || 0) / 1000).toFixed(2)}s</td>
        </tr>
      `)
      .join("");
  }

  /* ===================== HTML5 Canvas Dual-Series Chart ===================== */
  function drawSpeedChart() {
    const canvas = $("#speed-chart");
    if (!canvas || !canvas.offsetParent) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);

    const W = rect.width;
    const H = rect.height;
    const pad = { top: 18, right: 54, bottom: 26, left: 54 };
    const cw = W - pad.left - pad.right;
    const ch = H - pad.top - pad.bottom;

    const isLight = document.documentElement.dataset.theme === "light";
    const cBorder = isLight ? "#d7dfe9" : "#232d42";
    const cMuted = isLight ? "#526075" : "#8b9bb4";
    const cSky = isLight ? "#0284c7" : "#38bdf8";
    const cEmerald = isLight ? "#059669" : "#10b981";

    ctx.clearRect(0, 0, W, H);

    const series = (state.telemetry && state.telemetry.series) || [];

    // Grid lines
    ctx.strokeStyle = cBorder;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (ch * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + cw, y);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    if (!series.length) {
      ctx.fillStyle = cMuted;
      ctx.font = "12px var(--font-mono), monospace";
      ctx.textAlign = "center";
      ctx.fillText("추론 요청이 실행되면 Prefill (좌축) / Decode (우축) 속도가 실시간으로 그려집니다.", W / 2, H / 2);
      return;
    }

    const maxPre = Math.max(100, ...series.map((d) => Number(d.prefill_tps || 0))) * 1.15;
    const maxDec = Math.max(20, ...series.map((d) => Number(d.decode_tps || 0))) * 1.15;

    // Axis labels
    ctx.font = "11px Consolas, monospace";
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (ch * i) / 4;
      const frac = 1 - i / 4;
      ctx.fillStyle = cSky;
      ctx.textAlign = "right";
      ctx.fillText(`${Math.round(maxPre * frac)}`, pad.left - 8, y + 4);
      ctx.fillStyle = cEmerald;
      ctx.textAlign = "left";
      ctx.fillText(`${Math.round(maxDec * frac)}`, pad.left + cw + 8, y + 4);
    }

    const xAt = (idx) => series.length === 1
      ? pad.left + cw / 2
      : pad.left + (cw * idx) / (series.length - 1);

    function drawLine(key, maxVal, color) {
      ctx.beginPath();
      series.forEach((pt, idx) => {
        const x = xAt(idx);
        const y = pad.top + ch * (1 - Math.min(1, Number(pt[key] || 0) / maxVal));
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Points
      ctx.fillStyle = color;
      series.forEach((pt, idx) => {
        const x = xAt(idx);
        const y = pad.top + ch * (1 - Math.min(1, Number(pt[key] || 0) / maxVal));
        ctx.beginPath();
        ctx.arc(x, y, 3, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    drawLine("prefill_tps", maxPre, cSky);
    drawLine("decode_tps", maxDec, cEmerald);

    // X timestamps (first, mid, last)
    ctx.fillStyle = cMuted;
    ctx.textAlign = "center";
    const idxs = series.length <= 2 ? [0, series.length - 1] : [0, Math.floor(series.length / 2), series.length - 1];
    [...new Set(idxs)].forEach((i) => {
      ctx.fillText(series[i].ts || "", xAt(i), H - 7);
    });
  }

  /* ===================== Server Logs Viewer ===================== */
  function matchesLogFilter(entry) {
    if (state.logFilter === "timing" && entry.level !== "timing") return false;
    if (state.logFilter === "error" && entry.level !== "error" && entry.level !== "warn") return false;
    if (["llama", "gateway", "updater", "hf"].includes(state.logFilter) && entry.source !== state.logFilter) return false;
    if (state.logSearch && !entry.text.toLowerCase().includes(state.logSearch)) return false;
    return true;
  }

  function createLogRow(entry) {
    const div = document.createElement("div");
    div.className = "log-line";
    div.dataset.level = entry.level || "info";
    div.innerHTML =
      `<span class="log-ts">${esc(entry.ts)}</span>` +
      `<span class="log-src log-src-${esc(entry.source)}">${esc(entry.source)}</span>` +
      `<span class="log-msg">${esc(entry.text)}</span>`;
    return div;
  }

  function renderLogsFull() {
    const viewer = $("#log-viewer");
    const frag = document.createDocumentFragment();
    const filtered = state.logs.filter(matchesLogFilter).slice(-600);
    for (const e of filtered) frag.appendChild(createLogRow(e));
    viewer.replaceChildren(frag);
    if ($("#log-autoscroll").checked) viewer.scrollTop = viewer.scrollHeight;
  }

  function appendLogEntries(entries) {
    const viewer = $("#log-viewer");
    const frag = document.createDocumentFragment();
    let added = 0;
    for (const e of entries) {
      if (matchesLogFilter(e)) {
        frag.appendChild(createLogRow(e));
        added++;
      }
    }
    if (!added) return;
    viewer.appendChild(frag);
    while (viewer.childElementCount > 700) {
      viewer.firstElementChild.remove();
    }
    if ($("#log-autoscroll").checked) viewer.scrollTop = viewer.scrollHeight;
  }

  function initLogControls() {
    $$("[data-log-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("[data-log-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.logFilter = btn.dataset.logFilter;
        renderLogsFull();
      });
    });

    $("#log-search").addEventListener("input", (e) => {
      state.logSearch = e.target.value.trim().toLowerCase();
      renderLogsFull();
    });

    $("#btn-log-pause").addEventListener("click", (e) => {
      state.logPaused = !state.logPaused;
      e.target.textContent = state.logPaused ? "재개" : "일시정지";
      if (!state.logPaused) renderLogsFull();
    });

    $("#btn-log-clear").addEventListener("click", async () => {
      await api("/api/logs/clear", { method: "POST" });
      state.logs = [];
      renderLogsFull();
    });

    $("#btn-log-download").addEventListener("click", () => {
      const content = state.logs
        .map((l) => `[${l.ts}] [${l.source.toUpperCase()}] [${l.level.toUpperCase()}] ${l.text}`)
        .join("\n");
      const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `local-llm-engine-${new Date().toISOString().slice(0, 19).replaceAll(":", "-")}.log`;
      a.click();
      URL.revokeObjectURL(a.href);
    });
  }

  /* ===================== Models & LoRA Rendering ===================== */
  let refreshSequence = 0;
  async function refreshModelsAndLoras() {
    const seq = ++refreshSequence;
    try {
      const [mData, lData] = await Promise.all([api("/api/models"), api("/api/loras")]);
      if (seq !== refreshSequence) return;
      state.models = mData.models || [];
      state.loras = lData.loras || [];
      state.registryRevision = mData.revision;
      state.globalDefaults = mData.global_defaults || state.globalDefaults;
      if (state.engine) {
        state.engine.loaded_loras = lData.loaded_loras || [];
        state.engine.reload_required = mData.reload_required;
      }

      $("#chip-model-count").textContent = String(state.models.length);
      populateModelSelects();
      renderEngineHeader();
      renderModelsGrid();
      renderLoraPanels();
      populateSettingsTargetSelect();
      updateApiSnippets();
    } catch (err) {
      toast(`모델 목록 조회 실패: ${err.message}`, "error");
    }
  }

  function populateModelSelects() {
    const selects = [$("#quick-model-select"), $("#chat-model-select")];
    const currentId = state.engine?.current_model_id || "";

    for (const sel of selects) {
      const prev = sel.value;
      sel.innerHTML = state.models
        .filter((m) => !m.is_drafter)
        .map((m) => `<option value="${esc(m.id)}">${m.loaded ? "● " : ""}${esc(m.id)} (${m.size_gb} GB)</option>`)
        .join("");
      const ids = Array.from(sel.options, (option) => option.value);
      if (prev && prev !== sel.dataset.active && ids.includes(prev)) {
        sel.value = prev;
      } else if (currentId && ids.includes(currentId)) {
        sel.value = currentId;
      }
      if (currentId || state.engine?.status === "stopped") sel.dataset.active = currentId;
    }
  }

  function fitBadgeHtml(fit) {
    if (fit === "fits_vram") return `<span class="badge badge-emerald">VRAM 100%</span>`;
    if (fit === "tight_fit") return `<span class="badge badge-amber">VRAM Tight</span>`;
    return `<span class="badge badge-rose">CPU Spill (Auto-Fit)</span>`;
  }

  function renderModelsGrid() {
    const grid = $("#models-grid");
    const q = ($("#model-filter").value || "").trim().toLowerCase();
    const list = state.models.filter((m) =>
      !q || m.id.toLowerCase().includes(q) || m.config?.alias?.toLowerCase().includes(q) ||
      m.quantization.toLowerCase().includes(q) || m.architecture.toLowerCase().includes(q)
    );

    if (!list.length) {
      grid.innerHTML = `<div class="card empty-block">표시할 로컬 모델이 없습니다. Hugging Face 탭에서 GGUF 모델을 다운로드하세요.</div>`;
      return;
    }

    grid.innerHTML = list
      .map((m) => {
        const cfg = m.config || {};
        const loraCount = (cfg.loras || []).filter((x) => x.enabled).length;
        const loadLabel = m.loaded ? "재로드" : m.loading ? "로딩 중…" : "스위치 / 로드";
        return `
          <article class="model-card" data-loaded="${m.loaded}" data-loading="${m.loading}">
            <div class="model-card-top">
              <h3 class="model-name">${esc(m.id)}</h3>
              ${m.loaded ? '<span class="badge badge-emerald">ACTIVE</span>' : m.loading ? '<span class="badge badge-amber">LOADING</span>' : ""}
            </div>
            <div class="model-badges">
              ${cfg.alias ? `<span class="badge">별칭 ${esc(cfg.alias)}</span>` : ""}
              ${m.loaded && state.engine?.reload_required ? '<span class="badge badge-amber">재로드 필요</span>' : ""}
              <span class="badge ${m.source === "hermes" ? "badge-sky" : "badge-violet"}">${m.source === "hermes" ? "Hermes" : "Local"}</span>
              <span class="badge">${esc(m.quantization)}</span>
              ${m.architecture ? `<span class="badge">${esc(m.architecture)}</span>` : ""}
              ${fitBadgeHtml(m.vram_fit)}
              ${m.hermes_preset ? '<span class="badge">Hermes Preset</span>' : ""}
              ${loraCount > 0 ? `<span class="badge badge-violet">LoRA ×${loraCount}</span>` : ""}
            </div>
            <div class="model-specs">
              <div><span>크기</span><strong>${m.size_gb} GB</strong></div>
              <div><span>Context</span><strong>${Number(cfg.ctx_size || 0).toLocaleString()}</strong></div>
              <div><span>KV / FA</span><strong>${esc(cfg.cache_type_k)}/${esc(cfg.cache_type_v)} · ${esc(cfg.flash_attn)}</strong></div>
              <div><span>GPU / Slots</span><strong>${esc(cfg.gpu || "auto")} · ${cfg.parallel_slots} slot</strong></div>
              <div><span>ngl / Fit</span><strong>${esc(cfg.ngl)} · ${esc(cfg.fit)}</strong></div>
              <div><span>Reasoning</span><strong>${esc(cfg.reasoning || "auto")}${cfg.reasoning_effort ? `/${esc(cfg.reasoning_effort)}` : ""}</strong></div>
            </div>
            <div class="model-card-actions">
              <button type="button" class="btn btn-outline btn-sm btn-open-cfg" data-id="${esc(m.id)}">설정 (ctx·kv·gpu)</button>
              <button type="button" class="btn ${m.loaded ? "btn-outline" : "btn-primary"} btn-sm btn-load-model" data-id="${esc(m.id)}" data-force="${m.loaded}" ${m.loading ? "disabled" : ""}>${loadLabel}</button>
            </div>
          </article>
        `;
      })
      .join("");

    $$(".btn-load-model", grid).forEach((btn) => {
      btn.addEventListener("click", () => loadModelById(btn.dataset.id, btn.dataset.force === "true"));
    });
    $$(".btn-open-cfg", grid).forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!changeSettingsTarget(btn.dataset.id)) return;
        selectTab($("#tab-settings"));
      });
    });
  }

  async function loadModelById(modelId, forceReload = false) {
    if (!modelId) return;
    toast(`모델 로딩 시작: ${modelId} (로그 탭에서 실시간 진행 확인 가능)`, "info");
    try {
      await api(`/api/models/${encodeURIComponent(modelId)}/load`, {
        method: "POST",
        body: JSON.stringify({ force_reload: forceReload }),
      });
      toast(`모델 준비 완료: ${modelId}`, "success");
      await refreshModelsAndLoras();
    } catch (err) {
      toast(`모델 로드 실패: ${err.message}`, "error");
    }
  }

  function renderLoraPanels() {
    const liveList = $("#live-loras-list");
    const diskList = $("#disk-loras-list");
    const loaded = (state.engine && state.engine.loaded_loras) || [];
    const applyBtn = $("#btn-apply-live-lora");

    applyBtn.disabled = !(state.engine && state.engine.status === "ready" && loaded.length > 0);

    if (!loaded.length) {
      liveList.innerHTML = `<div class="empty-inline">현재 실행 중인 모델에 연결된 런타임 LoRA가 없습니다.<br>아래/우측 LoRA를 연결하거나 HF 탭에서 LoRA GGUF를 다운로드하세요.</div>`;
    } else {
      liveList.innerHTML = loaded
        .map((l) => `
          <div class="lora-item" data-adapter-id="${l.id}" data-lora-id="${esc(l.lora_id)}">
            <div class="lora-item-top">
              <label class="toggle-inline">
                <input type="checkbox" class="live-lora-enable" ${l.enabled ? "checked" : ""}>
                <strong class="mono">${esc(l.lora_id)}</strong>
              </label>
              <span class="badge badge-violet mono live-lora-scale-val">${fmtNum(l.scale, 2)}</span>
            </div>
            <div class="lora-slider-row">
              <span class="muted-xs mono">${Math.min(0, l.scale)}</span>
              <input type="range" class="live-lora-range" min="${Math.min(0, l.scale)}" max="${Math.max(2, l.scale)}" step="${Number.isInteger(l.scale * 20) ? 0.05 : "any"}" value="${l.scale}" aria-label="${esc(l.lora_id)} 스케일">
              <span class="muted-xs mono">${Math.max(2, l.scale)}</span>
            </div>
          </div>
        `)
        .join("");

      $$(".lora-item", liveList).forEach((row) => {
        const range = $(".live-lora-range", row);
        const valEl = $(".live-lora-scale-val", row);
        range.addEventListener("input", () => { valEl.textContent = fmtNum(range.value, 2); });
      });
    }

    if (!state.loras.length) {
      diskList.innerHTML = `<div class="empty-inline"><code>models/loras/</code>에 설치된 LoRA GGUF 파일이 없습니다.<br>Hugging Face 허브 탭에서 LoRA를 검색해 원클릭 다운로드할 수 있습니다.</div>`;
    } else {
      const curModel = state.models.find((m) => m.id === state.engine?.current_model_id);
      const attachedSet = new Set((curModel?.config?.loras || []).map((x) => x.lora_id));

      diskList.innerHTML = state.loras
        .map((l) => {
          const isAttached = attachedSet.has(l.id);
          return `
            <div class="lora-item">
              <div class="lora-item-top">
                <div>
                  <strong class="mono">${esc(l.id)}</strong>
                  <div class="muted-xs mono">${l.size_mb} MB ${l.architecture ? `· ${esc(l.architecture)}` : ""} ${l.lora_alpha ? `· α=${l.lora_alpha}` : ""}</div>
                </div>
                <button type="button" class="btn ${isAttached ? "btn-danger-outline" : "btn-outline"} btn-xs btn-toggle-attach-lora" data-lora-id="${esc(l.id)}" data-attached="${isAttached}">
                  ${isAttached ? "현재 모델에서 분리" : "현재 모델에 연결"}
                </button>
              </div>
            </div>
          `;
        })
        .join("");

      $$(".btn-toggle-attach-lora", diskList).forEach((btn) => {
        btn.addEventListener("click", () => toggleAttachLoraToCurrent(btn.dataset.loraId, btn.dataset.attached === "true"));
      });
    }
  }

  async function applyLiveLoras() {
    const rows = $$("#live-loras-list .lora-item");
    const adapters = rows.map((row) => ({
      id: Number(row.dataset.adapterId),
      lora_id: row.dataset.loraId,
      enabled: $(".live-lora-enable", row).checked,
      scale: Number($(".live-lora-range", row).value),
    }));
    try {
      await api("/api/loras/live", { method: "POST", body: JSON.stringify({ adapters }) });
      toast("런타임 LoRA 스케일이 무재시작으로 즉시 적용되었습니다!", "success");
      await refreshModelsAndLoras();
    } catch (err) {
      toast(`LoRA 적용 실패: ${err.message}`, "error");
    }
  }

  async function toggleAttachLoraToCurrent(loraId, currentlyAttached) {
    const curId = state.engine?.current_model_id || $("#quick-model-select").value;
    const curModel = state.models.find((m) => m.id === curId);
    if (!curModel) {
      toast("먼저 대상 모델을 선택하세요.", "warn");
      return;
    }
    const existing = [...(curModel.config?.loras || [])];
    let next;
    if (currentlyAttached) {
      next = existing.filter((x) => x.lora_id !== loraId);
    } else {
      const loraObj = state.loras.find((x) => x.id === loraId);
      if (!loraObj) return;
      next = [...existing, { lora_id: loraObj.id, path: loraObj.path, scale: 1.0, enabled: true }];
    }
    try {
      toast(`${currentlyAttached ? "LoRA 분리" : "LoRA 연결"} 적용 중…`, "info");
      await api("/api/loras/attach", {
        method: "POST",
        body: JSON.stringify({ model_id: curModel.id, loras: next, reload_if_active: true }),
      });
      toast("LoRA 구성이 업데이트되었습니다.", "success");
      await refreshModelsAndLoras();
    } catch (err) {
      toast(`LoRA 구성 실패: ${err.message}`, "error");
    }
  }

  /* ===================== Model Optimization Config <dialog> ===================== */
  function openConfigDialog(modelId) {
    const m = state.models.find((x) => x.id === modelId);
    if (!m) return;
    state.editingModelId = m.id;
    $("#cfg-model-subtitle").textContent = `${m.id} · ${m.size_gb} GB · ${m.architecture || "gguf"} · native ctx ${m.native_context ? m.native_context.toLocaleString() : "?"}`;
    fillConfigForm(m.config);
    $("#cfg-cli-preview").textContent = m.cli_preview || "";
    $("#config-dialog").showModal();
  }

  function fillConfigForm(cfg) {
    const form = $("#cfg-form");
    const fields = [
      "ctx_size", "ngl", "fit", "fit_target_mb", "flash_attn",
      "cache_type_k", "cache_type_v", "parallel_slots", "batch_size",
      "ubatch_size", "cache_ram_mb", "threads", "spec_type", "drafter_path",
      "reasoning_effort", "temp", "top_p", "top_k",
    ];
    for (const f of fields) {
      const el = form.elements[f];
      if (el) el.value = cfg[f] ?? "";
    }
    for (const cb of ["kv_unified", "cont_batching", "cache_prompt", "repack", "op_offload", "mlock", "cpu_moe"]) {
      const el = form.elements[cb];
      if (el) el.checked = Boolean(cfg[cb]);
    }

    renderAttachedLoras("cfg", cfg.loras);
  }

  function renderAttachedLoras(prefix, attached = []) {
    const box = $(`#${prefix}-loras-list`);
    const saved = new Map(attached.map((adapter) => [adapter.lora_id, adapter]));
    const available = new Map(state.loras.map((adapter) => [adapter.id, adapter]));
    // Include unavailable adapters so an unrelated form edit cannot detach them.
    const ids = new Set([...saved.keys(), ...available.keys()]);
    if (!ids.size) {
      box.innerHTML = '<div class="muted-xs">설치된 LoRA 파일이 없습니다 (<code>models/loras/</code>).</div>';
      return;
    }
    box.innerHTML = [...ids].map((id) => {
      const adapter = saved.get(id);
      const file = available.get(id);
      return `
        <div class="cfg-lora-row" data-lora-id="${esc(id)}" data-lora-path="${esc(adapter?.path || file?.path)}">
          <label class="toggle-inline">
            <input type="checkbox" class="attach-lora" ${adapter ? "checked" : ""}>
            <span class="mono">${esc(id)} (${file ? file.size_mb + " MB" : "목록에 없음"})</span>
          </label>
          <label class="toggle-inline">
            <input type="checkbox" class="enable-lora" ${adapter?.enabled === false ? "" : "checked"}>
            <span class="muted-xs">활성</span>
          </label>
          <label class="toggle-inline">
            <span class="muted-xs">Scale</span>
            <input type="number" class="scale-lora input-sm mono" style="width:74px" step="any" min="-4" max="4" value="${adapter?.scale ?? 1}">
          </label>
        </div>`;
    }).join("");
  }

  function readAttachedLoras(prefix) {
    return $$(`#${prefix}-loras-list .cfg-lora-row`)
      .filter((row) => $(".attach-lora", row).checked)
      .map((row) => ({
        lora_id: row.dataset.loraId,
        path: row.dataset.loraPath,
        scale: Number($(".scale-lora", row).value || 1),
        enabled: $(".enable-lora", row).checked,
      }));
  }

  function readConfigForm() {
    const form = $("#cfg-form");
    const m = state.models.find((x) => x.id === state.editingModelId);
    const base = { ...(m?.config || {}) };
    const intFields = ["ctx_size", "fit_target_mb", "parallel_slots", "batch_size", "ubatch_size", "cache_ram_mb", "threads", "top_k"];
    const floatFields = ["temp", "top_p"];
    const strFields = ["ngl", "fit", "flash_attn", "cache_type_k", "cache_type_v", "spec_type", "drafter_path", "reasoning_effort"];
    const boolFields = ["kv_unified", "cont_batching", "cache_prompt", "repack", "op_offload", "mlock", "cpu_moe"];

    for (const f of [...intFields, ...floatFields]) {
      const value = form.elements[f].valueAsNumber;
      if (Number.isFinite(value)) base[f] = value;
    }
    for (const f of strFields) base[f] = form.elements[f].value;
    for (const f of boolFields) base[f] = form.elements[f].checked;

    base.loras = readAttachedLoras("cfg");
    return base;
  }

  async function previewConfigCmd() {
    if (!state.editingModelId) return;
    try {
      const cfg = readConfigForm();
      const res = await api(`/api/models/${encodeURIComponent(state.editingModelId)}/preview-cmd`, {
        method: "POST",
        body: JSON.stringify(cfg),
      });
      $("#cfg-cli-preview").textContent = res.command || "";
    } catch {}
  }

  function initConfigDialog() {
    const dlg = $("#config-dialog");
    $("#btn-cfg-close").addEventListener("click", () => dlg.close());
    $("#cfg-form").addEventListener("change", previewConfigCmd);

    $$(".cfg-preset").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!state.editingModelId) return;
        try {
          const res = await api(`/api/models/${encodeURIComponent(state.editingModelId)}/preset/${btn.dataset.preset}`, { method: "POST" });
          fillConfigForm(res.model.config);
          $("#cfg-cli-preview").textContent = res.cli_preview || "";
          toast(`'${btn.dataset.preset}' 프리셋 적용됨`, "success");
          await refreshModelsAndLoras();
        } catch (err) {
          toast(err.message, "error");
        }
      });
    });

    $("#btn-cfg-reset").addEventListener("click", async () => {
      if (!state.editingModelId) return;
      try {
        const res = await api(`/api/models/${encodeURIComponent(state.editingModelId)}/reset-config`, { method: "POST" });
        fillConfigForm(res.model.config);
        $("#cfg-cli-preview").textContent = res.cli_preview || "";
        toast("Hermes/하드웨어 기본값으로 복원되었습니다.", "info");
        await refreshModelsAndLoras();
      } catch (err) {
        toast(err.message, "error");
      }
    });

    async function saveConfig(andReload) {
      if (!state.editingModelId) return;
      const modelId = state.editingModelId;
      try {
        const cfg = readConfigForm();
        await api(`/api/models/${encodeURIComponent(modelId)}/config`, {
          method: "PUT",
          body: JSON.stringify({ config: cfg, reload_if_active: false }),
        });
        dlg.close();
        toast("최적화 설정이 저장되었습니다.", "success");
        await refreshModelsAndLoras();
        if (andReload) {
          await loadModelById(modelId, true);
        }
      } catch (err) {
        toast(`설정 저장 실패: ${err.message}`, "error");
      }
    }

    $("#btn-cfg-save").addEventListener("click", () => saveConfig(false));
    $("#btn-cfg-save-reload").addEventListener("click", () => saveConfig(true));
  }

  /* ===================== Hugging Face Search & Download ===================== */
  async function searchHF(queryOverride = null, filterOverride = null) {
    if (queryOverride !== null) $("#hf-query").value = queryOverride;
    if (filterOverride !== null) $("#hf-filter").value = filterOverride;

    const q = $("#hf-query").value.trim();
    const filter = $("#hf-filter").value;
    const sort = $("#hf-sort").value;
    const listEl = $("#hf-repos-list");
    listEl.innerHTML = `<div class="empty-block">Hugging Face 검색 중…</div>`;

    try {
      const data = await api(`/api/hf/search?q=${encodeURIComponent(q)}&filter=${encodeURIComponent(filter)}&sort=${encodeURIComponent(sort)}&limit=28`);
      state.hfRepos = data.repos || [];
      $("#hf-result-count").textContent = `${state.hfRepos.length}개 리포지토리`;
      if (!state.hfRepos.length) {
        listEl.innerHTML = `<div class="empty-block">검색 결과가 없습니다.</div>`;
        return;
      }
      listEl.innerHTML = state.hfRepos
        .map((r) => `
          <button type="button" class="hf-repo-item" data-repo="${esc(r.id)}" data-selected="${state.hfSelectedRepo === r.id}">
            <div class="hf-repo-title">${esc(r.id)} ${r.gated ? '<span class="badge badge-amber">GATED</span>' : ""}</div>
            <div class="hf-repo-stats mono">
              <span>↓ ${(r.downloads || 0).toLocaleString()}</span>
              <span>♥ ${(r.likes || 0).toLocaleString()}</span>
              ${r.has_gguf_tag ? '<span class="accent-sky">GGUF</span>' : ""}
              ${r.last_modified ? `<span>${esc(r.last_modified.slice(0, 10))}</span>` : ""}
            </div>
          </button>
        `)
        .join("");

      $$(".hf-repo-item", listEl).forEach((btn) => {
        btn.addEventListener("click", () => inspectHFRepo(btn.dataset.repo));
      });

      // Auto-open if user typed an exact owner/repo
      if (q.includes("/") && state.hfRepos[0]?.id.toLowerCase() === q.toLowerCase()) {
        inspectHFRepo(state.hfRepos[0].id);
      }
    } catch (err) {
      listEl.innerHTML = `<div class="empty-block accent-rose">검색 오류: ${esc(err.message)}</div>`;
    }
  }

  async function inspectHFRepo(repoId) {
    state.hfSelectedRepo = repoId;
    $$(".hf-repo-item").forEach((el) => { el.dataset.selected = String(el.dataset.repo === repoId); });

    $("#hf-selected-repo").textContent = repoId;
    $("#hf-selected-meta").textContent = "GGUF 파일 목록 불러오는 중…";
    const filesEl = $("#hf-files-list");
    filesEl.innerHTML = `<div class="empty-block">리포지토리 파일 트리 조회 중…</div>`;

    try {
      const data = await api(`/api/hf/repo/${encodeURIComponent(repoId)}/files`);
      const files = data.files || [];
      $("#hf-selected-meta").textContent = `GGUF ${files.length}개 발견 · GPU VRAM 기준 ${data.vram_total_gb} GB`;

      if (!files.length) {
        filesEl.innerHTML = `<div class="empty-block">이 리포지토리에는 <code>.gguf</code> 파일이 없습니다.</div>`;
        return;
      }

      filesEl.innerHTML = files
        .map((f, idx) => {
          const badge = f.is_lora
            ? `<span class="badge badge-violet">LoRA</span>`
            : fitBadgeHtml(f.vram_fit);
          const sizeStr = f.size_gb >= 1 ? `${f.size_gb} GB` : `${f.size_mb} MB`;
          return `
            <div class="hf-file-row" data-idx="${idx}">
              <div class="hf-file-info">
                <div class="hf-file-name mono">${esc(f.display_name)}</div>
                <div class="model-badges">
                  <span class="badge">${esc(f.quantization)}</span>
                  <span class="badge mono">${sizeStr}</span>
                  ${badge}
                  ${f.shard_count > 1 ? `<span class="badge">${f.shard_count} shards</span>` : ""}
                  ${f.already_local ? `<span class="badge badge-emerald">설치됨</span>` : ""}
                </div>
              </div>
              <div class="hf-file-actions">
                <select class="select-std input-sm hf-target-sel" aria-label="저장 위치">
                  <option value="model" ${f.recommended_target === "model" ? "selected" : ""}>Model</option>
                  <option value="lora" ${f.recommended_target === "lora" ? "selected" : ""}>LoRA</option>
                </select>
                <button type="button" class="btn btn-primary btn-sm btn-hf-dl">다운로드</button>
              </div>
            </div>
          `;
        })
        .join("");

      $$(".hf-file-row", filesEl).forEach((row) => {
        const f = files[Number(row.dataset.idx)];
        $(".btn-hf-dl", row).addEventListener("click", async () => {
          const target = $(".hf-target-sel", row).value;
          try {
            await api("/api/hf/download", {
              method: "POST",
              body: JSON.stringify({
                repo_id: repoId,
                filename: f.filename,
                files: f.files,
                target,
                revision: "main",
              }),
            });
            toast(`다운로드 시작: ${f.display_name} → ${target === "lora" ? "models/loras/" : "models/"}`, "success");
          } catch (err) {
            toast(`다운로드 시작 실패: ${err.message}`, "error");
          }
        });
      });
    } catch (err) {
      filesEl.innerHTML = `<div class="empty-block accent-rose">조회 실패: ${esc(err.message)}</div>`;
    }
  }

  function renderDownloads() {
    const box = $("#hf-downloads-list");
    const activeCount = state.downloads.filter((d) => d.status === "downloading" || d.status === "queued").length;
    const chip = $("#chip-dl-count");
    if (activeCount > 0) {
      chip.hidden = false;
      chip.textContent = String(activeCount);
    } else {
      chip.hidden = true;
    }

    if (!state.downloads.length) {
      box.innerHTML = `<div class="empty-inline">진행 중인 다운로드가 없습니다.</div>`;
      return;
    }

    box.innerHTML = state.downloads
      .map((d) => {
        const badgeCls =
          d.status === "completed" ? "badge-emerald" :
          d.status === "downloading" ? "badge-sky" :
          d.status === "error" ? "badge-rose" : "badge-amber";
        const isActive = d.status === "downloading" || d.status === "queued";
        return `
          <div class="dl-row">
            <div class="dl-row-top">
              <div>
                <strong class="mono">${esc(d.filename)}</strong>
                <span class="badge ${d.target === "lora" ? "badge-violet" : ""}">${esc(d.target)}</span>
                <span class="badge ${badgeCls}">${esc(d.status.toUpperCase())}</span>
                <span class="muted-xs mono">${esc(d.repo_id)}</span>
              </div>
              <div class="toolbar-actions mono muted-xs">
                <span>${fmtBytes(d.downloaded_bytes)} / ${d.total_bytes ? fmtBytes(d.total_bytes) : "?"} (${fmtNum(d.progress_pct, 1)}%)</span>
                ${isActive ? `<span>${fmtNum(d.speed_mbps, 1)} MB/s · ETA ${fmtEta(d.eta_seconds)}</span>` : ""}
                ${isActive
                  ? `<button type="button" class="btn btn-danger-outline btn-xs btn-dl-cancel" data-id="${esc(d.id)}">중지</button>`
                  : `<button type="button" class="btn btn-ghost btn-xs btn-dl-clear" data-id="${esc(d.id)}">제거</button>`}
              </div>
            </div>
            <progress max="100" value="${Math.min(100, d.progress_pct || 0)}"></progress>
            ${d.error ? `<div class="muted-xs accent-rose mono">${esc(d.error)}</div>` : ""}
          </div>
        `;
      })
      .join("");

    $$(".btn-dl-cancel", box).forEach((btn) => {
      btn.addEventListener("click", async () => {
        await api(`/api/hf/downloads/${encodeURIComponent(btn.dataset.id)}/cancel`, { method: "POST" });
        toast("다운로드가 중지되었습니다 (.part 파일로 이어받기 가능).", "warn");
      });
    });
    $$(".btn-dl-clear", box).forEach((btn) => {
      btn.addEventListener("click", async () => {
        await api(`/api/hf/downloads/${encodeURIComponent(btn.dataset.id)}`, { method: "DELETE" });
        state.downloads = state.downloads.filter((x) => x.id !== btn.dataset.id);
        renderDownloads();
      });
    });
  }

  function initHFControls() {
    $("#hf-search-form").addEventListener("submit", (e) => {
      e.preventDefault();
      searchHF();
    });
    $$(".hf-preset-q").forEach((btn) => {
      btn.addEventListener("click", () => searchHF(btn.dataset.q, "gguf"));
    });
    $("#btn-goto-hf-lora").addEventListener("click", () => {
      selectTab($("#tab-hf"));
      searchHF("Muse-Glimmer", "lora");
    });

    const tokDlg = $("#hf-token-dialog");
    $("#btn-hf-token").addEventListener("click", () => tokDlg.showModal());
    $("#btn-hf-token-close").addEventListener("click", () => tokDlg.close());
    $("#btn-hf-token-cancel").addEventListener("click", () => tokDlg.close());
    $("#hf-token-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const token = $("#hf-token-input").value.trim();
      await api("/api/hf/token", { method: "POST", body: JSON.stringify({ token }) });
      tokDlg.close();
      toast(token ? "HF Access Token이 설정되었습니다." : "HF Token이 해제되었습니다.", "success");
    });
  }

  /* ===================== Playground & API Snippets ===================== */
  function updateApiSnippets() {
    const baseUrl = state.server?.host === "0.0.0.0" && location.protocol === "http:"
      ? state.server.openai_base_url : `${location.origin}/v1`;
    const modelId = state.engine?.current_model_id || state.models[0]?.id || "Muse-Glimmer-1.5-30B-Ora-2.5bpw";
    const apiKey = state.server?.auth_enabled ? "YOUR_API_KEY" : "not-needed";

    $("#endpoint-label").textContent = baseUrl;

    $("#snippet-python").textContent =
`from openai import OpenAI

client = OpenAI(base_url="${baseUrl}", api_key="${apiKey}")

stream = client.chat.completions.create(
    model="${modelId}",
    messages=[{"role": "user", "content": "로컬 LLM 최적화 전략 3가지를 알려줘."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)`;

    $("#snippet-curl").textContent =
`curl ${baseUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${modelId}",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 256,
    "stream": true
  }'`;
  }

  function renderChatMessages() {
    const box = $("#chat-messages");
    if (!state.chatHistory.length) {
      box.innerHTML = `<div class="empty-block">메시지를 입력해 로컬 추론 속도와 응답 품질을 확인하세요.</div>`;
      return;
    }
    box.innerHTML = state.chatHistory
      .map((m) => `
        <div class="chat-bubble" data-role="${esc(m.role)}">
          ${m.reasoning ? `<div class="chat-reasoning">${esc(m.reasoning)}</div>` : ""}
          <div>${esc(m.content || "")}</div>
        </div>
      `)
      .join("");
    box.scrollTop = box.scrollHeight;
  }

  function initPlayground() {
    $("#btn-chat-clear").addEventListener("click", () => {
      state.chatHistory = [];
      renderChatMessages();
      $("#chat-last-stats").textContent = "";
    });

    $("#chat-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("#chat-form").requestSubmit();
      }
    });

    $("#chat-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const input = $("#chat-input");
      const text = input.value.trim();
      if (!text) return;

      const model = $("#chat-model-select").value || state.engine?.current_model_id;
      const maxTokens = parseInt($("#chat-max-tokens").value, 10) || 512;
      const temp = parseFloat($("#chat-temp").value);
      const isStream = $("#chat-stream").checked;

      input.value = "";
      state.chatHistory.push({ role: "user", content: text });
      const assistantMsg = { role: "assistant", content: "", reasoning: "" };
      state.chatHistory.push(assistantMsg);
      renderChatMessages();

      const sendBtn = $("#btn-chat-send");
      sendBtn.disabled = true;
      const t0 = performance.now();
      let ttft = 0;

      try {
        const res = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model,
            messages: state.chatHistory.slice(0, -1).map((m) => ({ role: m.role, content: m.content })),
            max_tokens: maxTokens,
            temperature: Number.isFinite(temp) ? temp : 0.7,
            stream: isStream,
          }),
        });

        if (!res.ok) {
          const errTxt = await res.text();
          throw new Error(errTxt);
        }

        if (!isStream) {
          const data = await res.json();
          const msg = data.choices?.[0]?.message || {};
          assistantMsg.content = msg.content || "";
          assistantMsg.reasoning = msg.reasoning_content || "";
          renderChatMessages();
          const tm = data.timings || {};
          $("#chat-last-stats").textContent =
            `Prefill: ${fmtNum(tm.prompt_per_second, 1)} tok/s · Decode: ${fmtNum(tm.predicted_per_second, 1)} tok/s · Total: ${((performance.now() - t0) / 1000).toFixed(2)}s`;
        } else {
          const reader = res.body.getReader();
          const dec = new TextDecoder();
          let buf = "";
          let lastTimings = null;

          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buf += dec.decode(value, { stream: true });
            while (buf.includes("\n")) {
              const idx = buf.indexOf("\n");
              const line = buf.slice(0, idx).trim();
              buf = buf.slice(idx + 1);
              if (!line.startsWith("data:")) continue;
              const payload = line.slice(5).trim();
              if (!payload || payload === "[DONE]") continue;
              try {
                const obj = JSON.parse(payload);
                const delta = obj.choices?.[0]?.delta || {};
                if (delta.reasoning_content) {
                  if (!ttft) ttft = performance.now() - t0;
                  assistantMsg.reasoning += delta.reasoning_content;
                }
                if (delta.content) {
                  if (!ttft) ttft = performance.now() - t0;
                  assistantMsg.content += delta.content;
                }
                if (obj.timings) lastTimings = obj.timings;
                renderChatMessages();
              } catch {}
            }
          }
          const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
          if (lastTimings) {
            $("#chat-last-stats").textContent =
              `Prefill: ${fmtNum(lastTimings.prompt_per_second, 1)} tok/s · Decode: ${fmtNum(lastTimings.predicted_per_second, 1)} tok/s · TTFT: ${Math.round(ttft)}ms · Total: ${elapsed}s`;
          } else {
            $("#chat-last-stats").textContent = `TTFT: ${Math.round(ttft)}ms · Total: ${elapsed}s`;
          }
        }
      } catch (err) {
        assistantMsg.content = `[오류] ${err.message}`;
        renderChatMessages();
        toast(`요청 실패: ${err.message}`, "error");
      } finally {
        sendBtn.disabled = false;
      }
    });

    $$(".copy-snippet").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const txt = $(`#${btn.dataset.target}`).textContent;
        await navigator.clipboard.writeText(txt);
        toast("코드 스니펫이 클립보드에 복사되었습니다.", "success");
      });
    });
  }

  /* ===================== llama.cpp Auto-Updater ===================== */
  function renderUpdater() {
    const u = state.updater;
    const pill = $("#btn-updater");
    const lbl = $("#updater-label");
    if (!u || !pill) return;

    pill.dataset.state = u.status || "idle";
    const localTag = u.local_build ? `b${u.local_build}` : state.engine?.binary_path ? "버전 미확인" : "미설치";
    const latestTag = u.latest_tag || (u.latest_build ? `b${u.latest_build}` : "");

    if (u.status === "checking") {
      lbl.textContent = `llama.cpp ${localTag} 확인 중…`;
    } else if (u.status === "update_available") {
      lbl.textContent = `업데이트 ${localTag} → ${latestTag}`;
    } else if (u.status === "missing_binary") {
      lbl.textContent = `llama.cpp 설치 필요 (${latestTag})`;
    } else if (u.status === "updating") {
      lbl.textContent = `업데이트 ${Math.round(u.install_progress_pct || 0)}%`;
    } else if (u.status === "up_to_date" || u.status === "updated") {
      lbl.textContent = `llama.cpp ${localTag} ✓`;
    } else if (u.status === "error") {
      lbl.textContent = `llama.cpp ${localTag} !`;
    } else {
      lbl.textContent = `llama.cpp ${localTag}`;
    }

    const statusLabels = {
      idle: "대기",
      checking: "GitHub 릴리스 확인 중…",
      up_to_date: "최신 버전입니다",
      update_available: `새 빌드 사용 가능 (${latestTag})`,
      missing_binary: "로컬 바이너리 없음 — 설치 가능",
      updating: `설치 진행 중 (${u.install_stage || ""})`,
      updated: `업데이트 완료 (${localTag})`,
      error: "확인/설치 오류",
    };

    $("#upd-repo-sub").textContent = `${u.repo || "ggml-org/llama.cpp"} · 시작 시 자동 체크 ${u.auto_check_on_start ? "ON" : "OFF"}`;
    $("#upd-status-text").textContent = statusLabels[u.status] || u.status;
    $("#upd-local-build").textContent = u.local_build
      ? `b${u.local_build}${u.local_commit ? ` (${u.local_commit})` : ""}${u.local_cuda_major ? ` · CUDA ${u.local_cuda_major}` : ""}`
      : "없음";
    $("#upd-latest-build").textContent = latestTag
      ? `${latestTag}${u.published_at ? ` (${u.published_at.slice(0, 10)})` : ""}${u.latest_stable_tag ? ` · stable ${u.latest_stable_tag}` : ""}`
      : "-";
    $("#upd-binary-path").textContent = u.binary_path || "-";
    $("#upd-binary-path").title = u.binary_path || "";

    if (u.main_asset) {
      const cuNote = u.needs_cudart && u.cudart_asset ? ` + cudart (${u.cudart_asset.size_mb} MB)` : "";
      $("#upd-asset-info").textContent = `${u.main_asset.name} (${u.main_asset.size_mb} MB)${cuNote}`;
      $("#upd-asset-info").title = u.main_asset.name;
    } else {
      $("#upd-asset-info").textContent = "-";
    }
    $("#upd-checked-at").textContent = u.checked_at || "-";

    if (u.release_url) $("#upd-release-link").href = u.release_url;
    $("#upd-notes").textContent = u.release_notes || "릴리스 노트가 없거나 아직 확인되지 않았습니다.";

    const pWrap = $("#upd-progress-wrap");
    if (u.status === "updating") {
      pWrap.hidden = false;
      const pct = Math.min(100, Math.round(u.install_progress_pct || 0));
      $("#upd-progress").value = pct;
      const stageNames = {
        preparing: "준비 중…",
        downloading_main: "llama.cpp 바이너리 다운로드 중…",
        downloading_cudart: "CUDA Runtime 다운로드 중…",
        extracting: "압축 해제 중…",
        swapping: "기존 서버 종료 및 바이너리 교체 중…",
        reloading_model: "활성 모델 재로드 중…",
      };
      $("#upd-stage-label").textContent = stageNames[u.install_stage] || u.install_stage || "진행 중…";
      $("#upd-speed-label").textContent = u.install_speed_mbps > 0 ? `${pct}% · ${fmtNum(u.install_speed_mbps, 1)} MB/s` : `${pct}%`;
    } else {
      pWrap.hidden = true;
    }

    const errBox = $("#upd-error-box");
    if (u.error) {
      errBox.hidden = false;
      errBox.textContent = u.error;
    } else {
      errBox.hidden = true;
    }

    const installBtn = $("#btn-upd-install");
    const canInstall = Boolean(u.main_asset) && u.status !== "updating" && u.status !== "checking";
    installBtn.disabled = !canInstall;
    installBtn.textContent = u.update_available || u.status === "missing_binary"
      ? `${latestTag} 설치 (./bin/llama-cpp)`
      : `${latestTag || "최신"} 재설치 (./bin/llama-cpp)`;
  }

  function initUpdaterDialog() {
    const dlg = $("#updater-dialog");
    $("#btn-updater").addEventListener("click", () => {
      renderUpdater();
      dlg.showModal();
    });
    $("#btn-upd-close").addEventListener("click", () => dlg.close());

    $("#btn-upd-recheck").addEventListener("click", async () => {
      try {
        const res = await api("/api/updater/check", { method: "POST" });
        state.updater = res.updater;
        renderUpdater();
        toast(
          res.updater.update_available
            ? `새 llama.cpp 빌드 발견: ${res.updater.latest_tag}`
            : `llama.cpp가 최신 상태입니다 (${res.updater.latest_tag || ""}).`,
          res.updater.update_available ? "warn" : "success"
        );
      } catch (err) {
        toast(`업데이트 확인 실패: ${err.message}`, "error");
      }
    });

    $("#btn-upd-install").addEventListener("click", async () => {
      try {
        toast("llama.cpp 최신 Windows CUDA 빌드를 다운로드 및 설치합니다…", "info");
        const res = await api("/api/updater/install", { method: "POST" });
        state.updater = res.updater;
        renderUpdater();
        toast(`llama.cpp ${res.updater.latest_tag} 업데이트 완료!`, "success");
        await refreshModelsAndLoras();
      } catch (err) {
        toast(`업데이트 설치 실패: ${err.message}`, "error");
      }
    });
  }

  /* ===================== Dedicated Settings Tab (ctx · kv · gpu_slot · sampling) ===================== */
  function updateDeviceHints() {
    const dl = $("#gpu-device-list");
    if (!dl) return;
    const opts = [
      `<option value="auto">자동 선택 (기본)</option>`,
      ...(state.devices || []).map((d) => `<option value="${esc(d.id)}">${esc(d.id)}: ${esc(d.label)}</option>`),
      `<option value="none">CPU 전용 (GPU 오프로드 끔)</option>`,
    ];
    dl.innerHTML = opts.join("");
    if (state.devices && state.devices.length) {
      $("#st-devices-hint").textContent = `감지된 장치: ${state.devices.map((d) => `${d.id} (${d.label})`).join(" · ")}`;
    }
  }

  function populateSettingsTargetSelect() {
    const sel = $("#settings-target-select");
    const defSel = $("#st-default-model-select");
    if (!sel) return;

    if (state.settingsDirty) {
      updateSettingsStatus();
      return;
    }
    const currentActive = state.models.find((m) => m.loaded)?.id || state.models[0]?.id || "__global__";
    if (!state.settingsTarget || (state.settingsTarget !== "__global__" && !state.models.some((m) => m.id === state.settingsTarget))) {
      state.settingsTarget = currentActive;
    }

    const modelOpts = state.models
      .map((m) => `<option value="${esc(m.id)}">${m.loaded ? "● " : ""}${esc(m.id)}${m.config?.alias ? ` [${esc(m.config.alias)}]` : ""}</option>`)
      .join("");
    sel.innerHTML =
      `<optgroup label="개별 모델 설정">${modelOpts}</optgroup>` +
      `<optgroup label="전역 설정"><option value="__global__">★ 전역 엔진 기본값 (Global Defaults)</option></optgroup>`;
    sel.value = state.settingsTarget;

    if (defSel) {
      defSel.innerHTML = `<option value="">(자동 선택)</option>` + state.models
        .filter((m) => !m.is_drafter)
        .map((m) => `<option value="${esc(m.id)}">${esc(m.id)}</option>`)
        .join("");
      const preferred = state.globalDefaults?.default_model;
      if (preferred && !Array.from(defSel.options).some((o) => o.value === preferred)) {
        defSel.add(new Option(`${preferred} (저장된 값)`, preferred));
      }
    }

    loadSettingsIntoForm();
  }

  function updateSettingsStatus() {
    const stale = state.settingsDirty && state.registryRevision !== state.settingsRevision;
    const pending = state.engine?.reload_required && state.settingsTarget === state.engine.current_model_id;
    $("#st-edit-status").textContent = state.settingsSaving ? "저장 중…"
      : stale ? "편집 중 서버 설정이 변경됐습니다. 입력한 값은 유지됩니다."
      : state.settingsDirty ? "저장하지 않은 변경 사항이 있습니다."
      : pending ? "저장된 설정을 적용하려면 모델을 재로드하세요." : "";
    $("#btn-st-discard").hidden = !state.settingsDirty;
    $("#btn-st-save").disabled = $("#btn-st-save-reload").disabled = state.settingsSaving || stale;
    $("#settings-target-select").disabled = state.settingsSaving;
    $("#settings-form").inert = state.settingsSaving;
  }

  function canDiscardSettings() {
    return !state.settingsSaving && (!state.settingsDirty || confirm("저장하지 않은 설정 변경을 버리시겠습니까?"));
  }

  function changeSettingsTarget(target) {
    if (target === state.settingsTarget) return true;
    if (!canDiscardSettings()) return false;
    state.settingsDirty = false;
    state.settingsTarget = target;
    populateSettingsTargetSelect();
    return true;
  }

  function syncQuickChips() {
    const form = $("#settings-form");
    if (!form) return;
    const ctxVal = String(form.elements.ctx_size?.value || "");
    const slotsVal = String(form.elements.parallel_slots?.value || "");
    const nglVal = String(form.elements.ngl?.value || "");
    const kvK = form.elements.cache_type_k?.value;
    const kvV = form.elements.cache_type_v?.value;

    $$(".st-quick", form).forEach((btn) => {
      const f = btn.dataset.field;
      const cur = f === "ctx_size" ? ctxVal : f === "parallel_slots" ? slotsVal : nglVal;
      btn.classList.toggle("active", cur === btn.dataset.val);
    });
    $$(".st-kv-quick", form).forEach((btn) => {
      btn.classList.toggle("active", kvK === btn.dataset.val && kvV === btn.dataset.val);
    });
  }

  function loadSettingsIntoForm() {
    const form = $("#settings-form");
    if (!form) return;
    const isGlobal = state.settingsTarget === "__global__";
    const m = isGlobal ? null : state.models.find((x) => x.id === state.settingsTarget);
    const cfg = isGlobal ? (state.globalDefaults || {}) : (m?.config || {});
    state.settingsRevision = state.registryRevision;
    $("#st-apply-all-models").checked = false;

    $$(".model-only-field", $("#panel-settings")).forEach((el) => { el.hidden = isGlobal; });
    $$(".global-only-field", $("#panel-settings")).forEach((el) => { el.hidden = !isGlobal; });
    $("#settings-preset-bar").hidden = isGlobal;
    $$(".global-only-field :is(input,select)", form).forEach((el) => { el.disabled = !isGlobal; });
    $$(".model-only-field :is(input,select)", form).forEach((el) => { el.disabled = isGlobal; });

    if (isGlobal) {
      $("#settings-target-sub").textContent = "새 모델과 기본 동작에 적용되는 전역 엔진 설정 (engine_config.json → engine)";
      $("#st-native-ctx-hint").textContent = "전역 기본 컨텍스트 및 KV 캐시";
      $("#st-card4-title").textContent = "전역 시작 동작 & 자동 업데이트";
      $("#st-card4-sub").textContent = "서버 부팅 시 기본 모델 로드 및 llama.cpp 업데이트 체크";
      $("#btn-st-reset").hidden = true;
    } else if (m) {
      $("#settings-target-sub").textContent = `${m.id} · ${m.size_gb} GB · ${m.architecture || "gguf"} · ${m.quantization}`;
      $("#st-native-ctx-hint").textContent = `네이티브 최대 컨텍스트: ${m.native_context ? m.native_context.toLocaleString() : "미상"} tok`;
      $("#st-card4-title").textContent = "별칭 · Speculative Decoding · 런타임 LoRA";
      $("#st-card4-sub").textContent = "OpenAI API 별칭, 투기적 디코딩 및 연결된 LoRA 어댑터";
      $("#btn-st-reset").hidden = false;
    }

    const valueFields = [
      "alias", "ctx_size", "gpu", "main_gpu", "tensor_split", "ngl", "fit", "fit_target_mb",
      "flash_attn", "cache_type_k", "cache_type_v", "parallel_slots", "kv_unified_per_slot",
      "batch_size", "ubatch_size", "cache_ram_mb", "slot_prompt_similarity",
      "threads", "threads_batch", "n_cpu_moe", "spec_type", "drafter_path", "spec_draft_n_max",
      "reasoning", "reasoning_effort", "reasoning_format", "reasoning_budget",
      "temp", "top_p", "top_k", "min_p", "repeat_penalty", "repeat_last_n",
      "presence_penalty", "frequency_penalty", "default_model",
    ];
    for (const f of valueFields) {
      const el = form.elements[f];
      if (el && cfg[f] !== undefined && cfg[f] !== null) el.value = cfg[f];
      else if (el && (f === "alias" || f === "tensor_split" || f === "drafter_path" || f === "reasoning_effort" || f === "default_model")) el.value = "";
    }

    const boolFields = [
      "kv_unified", "cont_batching", "cache_prompt", "repack", "op_offload",
      "mlock", "no_mmap", "cpu_moe",
      "auto_load_default_model", "check_llama_update_on_start", "auto_update_llama_cpp",
    ];
    for (const cb of boolFields) {
      const el = form.elements[cb];
      if (el) el.checked = Boolean(cfg[cb]);
    }

    if (!isGlobal && m) {
      renderAttachedLoras("st", cfg.loras);
      $("#st-cli-preview").textContent = m.cli_preview || "";
    }
    ++previewSequence;
    clearTimeout(previewTimer);
    syncQuickChips();
    updateSettingsStatus();
  }

  function readSettingsForm() {
    const form = $("#settings-form");
    const isGlobal = state.settingsTarget === "__global__";
    const base = isGlobal
      ? { ...(state.globalDefaults || {}) }
      : { ...(state.models.find((x) => x.id === state.settingsTarget)?.config || {}) };

    const intFields = [
      "ctx_size", "main_gpu", "fit_target_mb", "parallel_slots", "kv_unified_per_slot",
      "batch_size", "ubatch_size", "cache_ram_mb", "threads", "threads_batch",
      "n_cpu_moe", "spec_draft_n_max", "reasoning_budget", "top_k", "repeat_last_n",
    ];
    const floatFields = [
      "slot_prompt_similarity", "temp", "top_p", "min_p",
      "repeat_penalty", "presence_penalty", "frequency_penalty",
    ];
    const strFields = [
      "alias", "gpu", "tensor_split", "ngl", "fit", "flash_attn",
      "cache_type_k", "cache_type_v", "spec_type", "drafter_path",
      "reasoning", "reasoning_effort", "reasoning_format", "default_model",
    ];
    const boolFields = [
      "kv_unified", "cont_batching", "cache_prompt", "repack", "op_offload",
      "mlock", "no_mmap", "cpu_moe",
      "auto_load_default_model", "check_llama_update_on_start", "auto_update_llama_cpp",
    ];

    for (const f of [...intFields, ...floatFields]) {
      const el = form.elements[f];
      if (el && !el.disabled && Number.isFinite(el.valueAsNumber)) base[f] = el.valueAsNumber;
    }
    for (const f of strFields) {
      const el = form.elements[f];
      if (el && !el.disabled) base[f] = el.value;
    }
    for (const f of boolFields) {
      const el = form.elements[f];
      if (el && !el.disabled) base[f] = el.checked;
    }

    if (!isGlobal) base.loras = readAttachedLoras("st");
    return base;
  }

  let previewSequence = 0;
  let previewTimer;
  function settingsEdited() {
    state.settingsDirty = true;
    syncQuickChips();
    updateSettingsStatus();
    clearTimeout(previewTimer);
    const seq = ++previewSequence;
    const target = state.settingsTarget;
    if (!target || target === "__global__") return;
    previewTimer = setTimeout(async () => {
      try {
        const res = await api(`/api/models/${encodeURIComponent(target)}/preview-cmd`, {
          method: "POST",
          body: JSON.stringify(readSettingsForm()),
        });
        if (seq === previewSequence) $("#st-cli-preview").textContent = res.command || "";
      } catch (err) {
        if (seq === previewSequence) $("#st-cli-preview").textContent = `설정을 확인하세요. ${err.message}`;
      }
    }, 160);
  }

  function initSettingsTab() {
    const form = $("#settings-form");
    $("#settings-target-select").addEventListener("change", (e) => {
      if (!changeSettingsTarget(e.target.value)) e.target.value = state.settingsTarget;
    });
    $("#btn-st-discard").addEventListener("click", async () => {
      if (!canDiscardSettings()) return;
      state.settingsDirty = false;
      await refreshModelsAndLoras();
    });

    $("#btn-open-json-from-tab").addEventListener("click", openJsonConfigDialog);

    form.addEventListener("input", settingsEdited);
    form.addEventListener("submit", (e) => e.preventDefault());

    $$(".st-quick", form).forEach((btn) => {
      btn.addEventListener("click", () => {
        const el = form.elements[btn.dataset.field];
        if (el) {
          el.value = btn.dataset.val;
          settingsEdited();
        }
      });
    });

    $$(".st-kv-quick", form).forEach((btn) => {
      btn.addEventListener("click", () => {
        form.elements.cache_type_k.value = btn.dataset.val;
        form.elements.cache_type_v.value = btn.dataset.val;
        settingsEdited();
      });
    });

    $$(".st-preset").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!state.settingsTarget || state.settingsTarget === "__global__") return;
        if (!canDiscardSettings()) return;
        try {
          await api(`/api/models/${encodeURIComponent(state.settingsTarget)}/preset/${btn.dataset.preset}`, { method: "POST" });
          state.settingsDirty = false;
          toast(`'${btn.dataset.preset}' 프리셋이 적용되었습니다.`, "success");
          await refreshModelsAndLoras();
        } catch (err) {
          toast(err.message, "error");
        }
      });
    });

    $("#btn-st-reset").addEventListener("click", async () => {
      if (!state.settingsTarget || state.settingsTarget === "__global__") return;
      if (!canDiscardSettings()) return;
      try {
        await api(`/api/models/${encodeURIComponent(state.settingsTarget)}/reset-config`, { method: "POST" });
        state.settingsDirty = false;
        toast("Hermes/하드웨어 기본값으로 복원되었습니다.", "info");
        await refreshModelsAndLoras();
      } catch (err) {
        toast(err.message, "error");
      }
    });

    async function saveSettings(andReload) {
      const target = state.settingsTarget;
      if (!target || state.settingsSaving) return;
      if (!form.reportValidity()) return;
      state.settingsSaving = true;
      updateSettingsStatus();
      const revision = state.settingsRevision;
      try {
        const payload = readSettingsForm();
        if (target === "__global__") {
          const applyAll = $("#st-apply-all-models").checked;
          const res = await api("/api/config/global", {
            method: "PUT",
            body: JSON.stringify({ engine: payload, revision, apply_to_all_models: applyAll, reload_if_active: andReload }),
          });
          state.globalDefaults = res.engine;
          if (res.reload_error) {
            toast(`전역 설정은 저장했지만 모델 재로드에 실패했습니다. ${res.reload_error}`, "error");
          } else {
            toast(andReload && res.server_engine?.current_model_id ? "전역 설정 저장 및 활성 모델 재로드 완료!" : "전역 엔진 기본값이 저장되었습니다.", "success");
          }
        } else {
          await api(`/api/models/${encodeURIComponent(target)}/config`, {
            method: "PUT",
            body: JSON.stringify({ config: payload, revision, reload_if_active: false }),
          });
          toast("모델 설정이 저장되었습니다.", "success");
        }
        state.settingsDirty = false;
        await refreshModelsAndLoras();
        if (andReload && target !== "__global__") await loadModelById(target, true);
      } catch (err) {
        toast(`설정 저장 실패: ${err.message}`, "error");
        if (err.status === 409) await refreshModelsAndLoras();
      } finally {
        state.settingsSaving = false;
        updateSettingsStatus();
      }
    }

    $("#btn-st-save").addEventListener("click", () => saveSettings(false));
    $("#btn-st-save-reload").addEventListener("click", () => saveSettings(true));
  }

  /* ===================== Basalt-Style Live JSON Config Editor ===================== */
  function jsonHighlight(line) {
    return line.replace(/("(?:[^"\\]|\\.)*"?)(\s*:)?|(\/\/.*)|(-?\d[\w.+-]*|\b(?:true|false|null)\b)|[^"/\d\-tfn]+|./g, (all, str, colon, note, word) => {
      const cls = str ? (colon ? "jk" : "js") : note ? "jc" : word ? "jn" : "";
      if (cls === "jk") return `<span class="jk">${esc(str)}</span>${esc(colon)}`;
      return cls ? `<span class="${cls}">${esc(all)}</span>` : esc(all);
    });
  }

  function computeLineDiff(oldText, newText) {
    const a = oldText.split("\n"), b = newText.split("\n");
    let head = 0, tail = 0;
    while (head < a.length && head < b.length && a[head] === b[head]) head++;
    while (tail < a.length - head && tail < b.length - head && a[a.length - 1 - tail] === b[b.length - 1 - tail]) tail++;
    const n = a.length - head - tail, m = b.length - head - tail;
    // Guard memory for huge diffs
    if (n * m > 250000) {
      return [
        ...a.slice(0, head).map((x) => [" ", x]),
        ...a.slice(head, a.length - tail).map((x) => ["-", x]),
        ...b.slice(head, b.length - tail).map((x) => ["+", x]),
        ...b.slice(b.length - tail).map((x) => [" ", x]),
      ];
    }
    const L = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        L[i][j] = a[head + i] === b[head + j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
      }
    }
    const out = b.slice(0, head).map((x) => [" ", x]);
    for (let i = 0, j = 0; i < n || j < m; ) {
      if (i < n && j < m && a[head + i] === b[head + j]) { out.push([" ", b[head + j]]); i++; j++; }
      else if (i < n && (j >= m || L[i + 1][j] >= L[i][j + 1])) out.push(["-", a[head + i++]]);
      else out.push(["+", b[head + j++]]);
    }
    out.push(...b.slice(b.length - tail).map((x) => [" ", x]));
    return out;
  }

  function updateJsonGutter() {
    const ta = $("#jcfg-textarea");
    const count = (ta.value.match(/\n/g) || []).length + 1;
    let nums = "";
    for (let i = 1; i <= count; i++) nums += (i === 1 ? "" : "\n") + i;
    $("#jcfg-gutter").textContent = nums;
    $("#jcfg-gutter").scrollTop = ta.scrollTop;
  }

  function renderJsonDiff() {
    const diffRows = computeLineDiff(state.jcfg.baseText, state.jcfg.draft);
    const changed = diffRows.filter((r) => r[0] !== " ").length;
    $("#jcfg-diff-badge").textContent = String(changed);

    let lineNo = 0;
    $("#jcfg-diff-pane").innerHTML = diffRows
      .map(([op, text]) => {
        if (op !== "-") lineNo++;
        const cls = op === "+" ? "ad" : op === "-" ? "rm" : "";
        const num = op === "-" ? "-" : `${lineNo} ${op === "+" ? "+" : " "}`;
        return `<div class="jdiff-row ${cls}"><i>${num}</i><span>${jsonHighlight(text) || " "}</span></div>`;
      })
      .join("");
  }

  function updateJsonButtonsAndStatus() {
    const dirty = state.jcfg.draft !== state.jcfg.baseText;
    const dot = $("#jcfg-status-dot");
    const msg = $("#jcfg-status-msg");

    const { saving, conflict } = state.jcfg;
    $("#btn-jcfg-revert").disabled = !dirty || saving;
    $("#btn-jcfg-refresh").hidden = !conflict;
    $("#btn-jcfg-close").disabled = saving;
    $("#jcfg-textarea").readOnly = saving;
    const canSave = dirty && state.jcfg.ok && !conflict && !saving;
    $("#btn-jcfg-save").disabled = !canSave;
    $("#btn-jcfg-save-reload").disabled = !canSave;

    if (saving) {
      dot.dataset.state = "checking";
      msg.textContent = "설정을 저장하고 있습니다…";
    } else if (state.jcfg.error) {
      dot.dataset.state = "bad";
      msg.textContent = state.jcfg.error;
    } else if (conflict) {
      dot.dataset.state = "bad";
      msg.textContent = "편집 중 설정이 변경됐습니다. 필요한 내용을 복사한 뒤 최신 설정을 불러오세요.";
    } else if (!dirty) {
      dot.dataset.state = "clean";
      msg.textContent = "저장된 상태 (변경 없음)";
    } else if (!state.jcfg.ok && state.jcfg.problems.length) {
      const p = state.jcfg.problems[0];
      dot.dataset.state = "bad";
      msg.textContent = `Line ${p.line}: ${p.message}` + (state.jcfg.problems.length > 1 ? ` (+${state.jcfg.problems.length - 1})` : "");
    } else if (!state.jcfg.ok) {
      dot.dataset.state = "checking";
      msg.textContent = "설정 검증 중…";
    } else {
      dot.dataset.state = "ok";
      msg.textContent = "유효한 설정 — 저장 가능합니다 (Ctrl+S)";
    }
  }

  function scheduleJsonCheck() {
    clearTimeout(state.jcfg.checkTimer);
    state.jcfg.error = "";
    state.jcfg.ok = state.jcfg.draft === state.jcfg.baseText;
    state.jcfg.problems = [];
    updateJsonButtonsAndStatus();
    if (state.jcfg.ok || state.jcfg.conflict) return;
    state.jcfg.checkTimer = setTimeout(async () => {
      const { draft: sent, revision } = state.jcfg;
      try {
        const res = await api("/api/config/check", { method: "POST", body: JSON.stringify({ text: sent }) });
        if (sent !== state.jcfg.draft || revision !== state.jcfg.revision) return;
        state.jcfg.conflict = revision !== res.revision;
        state.jcfg.ok = Boolean(res.ok);
        state.jcfg.problems = res.problems || [];
      } catch (err) {
        if (sent !== state.jcfg.draft || revision !== state.jcfg.revision) return;
        state.jcfg.ok = false;
        state.jcfg.problems = [{ line: 1, message: err.message }];
      }
      updateJsonButtonsAndStatus();
    }, 240);
  }

  async function openJsonConfigDialog() {
    const dlg = $("#json-config-dialog");
    try {
      clearTimeout(state.jcfg.checkTimer);
      const data = await api("/api/config/read", { method: "POST" });
      state.jcfg.conflict = false;
      state.jcfg.error = "";
      state.jcfg.baseText = data.text || "";
      state.jcfg.draft = data.text || "";
      state.jcfg.revision = data.revision || "";
      state.jcfg.ok = true;
      state.jcfg.problems = [];
      $("#jcfg-file-path").textContent = `${data.file} · 단축키 지원: ctx, kv, gpu_slot, vram_reserve_mib, // 주석`;
      $("#jcfg-textarea").value = state.jcfg.draft;
      setJsonEditorMode("edit");
      updateJsonGutter();
      renderJsonDiff();
      updateJsonButtonsAndStatus();
      if (!dlg.open) dlg.showModal();
    } catch (err) {
      toast(`설정 파일 읽기 실패: ${err.message}`, "error");
    }
  }

  function setJsonEditorMode(mode) {
    state.jcfg.mode = mode;
    $("#btn-jcfg-mode-edit").classList.toggle("active", mode === "edit");
    $("#btn-jcfg-mode-diff").classList.toggle("active", mode === "diff");
    $("#jcfg-edit-pane").hidden = mode !== "edit";
    $("#jcfg-diff-pane").hidden = mode !== "diff";
    if (mode === "diff") renderJsonDiff();
  }

  function initJsonConfigDialog() {
    const dlg = $("#json-config-dialog");
    const ta = $("#jcfg-textarea");
    $("#btn-json-config").addEventListener("click", openJsonConfigDialog);
    function mayDiscard() {
      return !state.jcfg.saving && (state.jcfg.draft === state.jcfg.baseText || confirm("저장하지 않은 JSON 변경을 버리시겠습니까?"));
    }
    $("#btn-jcfg-close").addEventListener("click", () => {
      if (mayDiscard()) dlg.close();
    });
    dlg.addEventListener("cancel", (e) => { if (!mayDiscard()) e.preventDefault(); });
    dlg.addEventListener("close", () => clearTimeout(state.jcfg.checkTimer));
    $("#btn-jcfg-refresh").addEventListener("click", () => {
      if (mayDiscard()) openJsonConfigDialog();
    });
    window.addEventListener("beforeunload", (e) => {
      if (state.settingsDirty || (dlg.open && state.jcfg.draft !== state.jcfg.baseText)) {
        e.preventDefault();
        e.returnValue = true;
      }
    });
    $("#btn-jcfg-mode-edit").addEventListener("click", () => setJsonEditorMode("edit"));
    $("#btn-jcfg-mode-diff").addEventListener("click", () => setJsonEditorMode("diff"));

    ta.addEventListener("scroll", () => { $("#jcfg-gutter").scrollTop = ta.scrollTop; });
    ta.addEventListener("input", () => {
      state.jcfg.draft = ta.value;
      updateJsonGutter();
      renderJsonDiff();
      scheduleJsonCheck();
    });
    ta.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (!$("#btn-jcfg-save").disabled) saveJsonConfig(false);
      } else if (e.key === "Tab" && !e.shiftKey && !ta.readOnly) {
        e.preventDefault();
        const s = ta.selectionStart, end = ta.selectionEnd;
        ta.value = ta.value.slice(0, s) + "  " + ta.value.slice(end);
        ta.setSelectionRange(s + 2, s + 2);
        ta.dispatchEvent(new Event("input"));
      }
    });

    $("#btn-jcfg-revert").addEventListener("click", () => {
      clearTimeout(state.jcfg.checkTimer);
      state.jcfg.error = "";
      state.jcfg.draft = state.jcfg.baseText;
      ta.value = state.jcfg.draft;
      state.jcfg.ok = true;
      state.jcfg.problems = [];
      updateJsonGutter();
      renderJsonDiff();
      updateJsonButtonsAndStatus();
    });

    async function saveJsonConfig(andReload) {
      if (state.jcfg.saving || !state.jcfg.ok || state.jcfg.conflict) return;
      state.jcfg.saving = true;
      updateJsonButtonsAndStatus();
      try {
        const res = await api("/api/config/save", {
          method: "POST",
          body: JSON.stringify({ text: state.jcfg.draft, revision: state.jcfg.revision, reload_if_active: andReload }),
        });
        state.jcfg.baseText = res.text;
        state.jcfg.draft = res.text;
        state.jcfg.revision = res.revision;
        state.jcfg.error = res.reload_error ? `저장 완료 · 모델 재로드 실패 · ${res.reload_error}` : "";
        state.jcfg.ok = true;
        state.jcfg.problems = [];
        ta.value = res.text;
        updateJsonGutter();
        renderJsonDiff();
        updateJsonButtonsAndStatus();

        await refreshModelsAndLoras();
      } catch (err) {
        state.jcfg.conflict = err.status === 409;
        state.jcfg.error = `저장 실패 · ${err.message}`;
      } finally {
        state.jcfg.saving = false;
        updateJsonButtonsAndStatus();
      }
    }

    $("#btn-jcfg-save").addEventListener("click", () => saveJsonConfig(false));
    $("#btn-jcfg-save-reload").addEventListener("click", () => saveJsonConfig(true));
  }

  /* ===================== Boot ===================== */
  async function init() {
    initTheme();
    initTabs();
    initDialogFallback();
    initLogControls();
    initConfigDialog();
    initSettingsTab();
    initJsonConfigDialog();
    initUpdaterDialog();
    initHFControls();
    initPlayground();

    $("#quick-model-select").addEventListener("change", renderEngineHeader);
    $("#btn-quick-load").addEventListener("click", () => {
      const id = $("#quick-model-select").value;
      loadModelById(id, id === state.engine?.current_model_id && state.engine?.reload_required);
    });
    $("#btn-quick-unload").addEventListener("click", async () => {
      await api("/api/models/unload", { method: "POST" });
      toast("모델이 언로드되어 VRAM이 해제되었습니다.", "info");
      await refreshModelsAndLoras();
    });
    $("#btn-unload-vram").addEventListener("click", async () => {
      await api("/api/models/unload", { method: "POST" });
      toast("모델이 언로드되어 VRAM이 해제되었습니다.", "info");
      await refreshModelsAndLoras();
    });
    $("#btn-rescan-models").addEventListener("click", async () => {
      const r = await api("/api/models/rescan", { method: "POST" });
      toast(`재스캔 완료: 모델 ${r.models_count}개, LoRA ${r.loras_count}개`, "success");
      await refreshModelsAndLoras();
    });
    $("#model-filter").addEventListener("input", renderModelsGrid);
    $("#btn-apply-live-lora").addEventListener("click", applyLiveLoras);

    $("#btn-copy-endpoint").addEventListener("click", async () => {
      const url = $("#endpoint-label").textContent;
      await navigator.clipboard.writeText(url);
      toast(`복사됨: ${url}`, "success");
    });

    window.addEventListener("resize", () => requestAnimationFrame(drawSpeedChart));

    try {
      const st = await api("/api/status");
      state.server = st.server;
      state.engine = st.engine;
      state.telemetry = st.telemetry;
      state.updater = st.updater || null;
      state.devices = st.devices || [];
      state.globalDefaults = st.global_defaults || null;
      if (st.server?.models_dir) {
        $("#model-dirs-info").textContent = `로컬 모델 경로: ${st.server.models_dir}`;
      }
      updateDeviceHints();
      renderTelemetry();
      renderUpdater();
    } catch {}

    await refreshModelsAndLoras();
    connectWS();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
