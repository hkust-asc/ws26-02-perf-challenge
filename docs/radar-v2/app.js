(function () {
  "use strict";

  const DATA = window.RADAR_V2_DATA;
  if (!DATA || !Array.isArray(DATA.participants)) {
    console.error("RADAR_V2_DATA missing.");
    return;
  }

  const SERIES_COLORS = [
    { stroke: "#38bdf8", fill: "rgba(56, 189, 248, 0.18)", name: "cyan" },
    { stroke: "#f59e0b", fill: "rgba(245, 158, 11, 0.17)", name: "amber" },
    { stroke: "#34d399", fill: "rgba(52, 211, 153, 0.17)", name: "emerald" },
    { stroke: "#fb7185", fill: "rgba(251, 113, 133, 0.17)", name: "coral" },
  ];

  const ANGLES_V2_DEG = [-67.5, -22.5, 22.5, 67.5, 112.5, 157.5, -157.5, -112.5];
  const ANGLES_OLD_DEG = [-90, -18, 54, 126, 198];

  const PRESET_SHORT_LABELS = {
    top4: "Top 4 Sub-16ms",
    efficiency: "Efficiency Monsters",
    old_broke: "Old 5-Axis Bug",
    leap_vs_plateau: "CUDA vs PyTorch",
  };

  const byId = new Map(DATA.participants.map((p) => [p.id, p]));

  const state = {
    selectedIds: ["wylited", "Benson-mk", "Tyrcnex", "nooobkevin"],
    focusedId: "wylited",
    activePresetId: "top4",
    viewMode: "v2", // "v2" | "compare"
    organizerMode: false,
    filter: "all",
    search: "",
    sortKey: "rank",
    sortDir: "asc",
    pinnedAxis: null, // { axisKey, chartType, handle }
    menuOpen: false,
  };

  const $ = (id) => document.getElementById(id);

  function esc(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtMs(ms) {
    if (ms == null) return "—";
    if (ms >= 1000) return `${ms.toLocaleString("en-US", { maximumFractionDigits: 1 })} ms`;
    return `${ms.toFixed(2)} ms`;
  }

  function fmtWrel(val) {
    if (val == null) return "—";
    if (val === 0) return "0";
    if (val < 1e-3) return val.toExponential(2);
    return val.toFixed(3);
  }

  function scoreClass(v) {
    if (v <= 0) return "score-zero";
    if (v >= 8.0) return "score-high";
    if (v >= 5.0) return "score-mid";
    return "score-low";
  }

  function getColorForId(id) {
    const idx = state.selectedIds.indexOf(id);
    return idx >= 0 ? SERIES_COLORS[idx % SERIES_COLORS.length] : null;
  }

  function getSelectedParticipants() {
    return state.selectedIds.map((id) => byId.get(id)).filter(Boolean);
  }

  function getOrderedSeries(selected) {
    const items = selected.map((p, idx) => ({
      p,
      col: SERIES_COLORS[idx % SERIES_COLORS.length],
      isFocused: p.id === state.focusedId,
    }));
    return items.sort((a, b) => Number(a.isFocused) - Number(b.isFocused));
  }

  // ---------- KPI Strip ----------
  function renderKpis() {
    const s = DATA.summary_stats;
    const fastest = DATA.participants.find((p) => p.public_fields.rank === 1);
    const fastestMs = fastest ? fastest.public_fields.median_ms : 11.69;
    const fastestX = fastest ? fastest.public_fields.speedup_vs_cpu : 3789;
    $("kpi-strip").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-val accent-cyan">${s.total_registered} Registered</div>
        <div class="kpi-lbl">${s.passing_latest} pass · ${s.failed_latest} fail · ${s.active_no_pr} no-PR · ${s.unprovisioned} unprov</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val accent-amber">${s.old_saturated_gpu5} → 0 Saturated</div>
        <div class="kpi-lbl">Old 5/5/5 broken (11.7–55.5 ms)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val accent-coral">${s.old_false_positive_caps + s.old_silent_zero_bugs} Bugs Fixed</div>
        <div class="kpi-lbl">${s.old_false_positive_caps} comment caps + ${s.old_silent_zero_bugs} silent zero</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val accent-emerald">${fastestMs.toFixed(2)} ms Best</div>
        <div class="kpi-lbl">${fastestX.toLocaleString("en-US", { maximumFractionDigits: 0 })}× vs 44.3 s CPU on V100</div>
      </div>
    `;
    $("footer-meta").textContent = `Dataset: ${s.total_registered} users · Schema v${DATA.schema_version}`;
  }

  // ---------- Presets & Overlay Chips ----------
  function renderPresets() {
    const bar = $("preset-bar");
    bar.innerHTML = DATA.presets
      .map((preset) => {
        const shortLabel = PRESET_SHORT_LABELS[preset.id] || preset.label;
        return `
        <button type="button" class="preset-btn ${state.activePresetId === preset.id ? "active" : ""}" data-preset="${esc(preset.id)}" title="${esc(preset.label)}">
          ${esc(shortLabel)}
        </button>`;
      })
      .join("");

    const active = DATA.presets.find((p) => p.id === state.activePresetId);
    $("preset-caption").textContent = active
      ? active.subtitle
      : "Custom overlay — click any row in the 33-participant table to add/remove (max 4).";

    const chips = $("overlay-chips");
    const selected = getSelectedParticipants();
    chips.innerHTML = selected
      .map((p, idx) => {
        const col = SERIES_COLORS[idx % SERIES_COLORS.length];
        const pub = p.public_fields;
        const prTag = pub.pr_number ? `#${pub.pr_number} ` : "";
        const focusedCls = state.focusedId === p.id ? "focused" : "";
        return `
          <span class="overlay-chip ${focusedCls}" data-focus-id="${esc(p.id)}" title="Click to inspect evidence card">
            <span class="chip-swatch" style="background:${col.stroke}"></span>
            <span>${esc(prTag + pub.github_login)}</span>
            <button type="button" class="chip-remove" data-remove-id="${esc(p.id)}" aria-label="Remove ${esc(pub.github_login)}">×</button>
          </span>`;
      })
      .join("");
    $("overlay-count-label").textContent = `${selected.length} / 4 selected`;
  }

  // ---------- SVG Radar Builders ----------
  function polar(cx, cy, r, deg) {
    const rad = (deg * Math.PI) / 180;
    return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
  }

  function renderNewRadarSvg() {
    const host = $("new-radar-host");
    const cx = 278;
    const cy = 198;
    const radius = 124;
    const axes = DATA.axes;
    const selected = getSelectedParticipants();

    const bgLeft = `<path d="M ${cx} ${cy - radius} A ${radius} ${radius} 0 0 0 ${cx} ${cy + radius} Z" fill="rgba(56, 189, 248, 0.065)" />`;
    const bgRight = `<path d="M ${cx} ${cy - radius} A ${radius} ${radius} 0 0 1 ${cx} ${cy + radius} Z" fill="rgba(245, 158, 11, 0.065)" />`;

    const rings = [10, 8, 6, 4, 2]
      .map((lvl) => {
        const r = (radius * lvl) / 10;
        const pts = ANGLES_V2_DEG.map((a) => polar(cx, cy, r, a).map((n) => n.toFixed(1)).join(",")).join(" ");
        const stroke = lvl === 10 ? "#33476b" : "#1e2d4a";
        const sw = lvl === 10 ? "1.5" : "1";
        return `<polygon points="${pts}" fill="none" stroke="${stroke}" stroke-width="${sw}" />`;
      })
      .join("");

    const spokes = ANGLES_V2_DEG.map((a, idx) => {
      const [x2, y2] = polar(cx, cy, radius, a);
      const hemiStroke = axes[idx].hemisphere === "technical" ? "rgba(245,158,11,0.28)" : "rgba(56,189,248,0.28)";
      return `<line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${hemiStroke}" stroke-width="1" />`;
    }).join("");

    const divider = `<line x1="${cx}" y1="${cy - radius - 20}" x2="${cx}" y2="${cy + radius + 20}" stroke="#475569" stroke-width="1.2" stroke-dasharray="4 4" />`;

    const ticks = [2, 4, 6, 8, 10]
      .map((lvl) => {
        const ty = cy - (radius * lvl) / 10 + 3.5;
        return `<text x="${cx + 5}" y="${ty.toFixed(1)}" fill="#64748b" font-size="9.5" font-family="var(--mono)">${lvl}</text>`;
      })
      .join("");

    const ordered = getOrderedSeries(selected);
    const polygons = ordered
      .map(({ p, col, isFocused }) => {
        const scores = p.public_fields.scores_v2;
        const pts = axes
          .map((ax, aIdx) => {
            const v = Math.max(0, Math.min(10, Number(scores[ax.key] || 0)));
            return polar(cx, cy, (radius * v) / 10, ANGLES_V2_DEG[aIdx])
              .map((n) => n.toFixed(1))
              .join(",");
          })
          .join(" ");
        const sw = isFocused ? "2.8" : "2.1";
        return `<polygon class="radar-poly" data-handle="${esc(p.id)}" points="${pts}" fill="${col.fill}" stroke="${col.stroke}" stroke-width="${sw}" stroke-linejoin="round" />`;
      })
      .join("");

    const dots = ordered
      .map(({ p, col }) => {
        const scores = p.public_fields.scores_v2;
        return axes
          .map((ax, aIdx) => {
            const v = Math.max(0, Math.min(10, Number(scores[ax.key] || 0)));
            const [x, y] = polar(cx, cy, (radius * v) / 10, ANGLES_V2_DEG[aIdx]);
            return `
              <circle class="radar-vertex" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.3" fill="${col.stroke}" stroke="#0b1120" stroke-width="1.8" data-axis="${esc(ax.key)}" data-handle="${esc(p.id)}" data-chart="v2" />
              <circle class="radar-vertex-hit" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="13" fill="transparent" data-axis="${esc(ax.key)}" data-handle="${esc(p.id)}" data-chart="v2" />`;
          })
          .join("");
      })
      .join("");

    const labels = axes
      .map((ax, idx) => {
        const deg = ANGLES_V2_DEG[idx];
        const lr = radius + 16;
        const [lx, ly] = polar(cx, cy, lr, deg);
        const rad = (deg * Math.PI) / 180;
        const isRight = Math.cos(rad) >= 0;
        const sinVal = Math.sin(rad);
        const anchor = isRight ? "start" : "end";
        const xAdj = isRight ? lx + 5 : lx - 5;
        const yAdj = ly + (sinVal > 0.6 ? 12 : sinVal < -0.6 ? -12 : -2);
        const enColor = ax.hemisphere === "technical" ? "#fde68a" : "#bae6fd";
        const isActive = state.pinnedAxis && state.pinnedAxis.chartType === "v2" && state.pinnedAxis.axisKey === ax.key;
        const hitW = 132;
        const hitX = isRight ? xAdj - 5 : xAdj - hitW + 5;
        const hitY = yAdj - 14;
        const activeCls = isActive ? "active-axis" : "";
        const hemiCls = ax.hemisphere === "technical" ? "tech-axis" : "agentic-axis";
        return `
          <g class="radar-axis-label ${hemiCls} ${activeCls}" data-axis="${esc(ax.key)}" data-chart="v2" role="button" tabindex="0" aria-label="Inspect ${esc(ax.en)}">
            <rect class="axis-hit-bg" x="${hitX.toFixed(1)}" y="${hitY.toFixed(1)}" width="${hitW}" height="34" rx="7" fill="transparent" stroke="transparent" stroke-width="1" />
            <text x="${xAdj.toFixed(1)}" y="${yAdj.toFixed(1)}" text-anchor="${anchor}" fill="${enColor}" font-size="12" font-weight="700">${esc(ax.en)}</text>
            <text x="${xAdj.toFixed(1)}" y="${(yAdj + 14).toFixed(1)}" text-anchor="${anchor}" fill="#8fa1bf" font-size="10.5">${esc(ax.zh)}</text>
          </g>`;
      })
      .join("");

    const emptyHint =
      selected.length === 0
        ? `<text x="${cx}" y="${cy}" text-anchor="middle" fill="#64748b" font-size="13">Select a preset or click rows below to plot</text>`
        : "";

    host.innerHTML = `
      <svg width="556" height="396" viewBox="0 0 556 396" role="img" aria-label="Radar 2.0 8-Axis Comparison Chart">
        ${bgLeft}${bgRight}${rings}${spokes}${divider}${ticks}${polygons}${dots}${labels}${emptyHint}
      </svg>
    `;
    bindSvgTooltips(host);
  }

  function renderOldRadarSvg() {
    const host = $("old-radar-host");
    const cx = 278;
    const cy = 204;
    const radius = 122;
    const axes = DATA.old_axes;
    const selected = getSelectedParticipants();

    const rings = [5, 4, 3, 2, 1]
      .map((lvl) => {
        const r = (radius * lvl) / 5;
        const pts = ANGLES_OLD_DEG.map((a) => polar(cx, cy, r, a).map((n) => n.toFixed(1)).join(",")).join(" ");
        return `<polygon points="${pts}" fill="${lvl === 5 ? "rgba(245,158,11,0.04)" : "none"}" stroke="${lvl === 5 ? "#33476b" : "#1e2d4a"}" stroke-width="${lvl === 5 ? "1.5" : "1"}" />`;
      })
      .join("");

    const spokes = ANGLES_OLD_DEG.map((a) => {
      const [x2, y2] = polar(cx, cy, radius, a);
      return `<line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#24344d" stroke-width="1" />`;
    }).join("");

    const ticks = [1, 2, 3, 4, 5]
      .map((lvl) => {
        const ty = cy - (radius * lvl) / 5 + 3.5;
        return `<text x="${cx + 6}" y="${ty.toFixed(1)}" fill="#64748b" font-size="10" font-family="var(--mono)">${lvl}</text>`;
      })
      .join("");

    const ordered = getOrderedSeries(selected);
    const polygons = ordered
      .map(({ p, col }) => {
        const old = p.public_fields.old_radar;
        if (!old) return "";
        const pts = axes
          .map((ax, aIdx) => {
            const v = Math.max(0, Math.min(5, Number(old.scores[ax.key] || 0)));
            return polar(cx, cy, (radius * v) / 5, ANGLES_OLD_DEG[aIdx])
              .map((n) => n.toFixed(1))
              .join(",");
          })
          .join(" ");
        return `<polygon class="radar-poly" points="${pts}" fill="${col.fill}" stroke="${col.stroke}" stroke-width="2.4" stroke-linejoin="round" />`;
      })
      .join("");

    const dots = ordered
      .map(({ p, col }) => {
        const old = p.public_fields.old_radar;
        if (!old) return "";
        return axes
          .map((ax, aIdx) => {
            const v = Math.max(0, Math.min(5, Number(old.scores[ax.key] || 0)));
            const [x, y] = polar(cx, cy, (radius * v) / 5, ANGLES_OLD_DEG[aIdx]);
            return `
              <circle class="radar-vertex" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.5" fill="${col.stroke}" stroke="#0b1120" stroke-width="1.8" data-axis="${esc(ax.key)}" data-handle="${esc(p.id)}" data-chart="old" />
              <circle class="radar-vertex-hit" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="13" fill="transparent" data-axis="${esc(ax.key)}" data-handle="${esc(p.id)}" data-chart="old" />`;
          })
          .join("");
      })
      .join("");

    const labelCoords = [
      [cx, cy - radius - 28, "middle"],
      [cx + radius + 14, cy - 40, "start"],
      [cx + 82, cy + radius + 16, "middle"],
      [cx - 82, cy + radius + 16, "middle"],
      [cx - radius - 14, cy - 40, "end"],
    ];
    const labels = axes
      .map((ax, idx) => {
        const [lx, ly, anchor] = labelCoords[idx];
        const isActive = state.pinnedAxis && state.pinnedAxis.chartType === "old" && state.pinnedAxis.axisKey === ax.key;
        const hitW = 104;
        const hitX = anchor === "middle" ? lx - hitW / 2 : anchor === "start" ? lx - 6 : lx - hitW + 6;
        return `
          <g class="radar-axis-label ${isActive ? "active-axis" : ""}" data-axis="${esc(ax.key)}" data-chart="old" role="button" tabindex="0" aria-label="Inspect old ${esc(ax.en)}">
            <rect class="axis-hit-bg" x="${hitX.toFixed(1)}" y="${(ly - 14).toFixed(1)}" width="${hitW}" height="34" rx="7" fill="transparent" stroke="transparent" stroke-width="1" />
            <text x="${lx}" y="${ly}" text-anchor="${anchor}" fill="#e2e8f0" font-size="12" font-weight="700">${esc(ax.en)}</text>
            <text x="${lx}" y="${ly + 14}" text-anchor="${anchor}" fill="#8fa1bf" font-size="10.5">${esc(ax.zh)}</text>
          </g>`;
      })
      .join("");

    const hasBugCap = selected.some((p) =>
      (p.public_fields.old_radar?.diagnostic_flags || []).includes("false_positive_requests_cap")
    );
    const bugCallout = hasBugCap
      ? `<text x="${cx - radius - 14}" y="${cy - 6}" text-anchor="end" fill="#fb7185" font-size="10.5" font-weight="700" font-family="var(--mono)">⚠ capped @ 2.0</text>`
      : "";

    host.innerHTML = `
      <svg width="556" height="396" viewBox="0 0 556 396" role="img" aria-label="Old 5-Axis Saturated Radar Chart">
        ${rings}${spokes}${ticks}${polygons}${dots}${labels}${bugCallout}
      </svg>
    `;
    bindSvgTooltips(host);
  }

  // ---------- Tooltips ----------
  function showTooltip(evt, axisKey, chartType, focusHandle) {
    const tt = $("radar-tooltip");
    const selected = getSelectedParticipants();
    if (chartType === "v2") {
      const ax = DATA.axes.find((a) => a.key === axisKey);
      if (!ax) return;
      const rows = selected
        .map((p, idx) => {
          const col = SERIES_COLORS[idx % SERIES_COLORS.length];
          const val = p.public_fields.scores_v2[axisKey];
          return `<div class="tt-row"><span style="color:${col.stroke}">${esc(p.public_fields.github_login)}</span><strong>${val.toFixed(1)} / 10</strong></div>`;
        })
        .join("");
      const focusP = byId.get(focusHandle || state.focusedId) || selected[0];
      const ev = focusP ? focusP.public_fields.evidence_v2[axisKey] : "";
      tt.innerHTML = `
        <div class="tt-title">${esc(ax.en)} · ${esc(ax.zh)}</div>
        <div class="tt-desc">${esc(ax.description)}</div>
        ${rows}
        ${ev ? `<div class="tt-ev"><strong>${esc(focusP.public_fields.github_login)}:</strong> ${esc(ev)}</div>` : ""}
      `;
    } else {
      const ax = DATA.old_axes.find((a) => a.key === axisKey);
      if (!ax) return;
      const rows = selected
        .map((p, idx) => {
          const col = SERIES_COLORS[idx % SERIES_COLORS.length];
          const old = p.public_fields.old_radar;
          const val = old ? `${old.scores[axisKey].toFixed(1)} / 5` : "No review";
          return `<div class="tt-row"><span style="color:${col.stroke}">${esc(p.public_fields.github_login)}</span><strong>${esc(val)}</strong></div>`;
        })
        .join("");
      tt.innerHTML = `
        <div class="tt-title">Old 5-Axis: ${esc(ax.en)} (${esc(ax.zh)})</div>
        ${rows}
      `;
    }
    tt.hidden = false;
    const pad = 14;
    const left = Math.min(window.innerWidth - tt.offsetWidth - pad, evt.clientX + pad);
    const top = Math.min(window.innerHeight - tt.offsetHeight - pad, evt.clientY + pad);
    tt.style.left = `${Math.max(pad, left)}px`;
    tt.style.top = `${Math.max(pad, top)}px`;
  }

  function hideTooltip() {
    $("radar-tooltip").hidden = true;
  }

  function renderAxisReadout() {
    const panel = $("axis-readout");
    const content = $("readout-content");
    if (!state.pinnedAxis) {
      panel.hidden = true;
      content.innerHTML = "";
      return;
    }
    const { axisKey, chartType, handle } = state.pinnedAxis;
    const selected = getSelectedParticipants();
    if (chartType === "v2") {
      const ax = DATA.axes.find((a) => a.key === axisKey);
      if (!ax) {
        panel.hidden = true;
        return;
      }
      const isTech = ax.hemisphere === "technical";
      panel.classList.toggle("tech", isTech);
      const rows = selected.length
        ? selected
            .map((p, idx) => {
              const col = SERIES_COLORS[idx % SERIES_COLORS.length];
              const val = Number(p.public_fields.scores_v2[axisKey] || 0);
              const pct = Math.max(0, Math.min(100, val * 10));
              return `
                <div class="readout-row">
                  <span class="readout-handle" title="${esc(p.public_fields.github_login)}">
                    <span class="chip-swatch" style="background:${col.stroke}"></span>
                    <span>${esc(p.public_fields.github_login)}</span>
                  </span>
                  <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${col.stroke}"></div></div>
                  <span class="readout-val">${val.toFixed(1)}/10</span>
                </div>`;
            })
            .join("")
        : `<div class="preset-caption">No participants currently overlaid.</div>`;
      const focusP = byId.get(handle || state.focusedId) || selected[0];
      const ev = focusP ? focusP.public_fields.evidence_v2[axisKey] : "";
      content.innerHTML = `
        <div class="readout-head">
          <span class="readout-title">${esc(ax.en)} · ${esc(ax.zh)}</span>
          <span class="matrix-axis-tag ${isTech ? "tech" : "agentic"}">${isTech ? "Technical / HPC" : "Agentic / Loop"}</span>
        </div>
        <p class="readout-desc">${esc(ax.description)}</p>
        <div class="readout-rows">${rows}</div>
        ${ev ? `<div class="readout-ev"><strong>${esc(focusP.public_fields.github_login)}:</strong> ${esc(ev)}</div>` : ""}
      `;
    } else {
      const ax = DATA.old_axes.find((a) => a.key === axisKey);
      if (!ax) {
        panel.hidden = true;
        return;
      }
      panel.classList.add("tech");
      const rows = selected.length
        ? selected
            .map((p, idx) => {
              const col = SERIES_COLORS[idx % SERIES_COLORS.length];
              const old = p.public_fields.old_radar;
              const num = old ? Number(old.scores[axisKey] || 0) : 0;
              const pct = old ? Math.max(0, Math.min(100, (num / 5) * 100)) : 0;
              const label = old ? `${num.toFixed(1)}/5` : "—";
              return `
                <div class="readout-row">
                  <span class="readout-handle" title="${esc(p.public_fields.github_login)}">
                    <span class="chip-swatch" style="background:${col.stroke}"></span>
                    <span>${esc(p.public_fields.github_login)}</span>
                  </span>
                  <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${col.stroke}"></div></div>
                  <span class="readout-val">${esc(label)}</span>
                </div>`;
            })
            .join("")
        : `<div class="preset-caption">No participants currently overlaid.</div>`;
      content.innerHTML = `
        <div class="readout-head">
          <span class="readout-title">Old 5-Axis: ${esc(ax.en)} (${esc(ax.zh)})</span>
          <span class="canvas-badge warn">Legacy 0–5</span>
        </div>
        <div class="readout-rows">${rows}</div>
      `;
    }
    panel.hidden = false;
  }

  function handleAxisInspect(axisKey, chartType, handle) {
    const isSame =
      !handle &&
      state.pinnedAxis &&
      state.pinnedAxis.axisKey === axisKey &&
      state.pinnedAxis.chartType === chartType;
    if (isSame) {
      state.pinnedAxis = null;
    } else {
      state.pinnedAxis = { axisKey, chartType, handle: handle || null };
      if (handle) {
        state.focusedId = handle;
      }
    }
    hideTooltip();
    renderAll();
  }

  function bindSvgTooltips(host) {
    host.querySelectorAll("[data-axis]").forEach((el) => {
      el.addEventListener("pointerenter", (e) => {
        if (e.pointerType === "mouse") {
          showTooltip(e, el.dataset.axis, el.dataset.chart, el.dataset.handle);
        }
      });
      el.addEventListener("pointermove", (e) => {
        if (e.pointerType === "mouse") {
          showTooltip(e, el.dataset.axis, el.dataset.chart, el.dataset.handle);
        }
      });
      el.addEventListener("pointerleave", hideTooltip);
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        handleAxisInspect(el.dataset.axis, el.dataset.chart, el.dataset.handle);
      });
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          handleAxisInspect(el.dataset.axis, el.dataset.chart, el.dataset.handle);
        }
      });
    });
  }

  // ---------- Overlay Axis Matrix ----------
  function renderOverlayMatrix() {
    const box = $("overlay-matrix");
    const selected = getSelectedParticipants();
    if (selected.length === 0) {
      box.innerHTML = `<div class="preset-caption">No participants overlaid yet. Click any row below or choose a preset above.</div>`;
      return;
    }
    box.innerHTML = DATA.axes
      .map((ax) => {
        const hemiCls = ax.hemisphere === "technical" ? "tech" : "agentic";
        const hemiLbl = ax.hemisphere === "technical" ? "HPC" : "Agentic";
        const bars = selected
          .map((p, idx) => {
            const col = SERIES_COLORS[idx % SERIES_COLORS.length];
            const v = p.public_fields.scores_v2[ax.key];
            const pct = Math.max(0, Math.min(100, v * 10));
            return `
              <div class="matrix-bar-item">
                <span class="matrix-handle" title="${esc(p.public_fields.github_login)}">${esc(p.public_fields.github_login)}</span>
                <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${col.stroke}"></div></div>
                <span class="bar-val">${v.toFixed(1)}</span>
              </div>`;
          })
          .join("");
        return `
          <div class="matrix-axis-row">
            <div class="matrix-axis-head">
              <span class="matrix-axis-name">${esc(ax.en)} · ${esc(ax.zh)}</span>
              <span class="matrix-axis-tag ${hemiCls}">${hemiLbl}</span>
            </div>
            <div class="matrix-bars">${bars}</div>
          </div>`;
      })
      .join("");
  }

  // ---------- Detail Evidence & Interview Card ----------
  function renderDetailCard() {
    const section = $("detail-section");
    const p = byId.get(state.focusedId) || getSelectedParticipants()[0] || DATA.participants[0];
    if (!p) {
      section.innerHTML = "";
      return;
    }
    const pub = p.public_fields;
    const org = p.organizer_fields || {};
    const tel = pub.cluster_telemetry;
    const statusCls = pub.status === "passed" ? "badge-pass" : pub.status === "failed" ? "badge-fail" : "badge-nopr";
    const prHtml = pub.pr_number
      ? `<a class="pr-link" href="${esc(pub.pr_url)}" target="_blank" rel="noopener noreferrer">PR #${pub.pr_number} ↗</a>`
      : "";
    const regHtml = pub.regimes_ms
      ? `Attn ${pub.regimes_ms.attention} / Diff ${pub.regimes_ms.diffusion} / Hot ${pub.regimes_ms.hotspot} ms`
      : pub.prev_best_ms
      ? `Prior passing run: ${pub.prev_best_ms.toFixed(2)} ms`
      : "No official timing";

    const evCards = DATA.axes
      .map((ax) => {
        const v = pub.scores_v2[ax.key];
        const hemiCls = ax.hemisphere === "technical" ? "tech" : "agentic";
        const barCol = ax.hemisphere === "technical" ? "#f59e0b" : "#38bdf8";
        return `
          <div class="ev-card ${hemiCls}">
            <div class="ev-top">
              <span class="ev-name">${esc(ax.en)} · ${esc(ax.zh)}</span>
              <span class="ev-score">${v.toFixed(1)}</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${v * 10}%;background:${barCol}"></div></div>
            <p class="ev-text">${esc(pub.evidence_v2[ax.key])}</p>
          </div>`;
      })
      .join("");

    let oldStripHtml = "";
    if (pub.old_radar) {
      const o = pub.old_radar;
      const scoreBits = DATA.old_axes
        .map((a) => `<span>${esc(a.en)}: <strong>${o.scores[a.key].toFixed(1)}</strong></span>`)
        .join("");
      const flagPills = (o.diagnostic_flags || [])
        .map((f) => {
          const labelMap = {
            saturated_gpu5: "Old GPU=5.0 Saturated",
            saturated_555: "Old 5/5/5 Ceiling Tie",
            false_positive_requests_cap: "Fixed Bug: requests comment cap (2.0)",
            silent_all_zero_llm_bug: "Fixed Bug: Silent All-Zero LLM",
          };
          return `<span class="badge badge-warn">${esc(labelMap[f] || f)}</span>`;
        })
        .join("");
      oldStripHtml = `
        <div class="old-strip">
          <div>
            <div class="mini-stat-lbl" style="margin-bottom:4px">OLD 5-AXIS RUBRIC (0–5)</div>
            <div class="old-strip-scores">${scoreBits}</div>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap">${flagPills}</div>
        </div>`;
    }

    let organizerHtml = "";
    if (state.organizerMode && p.organizer_fields) {
      const lf = org.lineage_flag || "clean";
      const lfBadgeCls = lf === "needs_oral_check" || lf === "unsubmitted_clone" ? "badge-fail" : lf === "disclosed_rewrite" ? "badge-warn" : "badge-pass";
      const lfLabel = lf.replace(/_/g, " ").toUpperCase();
      const questions = (org.oral_questions || []).map((q) => `<li>${esc(q)}</li>`).join("");
      organizerHtml = `
        <div class="organizer-box" id="organizer-detail-box">
          <div class="organizer-head">
            <span class="organizer-title">Organizer Mode · Identity, Lineage &amp; Oral Interview Prompts</span>
            <span class="badge ${lfBadgeCls}">Lineage: ${esc(lfLabel)}</span>
          </div>
          <div class="organizer-meta">
            <div class="org-field"><div class="org-field-lbl">Full Name</div>${esc(org.full_name || "—")}</div>
            <div class="org-field"><div class="org-field-lbl">Email</div>${esc(org.email || "—")}</div>
            <div class="org-field"><div class="org-field-lbl">Cluster ID / Portal</div><code>${esc(org.assigned_username || "unprovisioned")}</code> · ${esc(org.portal_status)}</div>
            <div class="org-field"><div class="org-field-lbl">Slurm C/F/T · Bash Hist</div>${org.jobs_completed}/${org.jobs_failed}/${org.jobs_timeout} · ${org.bash_history_lines} lines</div>
          </div>
          <p class="lineage-note"><strong>Lineage Assessment:</strong> ${esc(org.lineage_note)}</p>
          <div class="org-field-lbl" style="margin-bottom:6px;color:#fde68a">Tailored 3-Question Oral Interview Guide</div>
          <ol class="oral-list">${questions}</ol>
        </div>`;
    }

    const inOverlay = state.selectedIds.includes(p.id);
    section.innerHTML = `
      <div class="detail-header">
        <div>
          <div class="detail-title-row">
            <h2 class="detail-handle">${esc(pub.github_login)}</h2>
            ${prHtml}
            <span class="badge ${statusCls}">${esc(pub.status_badge)}</span>
            <span class="badge badge-arch">${esc(pub.archetype)} · ${esc(pub.archetype_zh)}</span>
            <button type="button" class="btn-ghost btn-sm" id="btn-detail-toggle-overlay">
              ${inOverlay ? "Remove from Radar" : "+ Add to Radar"}
            </button>
          </div>
          <div class="preset-caption" style="margin-top:6px">
            ${esc(pub.stack || "No PR stack")} · ${esc(regHtml)} · worst_rel: <code>${esc(fmtWrel(pub.worst_rel))}</code> · ${pub.code_lines.toLocaleString()} LOC
          </div>
        </div>
        <div class="detail-metrics">
          <div class="mini-stat"><div class="mini-stat-val">${pub.avg_v2.toFixed(2)}</div><div class="mini-stat-lbl">8-Axis Avg</div></div>
          <div class="mini-stat"><div class="mini-stat-val" style="color:#fcd34d">${pub.tech_avg.toFixed(2)}</div><div class="mini-stat-lbl">Tech Avg (R4)</div></div>
          <div class="mini-stat"><div class="mini-stat-val" style="color:#7dd3fc">${pub.agentic_avg.toFixed(2)}</div><div class="mini-stat-lbl">Agentic Avg (L4)</div></div>
          <div class="mini-stat"><div class="mini-stat-val">${tel.jobs_tot} / ${tel.ssh_tot}</div><div class="mini-stat-lbl">Jobs / SSH (${tel.short60_pct}% &lt;60s)</div></div>
        </div>
      </div>
      <div class="evidence-grid">${evCards}</div>
      ${oldStripHtml}
      ${organizerHtml}
    `;

    const toggleBtn = $("btn-detail-toggle-overlay");
    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => toggleOverlay(p.id));
    }
  }

  // ---------- 33-Participant Table ----------
  const FILTERS = [
    { id: "all", label: "All 33", fn: () => true },
    { id: "graded", label: "Graded 21", fn: (p) => p.public_fields.status === "passed" },
    {
      id: "top_cuda",
      label: "Top CUDA <60ms",
      fn: (p) => p.public_fields.status === "passed" && p.public_fields.median_ms != null && p.public_fields.median_ms < 60,
    },
    {
      id: "plateau",
      label: "PyTorch Plateau",
      fn: (p) => p.public_fields.category === "pytorch_plateau",
    },
    {
      id: "active_no_pr",
      label: "Active No-PR",
      fn: (p) => p.public_fields.status === "no_pr",
    },
    {
      id: "needs_action",
      label: "Needs Action",
      fn: (p) => {
        const pub = p.public_fields;
        if (pub.status === "failed" || pub.status === "unprovisioned") return true;
        if (pub.status === "no_pr" && pub.cluster_telemetry.jobs_tot === 0) return true;
        if (state.organizerMode && p.organizer_fields) {
          const lf = p.organizer_fields.lineage_flag;
          if (lf === "needs_oral_check" || lf === "unsubmitted_clone") return true;
        }
        return false;
      },
    },
  ];

  function getFilteredSortedParticipants() {
    const filterObj = FILTERS.find((f) => f.id === state.filter) || FILTERS[0];
    const q = state.search.trim().toLowerCase();
    const list = DATA.participants.filter((p) => {
      if (!filterObj.fn(p)) return false;
      if (!q) return true;
      const pub = p.public_fields;
      const hay = [
        pub.github_login,
        pub.pr_number ? `#${pub.pr_number}` : "",
        pub.stack || "",
        pub.archetype,
        pub.archetype_zh,
        pub.status_badge,
      ];
      if (state.organizerMode && p.organizer_fields) {
        hay.push(
          p.organizer_fields.full_name || "",
          p.organizer_fields.email || "",
          p.organizer_fields.assigned_username || "",
          p.organizer_fields.lineage_flag || ""
        );
      }
      return hay.join(" ").toLowerCase().includes(q);
    });

    const dir = state.sortDir === "asc" ? 1 : -1;
    const valOf = (p, key) => {
      const pub = p.public_fields;
      if (key === "rank") return pub.rank != null ? pub.rank : 999;
      if (key === "handle") return pub.github_login.toLowerCase();
      if (key === "ms") return pub.median_ms != null ? pub.median_ms : 1e9;
      if (key === "avg_v2") return pub.avg_v2;
      if (key === "jobs") return pub.cluster_telemetry.jobs_tot;
      if (key === "ssh") return pub.cluster_telemetry.ssh_tot;
      if (pub.scores_v2[key] != null) return pub.scores_v2[key];
      return 0;
    };

    list.sort((a, b) => {
      const va = valOf(a, state.sortKey);
      const vb = valOf(b, state.sortKey);
      if (typeof va === "string") return va.localeCompare(vb) * dir;
      if (va !== vb) return (va - vb) * dir;
      return a.public_fields.github_login.localeCompare(b.public_fields.github_login);
    });
    return list;
  }

  function renderFilterChips() {
    $("filter-chips").innerHTML = FILTERS.map((f) => {
      const cnt = DATA.participants.filter(f.fn).length;
      return `<button type="button" class="filter-chip ${state.filter === f.id ? "active" : ""}" data-filter="${esc(f.id)}">${esc(f.label)} (${cnt})</button>`;
    }).join("");
  }

  function renderTable() {
    renderFilterChips();
    const rows = getFilteredSortedParticipants();
    $("table-count").textContent = `${rows.length} / ${DATA.participants.length}`;

    const sortSelect = $("sort-select");
    if (sortSelect && Array.from(sortSelect.options).some((opt) => opt.value === state.sortKey)) {
      sortSelect.value = state.sortKey;
    }

    const cols = [
      { key: "rank", label: "Rk", align: "right" },
      { key: "handle", label: "Participant", align: "left" },
      ...(state.organizerMode ? [{ key: "org_id", label: "Cluster / Name", align: "left", nosort: true }] : []),
      { key: "ms", label: "Official ms", align: "right" },
      { key: "avg_v2", label: "8-Avg", align: "right" },
      ...DATA.axes.map((a) => ({ key: a.key, label: a.short, align: "right" })),
      { key: "jobs", label: "Jobs", align: "right" },
      { key: "ssh", label: "SSH", align: "right" },
      { key: "arch", label: "Archetype", align: "left", nosort: true },
    ];

    $("roster-thead").innerHTML = `<tr>${cols
      .map((c) => {
        const arrow = state.sortKey === c.key ? (state.sortDir === "asc" ? " ▲" : " ▼") : "";
        const cls = `${c.align === "left" ? "left" : ""} ${state.sortKey === c.key ? "sorted" : ""}`;
        return `<th class="${cls}" ${c.nosort ? "" : `data-sort="${esc(c.key)}"`}>${esc(c.label)}${arrow}</th>`;
      })
      .join("")}</tr>`;

    $("roster-tbody").innerHTML = rows
      .map((p) => {
        const pub = p.public_fields;
        const org = p.organizer_fields || {};
        const col = getColorForId(p.id);
        const selCls = col ? "selected" : "";
        const focCls = state.focusedId === p.id ? "focused" : "";
        const dotStyle = col ? `background:${col.stroke};border-color:${col.stroke}` : "";
        const prBit = pub.pr_number ? `<span style="color:var(--ink-3);font-family:var(--mono);font-size:11px">#${pub.pr_number}</span>` : "";

        let orgCell = "";
        if (state.organizerMode) {
          const flagDot =
            org.lineage_flag === "needs_oral_check" || org.lineage_flag === "unsubmitted_clone"
              ? `<span class="badge badge-fail" style="margin-left:5px;padding:1px 6px;font-size:10px">CHECK</span>`
              : "";
          orgCell = `<td class="left"><code>${esc(org.assigned_username || "—")}</code> <span style="color:var(--ink-3)">${esc(org.full_name || "")}</span>${flagDot}</td>`;
        }

        const msCell =
          pub.status === "passed"
            ? `<strong>${esc(fmtMs(pub.median_ms))}</strong>`
            : `<span style="color:var(--ink-3)">${esc(pub.status_badge)}</span>`;

        const axisCells = DATA.axes
          .map((a) => {
            const v = pub.scores_v2[a.key];
            return `<td><span class="score-pill ${scoreClass(v)}">${v.toFixed(1)}</span></td>`;
          })
          .join("");

        return `
          <tr class="${selCls} ${focCls}" data-row-id="${esc(p.id)}">
            <td>${pub.rank != null ? pub.rank : "—"}</td>
            <td class="left"><span class="cell-handle"><span class="row-dot" style="${dotStyle}"></span>${esc(pub.github_login)} ${prBit}</span></td>
            ${orgCell}
            <td>${msCell}</td>
            <td><strong>${pub.avg_v2.toFixed(2)}</strong></td>
            ${axisCells}
            <td>${pub.cluster_telemetry.jobs_tot}</td>
            <td>${pub.cluster_telemetry.ssh_tot}</td>
            <td class="left"><span style="color:var(--ink-2)">${esc(pub.archetype)}</span></td>
          </tr>`;
      })
      .join("");

    renderRosterCards(rows);
  }

  function renderRosterCards(rows) {
    const host = $("roster-cards");
    if (!host) return;
    if (rows.length === 0) {
      host.innerHTML = `<div class="preset-caption" style="padding:12px 4px">No participants match the current filter and search query.</div>`;
      return;
    }
    host.innerHTML = rows
      .map((p) => {
        const pub = p.public_fields;
        const org = p.organizer_fields || {};
        const tel = pub.cluster_telemetry;
        const col = getColorForId(p.id);
        const selCls = col ? "selected" : "";
        const focCls = state.focusedId === p.id ? "focused" : "";
        const dotHtml = col
          ? `<span class="chip-swatch" style="background:${col.stroke}"></span>`
          : "";
        const rankTxt = pub.rank != null ? `#${pub.rank}` : "—";
        const prHtml = pub.pr_number ? `<span class="rc-pr">#${pub.pr_number}</span>` : "";
        const msHtml =
          pub.status === "passed"
            ? `<div class="rc-ms">${esc(fmtMs(pub.median_ms))}</div>`
            : `<div class="rc-ms muted">${esc(pub.status_badge)}</div>`;

        let orgHtml = "";
        if (state.organizerMode && p.organizer_fields) {
          const checkBadge =
            org.lineage_flag === "needs_oral_check" || org.lineage_flag === "unsubmitted_clone"
              ? `<span class="badge badge-fail" style="padding:1px 6px;font-size:10px">CHECK</span>`
              : "";
          orgHtml = `
            <div class="rc-org-row">
              <span><code>${esc(org.assigned_username || "unprov")}</code> · ${esc(org.full_name || "—")}</span>
              ${checkBadge}
            </div>`;
        }

        const hpcPct = Math.max(0, Math.min(100, pub.tech_avg * 10));
        const agPct = Math.max(0, Math.min(100, pub.agentic_avg * 10));
        const compareBtnContent = col
          ? `<span class="chip-swatch" style="background:${col.stroke}"></span><span>✓ In Radar</span>`
          : `<span>+ Compare</span>`;

        return `
          <article class="roster-card ${selCls} ${focCls}" data-card-id="${esc(p.id)}">
            <div class="rc-row1">
              <div class="rc-id-block">
                <div class="rc-id-top">
                  <span class="rc-rank">${rankTxt}</span>
                  ${dotHtml}
                  <span class="rc-handle">${esc(pub.github_login)}</span>
                </div>
                <div class="rc-badges">
                  ${prHtml}
                  <span class="rc-arch">${esc(pub.archetype)}</span>
                </div>
              </div>
              ${msHtml}
            </div>
            ${orgHtml}
            <div class="rc-row2">
              <div class="rc-avg-box">
                <span class="rc-avg-val">${pub.avg_v2.toFixed(2)}</span>
                <span class="rc-avg-lbl">8-Axis Avg</span>
              </div>
              <div class="rc-bars">
                <div class="rc-bar-line">
                  <span class="lbl-hpc">HPC</span>
                  <div class="bar-track"><div class="bar-fill" style="width:${hpcPct}%;background:#f59e0b"></div></div>
                  <span class="rc-bar-num">${pub.tech_avg.toFixed(1)}</span>
                </div>
                <div class="rc-bar-line">
                  <span class="lbl-ag">Agentic</span>
                  <div class="bar-track"><div class="bar-fill" style="width:${agPct}%;background:#38bdf8"></div></div>
                  <span class="rc-bar-num">${pub.agentic_avg.toFixed(1)}</span>
                </div>
              </div>
              <div class="rc-tel">
                <span>${tel.jobs_tot} · ${tel.ssh_tot}</span>
                <span class="rc-tel-lbl">Jobs · SSH</span>
              </div>
            </div>
            <div class="rc-actions">
              <button type="button" class="rc-btn ${col ? "in-radar" : ""}" data-card-compare="${esc(p.id)}">
                ${compareBtnContent}
              </button>
              <button type="button" class="rc-btn inspect-btn" data-card-inspect="${esc(p.id)}">
                Inspect
              </button>
            </div>
          </article>`;
      })
      .join("");
  }

  // ---------- State Mutations ----------
  function toggleOverlay(id) {
    state.activePresetId = null;
    const idx = state.selectedIds.indexOf(id);
    if (idx >= 0) {
      state.selectedIds.splice(idx, 1);
      if (state.focusedId === id) {
        state.focusedId = state.selectedIds[0] || id;
      }
    } else {
      if (state.selectedIds.length >= 4) {
        state.selectedIds.shift();
      }
      state.selectedIds.push(id);
      state.focusedId = id;
    }
    renderAll();
  }

  function applyPreset(presetId) {
    const preset = DATA.presets.find((p) => p.id === presetId);
    if (!preset) return;
    state.activePresetId = preset.id;
    state.selectedIds = preset.handles.filter((h) => byId.has(h)).slice(0, 4);
    state.focusedId = state.selectedIds[0] || state.focusedId;
    state.viewMode = preset.mode || "v2";
    renderAll();
  }

  function setViewMode(mode) {
    state.viewMode = mode;
    if (state.pinnedAxis && mode === "v2" && state.pinnedAxis.chartType === "old") {
      state.pinnedAxis = null;
    }
    if (mode === "compare" && window.innerWidth > 860) {
      $("diagnostic-banner").open = true;
    }
    renderAll();
  }

  function togglePrivacyMode() {
    state.organizerMode = !state.organizerMode;
    renderAll();
  }

  function setMenuOpen(open) {
    state.menuOpen = Boolean(open);
    const menu = $("site-menu");
    const toggle = $("menu-toggle");
    if (!menu || !toggle) return;
    menu.classList.toggle("open", state.menuOpen);
    toggle.setAttribute("aria-expanded", String(state.menuOpen));
    toggle.textContent = state.menuOpen ? "✕" : "≡";
    toggle.setAttribute("aria-label", state.menuOpen ? "Close menu" : "Open menu");
  }

  // ---------- Exports (strictly privacy-aware) ----------
  function buildExportPayload() {
    if (state.organizerMode) {
      return {
        ...DATA,
        privacy_mode: "organizer",
      };
    }
    return {
      ...DATA,
      privacy_mode: "public",
      participants: DATA.participants.map((p) => ({
        id: p.id,
        public_fields: p.public_fields,
      })),
    };
  }

  function csvEscape(v) {
    const s = String(v == null ? "" : v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  function exportCsv() {
    const rows = getFilteredSortedParticipants();
    const headers = [
      "rank",
      "github_login",
      "pr_number",
      "status",
      "stack",
      "median_ms",
      "avg_v2",
      "tech_avg",
      "agentic_avg",
      ...DATA.axes.map((a) => a.key),
      "jobs_tot",
      "ssh_tot",
      "gpu_min",
      "short60_pct",
      "archetype",
    ];
    if (state.organizerMode) {
      headers.push("full_name", "email", "assigned_username", "lineage_flag");
    }
    const lines = [headers.join(",")];
    for (const p of rows) {
      const pub = p.public_fields;
      const tel = pub.cluster_telemetry;
      const vals = [
        pub.rank ?? "",
        pub.github_login,
        pub.pr_number ?? "",
        pub.status,
        pub.stack ?? "",
        pub.median_ms ?? "",
        pub.avg_v2,
        pub.tech_avg,
        pub.agentic_avg,
        ...DATA.axes.map((a) => pub.scores_v2[a.key]),
        tel.jobs_tot,
        tel.ssh_tot,
        tel.gpu_min,
        tel.short60_pct,
        pub.archetype,
      ];
      if (state.organizerMode && p.organizer_fields) {
        vals.push(
          p.organizer_fields.full_name ?? "",
          p.organizer_fields.email ?? "",
          p.organizer_fields.assigned_username ?? "",
          p.organizer_fields.lineage_flag ?? ""
        );
      }
      lines.push(vals.map(csvEscape).join(","));
    }
    const modeTag = state.organizerMode ? "organizer" : "public";
    downloadFile(`legacyflow-radar-v2-${modeTag}.csv`, lines.join("\n") + "\n", "text/csv;charset=utf-8");
  }

  function exportJson() {
    const payload = buildExportPayload();
    const modeTag = state.organizerMode ? "organizer" : "public";
    downloadFile(
      `legacyflow-radar-v2-${modeTag}.json`,
      JSON.stringify(payload, null, 2) + "\n",
      "application/json;charset=utf-8"
    );
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ---------- Master Render ----------
  function renderViewModeControls() {
    const isCompare = state.viewMode === "compare";
    $("tab-mode-v2").classList.toggle("active", !isCompare);
    $("tab-mode-v2").setAttribute("aria-selected", String(!isCompare));
    $("tab-mode-compare").classList.toggle("active", isCompare);
    $("tab-mode-compare").setAttribute("aria-selected", String(isCompare));
    $("old-radar-col").hidden = !isCompare;
    $("radar-stage").classList.toggle("compare-mode", isCompare);

    const privBtn = $("btn-privacy-toggle");
    privBtn.classList.toggle("organizer", state.organizerMode);
    privBtn.setAttribute("aria-pressed", String(state.organizerMode));
    privBtn.title = state.organizerMode
      ? "Organizer Mode (PII unlocked) — click to switch to Public Mode"
      : "Public Mode (PII hidden) — click to unlock Organizer Mode";
    $("privacy-label").textContent = state.organizerMode ? "Organizer" : "Public";
  }

  function renderAll() {
    renderViewModeControls();
    renderPresets();
    renderNewRadarSvg();
    if (state.viewMode === "compare") {
      renderOldRadarSvg();
    }
    renderAxisReadout();
    renderOverlayMatrix();
    renderDetailCard();
    renderTable();
  }

  // ---------- Event Wiring ----------
  function bindEvents() {
    $("menu-toggle").addEventListener("click", (e) => {
      e.stopPropagation();
      setMenuOpen(!state.menuOpen);
    });

    $("site-menu").addEventListener("click", (e) => {
      if (e.target.closest("a, button")) {
        setMenuOpen(false);
      }
    });

    document.addEventListener("click", (e) => {
      if (state.menuOpen && !e.target.closest(".topbar")) {
        setMenuOpen(false);
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && state.menuOpen) {
        setMenuOpen(false);
      }
    });

    window.addEventListener("resize", () => {
      if (window.innerWidth > 860 && state.menuOpen) {
        setMenuOpen(false);
      }
    });

    $("dismiss-readout").addEventListener("click", () => {
      state.pinnedAxis = null;
      renderAll();
    });

    $("preset-bar").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-preset]");
      if (btn) applyPreset(btn.dataset.preset);
    });

    $("overlay-chips").addEventListener("click", (e) => {
      const rm = e.target.closest("[data-remove-id]");
      if (rm) {
        e.stopPropagation();
        toggleOverlay(rm.dataset.removeId);
        return;
      }
      const chip = e.target.closest("[data-focus-id]");
      if (chip) {
        state.focusedId = chip.dataset.focusId;
        renderAll();
      }
    });

    $("tab-mode-v2").addEventListener("click", () => setViewMode("v2"));
    $("tab-mode-compare").addEventListener("click", () => setViewMode("compare"));
    $("btn-clear-overlay").addEventListener("click", () => {
      state.activePresetId = null;
      state.selectedIds = [];
      renderAll();
    });

    $("btn-privacy-toggle").addEventListener("click", togglePrivacyMode);
    $("btn-export-csv").addEventListener("click", exportCsv);
    $("btn-export-json").addEventListener("click", exportJson);

    $("filter-chips").addEventListener("click", (e) => {
      const chip = e.target.closest("[data-filter]");
      if (chip) {
        state.filter = chip.dataset.filter;
        renderTable();
      }
    });

    $("search-input").addEventListener("input", (e) => {
      state.search = e.target.value;
      renderTable();
    });

    $("sort-select").addEventListener("change", (e) => {
      const key = e.target.value;
      state.sortKey = key;
      state.sortDir = key === "rank" || key === "ms" || key === "handle" ? "asc" : "desc";
      renderTable();
    });

    $("roster-cards").addEventListener("click", (e) => {
      const cmp = e.target.closest("[data-card-compare]");
      if (cmp) {
        toggleOverlay(cmp.dataset.cardCompare);
        return;
      }
      const insp = e.target.closest("[data-card-inspect]");
      if (insp) {
        state.focusedId = insp.dataset.cardInspect;
        renderAll();
        const detail = $("detail-section");
        if (detail) {
          detail.scrollIntoView({ behavior: "smooth", block: "start" });
          detail.focus({ preventScroll: true });
        }
      }
    });

    $("roster-thead").addEventListener("click", (e) => {
      const th = e.target.closest("[data-sort]");
      if (!th) return;
      const key = th.dataset.sort;
      if (state.sortKey === key) {
        state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
      } else {
        state.sortKey = key;
        state.sortDir = key === "rank" || key === "ms" || key === "handle" ? "asc" : "desc";
      }
      renderTable();
    });

    $("roster-tbody").addEventListener("click", (e) => {
      const tr = e.target.closest("[data-row-id]");
      if (!tr) return;
      toggleOverlay(tr.dataset.rowId);
    });
  }

  if (window.innerWidth > 960) {
    $("overlay-matrix-col").open = true;
  }

  renderKpis();
  bindEvents();
  renderAll();
})();
