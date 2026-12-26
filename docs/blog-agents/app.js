(function () {
  "use strict";

  const ARCH_BY_ID = Object.fromEntries(ARCHETYPES.map((a) => [a.id, a]));
  const SUB_BY_HANDLE = Object.fromEntries(SUBMISSIONS.map((s) => [s.handle, s]));

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtMs(ms) {
    if (ms === null || ms === undefined) return "FAIL";
    if (ms >= 1000) return (ms / 1000).toFixed(2) + " s";
    if (ms >= 100) return ms.toFixed(1) + " ms";
    return ms.toFixed(2) + " ms";
  }

  function fmtNum(n) {
    return Number(n).toLocaleString("en-US");
  }

  function hourToHktLabel(hourIdx) {
    const day = 19 + Math.floor(hourIdx / 24);
    const hr = hourIdx % 24;
    return `Dec ${day} ${String(hr).padStart(2, "0")}:00 HKT`;
  }

  // =========================================================================
  // 0. Reading progress bar & sticky rail spy
  // =========================================================================
  function initChrome() {
    const bar = document.getElementById("read-progress");
    const onScroll = () => {
      const doc = document.documentElement;
      const max = Math.max(1, doc.scrollHeight - window.innerHeight);
      bar.style.width = Math.min(100, (window.scrollY / max) * 100).toFixed(2) + "%";
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    const strip = document.getElementById("chapter-strip");
    const sheet = document.getElementById("menu-sheet");
    const open = document.getElementById("menu-open");
    const chapters = document.getElementById("sheet-chapters");
    document.getElementById("sheet-links").innerHTML = document.querySelector(".topbar-nav").innerHTML;
    const links = Array.from(document.querySelectorAll("#chapter-nav a"));
    const sections = links.map((link, index) => {
      const pill = link.cloneNode();
      pill.textContent = `${index + 1}. ${link.dataset.title}`;
      strip.append(pill);
      chapters.append(link.cloneNode(true));
      return document.querySelector(link.hash);
    });
    open.addEventListener("click", () => {
      open.setAttribute("aria-expanded", "true");
      sheet.showModal();
    });
    sheet.addEventListener("click", event => {
      if (event.target.closest("a, button") || event.target === sheet) sheet.close();
    });
    sheet.addEventListener("close", () => open.setAttribute("aria-expanded", "false"));
    matchMedia("(min-width: 769px)").addEventListener("change", event => {
      if (event.matches) sheet.close();
    });

    let observer;
    function observeChapters() {
      observer?.disconnect();
      const header = document.querySelector(".topbar").offsetHeight + strip.offsetHeight;
      const line = Math.min(window.innerHeight - 2, header + 72);
      const activate = () => {
        const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 24;
        const current = atBottom
          ? sections.length - 1
          : Math.max(0, sections.findLastIndex(section => section.getBoundingClientRect().top <= line + 1));
        links.forEach((link, index) => {
          for (const item of [link, strip.children[index], chapters.children[index]]) {
            if (current === index) item.setAttribute("aria-current", "location");
            else item.removeAttribute("aria-current");
          }
        });
        reveal(strip.children[current]);
      };
      observer = new IntersectionObserver(activate, {
        rootMargin: `-${line}px 0px -${innerHeight - line - 2}px 0px`
      });
      sections.forEach(section => observer.observe(section));
      activate();
      return activate;
    }
    let activateChapters = observeChapters();
    let scrollTick = false;
    window.addEventListener("scroll", () => {
      if (scrollTick) return;
      scrollTick = true;
      requestAnimationFrame(() => {
        scrollTick = false;
        activateChapters();
      });
    }, { passive: true });
    window.addEventListener("resize", () => {
      activateChapters = observeChapters();
    });
    document.addEventListener("click", event => {
      const button = event.target.closest(".seg button, .legend-chip");
      if (!button) return;
      const group = button.parentElement;
      const index = Array.from(group.children).indexOf(button);
      requestAnimationFrame(() => {
        const active = group.children[index];
        if (!active) return;
        if (event.detail === 0) active.focus({ preventScroll: true });
        reveal(active);
      });
    }, true);
    document.addEventListener("keydown", event => {
      if (event.target.matches('svg [role="button"]') && ["Enter", " "].includes(event.key)) {
        event.preventDefault();
        event.target.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      }
    });
  }

  function reveal(item) {
    const row = item.parentElement;
    if (row.scrollWidth <= row.clientWidth) return;
    const offset = item.getBoundingClientRect().left - row.getBoundingClientRect().left;
    if (offset >= 4 && offset + item.offsetWidth <= row.clientWidth - 4) return;
    row.scrollBy({
      left: offset + (item.offsetWidth - row.clientWidth) / 2,
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth"
    });
  }

  function observeWidth(container, render) {
    let width = container.clientWidth;
    render();
    new ResizeObserver(() => {
      if (container.clientWidth === width) return;
      width = container.clientWidth;
      render();
    }).observe(container);
  }

  // =========================================================================
  // 0b. Hero Interactive Preview
  // =========================================================================
  function initHeroPreview() {
    const btnWrap = document.getElementById("hero-view-btns");
    const svgWrap = document.getElementById("hero-preview");
    const tagEl = document.getElementById("hero-tag");
    const noteEl = document.getElementById("hero-note");

    const modes = [
      { id: "cliff", label: "Speed Cliff (Log ms)" },
      { id: "regimes", label: "Where Time Went" }
    ];
    let active = "cliff";

    const graded = SUBMISSIONS.filter((s) => s.medianMs !== null && s.latestStatus === "passed");

    function render() {
      btnWrap.innerHTML = modes
        .map(
          (m) =>
            `<button type="button" data-mode="${m.id}" aria-pressed="${m.id === active}">${m.label}</button>`
        )
        .join("");

      const compact = svgWrap.clientWidth < 490;
      const width = compact ? Math.max(290, svgWrap.clientWidth - 12) : 540;
      if (active === "cliff") {
        tagEl.textContent = `${graded.length} Passed PRs · 4 Orders of Magnitude`;
        const W = width;
        const H = compact ? 246 : 232;
        const padL = 46;
        const padR = 18;
        const padT = 18;
        const padB = 34;
        const plotW = W - padL - padR;
        const plotH = H - padT - padB;
        const minLog = Math.log10(8);
        const maxLog = Math.log10(80000);
        const yFor = (ms) =>
          padT + plotH * (1 - (Math.log10(ms) - minLog) / (maxLog - minLog));

        const refs = [
          { ms: 44301, lbl: "44.3s NumPy", col: "#64748b" },
          { ms: 559.3, lbl: "559ms PyTorch", col: "#94a3b8" },
          { ms: 87.62, lbl: "87.6ms CUDA", col: "#f59e0b" },
          { ms: 14.68, lbl: "14.7ms Staff", col: "#34d399" }
        ];

        const refSvg = refs
          .filter(ref => !compact || ref.ms === 559.3 || ref.ms === 14.68)
          .map((r) => {
            const y = yFor(r.ms);
            const isStaff = r.ms < 20;
            return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${r.col}" stroke-dasharray="4 4" stroke-opacity="0.45"/>
            <text x="${isStaff ? padL + 4 : W - padR}" y="${(y - 4).toFixed(1)}" fill="${r.col}" font-size="9.5" font-family="JetBrains Mono, monospace" text-anchor="${isStaff ? "start" : "end"}">${r.lbl}</text>`;
          })
          .join("");

        const sorted = [...graded].sort((a, b) => b.medianMs - a.medianMs);
        const stepX = plotW / Math.max(1, sorted.length - 1);
        const pts = sorted.map((s, i) => ({
          x: padL + i * stepX,
          y: yFor(s.medianMs),
          s,
          col: ARCH_BY_ID[s.archetype].color
        }));
        const pathD = pts
          .map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`)
          .join(" ");

        const yTicks = [10, 100, 1000, 10000].map((v) => {
          const y = yFor(v);
          const txt = v >= 1000 ? v / 1000 + "s" : v + "ms";
          return `<text x="${padL - 8}" y="${(y + 3).toFixed(1)}" fill="#93a4be" font-size="9.5" font-family="JetBrains Mono, monospace" text-anchor="end">${txt}</text>`;
        }).join("");

        const dots = pts
          .map(
            (p, idx) =>
              `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${idx === pts.length - 1 || p.s.handle === "nooobkevin" ? 5 : 4}" fill="${p.col}" stroke="#0d1322" stroke-width="1.3">
                <title>${esc(p.s.handle)} (PR #${p.s.pr}): ${fmtMs(p.s.medianMs)}</title>
              </circle>`
          )
          .join("");

        const callouts = compact ? `
          <text x="${padL + 32}" y="${pts[0].y + 4}" fill="#e2e8f0" font-size="12">53.7s NumPy</text>
          <text x="${W - padR}" y="${pts.at(-1).y - 19}" text-anchor="end" fill="#34d399" font-size="12" font-weight="600">11.69ms #1</text>
        ` : `
          <text x="${pts[0].x + 6}" y="${pts[0].y + 13}" fill="#cbd5e1" font-size="9.5" font-family="JetBrains Mono, monospace">53.7s NumPy</text>
          <text x="${pts[5].x}" y="${pts[5].y - 10}" fill="#94a3b8" font-size="9.5" font-family="JetBrains Mono, monospace" text-anchor="middle">7 PRs stuck @ 516–558ms</text>
          <text x="${pts[pts.length - 1].x}" y="${pts[pts.length - 1].y - 12}" fill="#34d399" font-size="10" font-weight="600" font-family="JetBrains Mono, monospace" text-anchor="end">11.69ms #1</text>
        `;

        svgWrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Sorted cohort runtimes from 53.7s down to 11.69ms">
          ${refSvg}
          ${yTicks}
          <path d="${pathD}" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-opacity="0.55"/>
          ${dots}
          ${callouts}
          <text x="${padL + plotW / 2}" y="${H - 8}" fill="#93a4be" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="middle">${compact ? "Slowest → Fastest" : "21 Passed Submissions Ranked Slowest → Fastest"}</text>
        </svg>`;
        noteEl.innerHTML =
          "<strong>Four orders of magnitude on the same 4 V100s:</strong> Two NumPy baselines at 52–54 s, seven eager PyTorch ports stuck at 516–558 ms, and four CUDA solvers breaking 16 ms.";
      } else {
        tagEl.textContent = "Regime Split · Attention vs Diffusion vs Hotspot";
        const picks = [
          SUB_BY_HANDLE["Benson-mk"],
          SUB_BY_HANDLE["wylited"],
          SUB_BY_HANDLE["nooobkevin"],
          SUB_BY_HANDLE["ngantszhang1008mc-create"],
          SUB_BY_HANDLE["berkinarisoy"],
          SUB_BY_HANDLE["warmaster726"],
          SUB_BY_HANDLE["cuong123-tech"]
        ].filter(Boolean);

        const W = width;
        const H = compact ? 350 : 232;
        const rowH = compact ? 45 : 26;
        const padL = compact ? 6 : 136;
        const padR = compact ? 6 : 64;
        const legendStart = compact ? 6 : padL;
        const barW = W - padL - padR;

        const rows = picks
          .map((s, i) => {
            const y = (compact ? 48 : 28) + i * rowH;
            const tot = (s.attnMs || 0) + (s.diffMs || 0) + (s.hotMs || 0) || 1;
            const wA = (s.attnMs / tot) * barW;
            const wD = (s.diffMs / tot) * barW;
            const wH = (s.hotMs / tot) * barW;
            const shortHandle = s.handle.length > 16 ? s.handle.slice(0, 15) + "…" : s.handle;
            return `
              <text x="${compact ? padL : padL - 8}" y="${compact ? y - 5 : y + 13}" fill="#e2e8f0" font-size="10.5" font-family="JetBrains Mono, monospace" text-anchor="${compact ? "start" : "end"}">${esc(compact ? s.handle : shortHandle)}</text>
              <rect x="${padL}" y="${y + 2}" width="${wA.toFixed(1)}" height="14" rx="2" fill="#f59e0b"/>
              <rect x="${(padL + wA).toFixed(1)}" y="${y + 2}" width="${wD.toFixed(1)}" height="14" fill="#38bdf8"/>
              <rect x="${(padL + wA + wD).toFixed(1)}" y="${y + 2}" width="${wH.toFixed(1)}" height="14" rx="2" fill="#fb7185"/>
              <text x="${W - padR + (compact ? 0 : 8)}" y="${compact ? y - 5 : y + 13}" text-anchor="${compact ? "end" : "start"}" fill="#cbd5e1" font-size="10.5" font-family="JetBrains Mono, monospace">${fmtMs(s.medianMs)}</text>
            `;
          })
          .join("");

        svgWrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Normalized runtime share across Attention, Diffusion, and Hotspot">
          <g font-size="10" font-family="JetBrains Mono, monospace">
            <rect x="${legendStart}" y="6" width="10" height="10" rx="2" fill="#f59e0b"/><text x="${legendStart + 14}" y="15" fill="#cbd5e1">Attention</text>
            <rect x="${legendStart + 92}" y="6" width="10" height="10" rx="2" fill="#38bdf8"/><text x="${legendStart + 106}" y="15" fill="#cbd5e1">Diffusion</text>
            <rect x="${legendStart + 186}" y="6" width="10" height="10" rx="2" fill="#fb7185"/><text x="${legendStart + 200}" y="15" fill="#cbd5e1">Hotspot</text>
          </g>
          ${rows}
        </svg>`;
        noteEl.innerHTML =
          "<strong>Why PyTorch stalled:</strong> Eager PyTorch (<code>cuong123-tech</code>, 516 ms) spent <strong>73%</strong> of its time in unfused <code>torch.roll</code> Diffusion steps. Once CUDA fused the stencil, all three regimes balanced into a 4–6 ms race.";
      }

      btnWrap.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => {
          active = b.dataset.mode;
          render();
        });
      });
    }

    observeWidth(svgWrap, render);
  }

  // =========================================================================
  // 1. Chapter 1 — 5-Model Relay Timeline
  // =========================================================================
  function initRelay() {
    const pillsWrap = document.getElementById("relay-pills");
    const svgWrap = document.getElementById("relay-svg");
    const detailWrap = document.getElementById("relay-detail");
    const idxEl = document.getElementById("relay-idx");
    const prevBtn = document.getElementById("relay-prev");
    const nextBtn = document.getElementById("relay-next");
    const tagEl = document.getElementById("relay-tag");

    let sel = 0;

    function render() {
      const cur = RELAY_STAGES[sel];
      idxEl.textContent = `${sel + 1} / ${RELAY_STAGES.length}`;
      prevBtn.disabled = sel === 0;
      nextBtn.disabled = sel === RELAY_STAGES.length - 1;
      tagEl.textContent = `${cur.shortModel} · ${fmtMs(cur.endMs)}`;

      pillsWrap.innerHTML = RELAY_STAGES.map(
        (st, i) =>
          `<button type="button" data-idx="${i}" aria-pressed="${i === sel}">${st.step} · ${esc(st.shortModel)}</button>`
      ).join("");

      // Build log-scale SVG curve
      const compact = svgWrap.clientWidth < 680;
      const W = compact ? Math.max(285, svgWrap.clientWidth - 14) : 800;
      const H = compact ? 196 : 225;
      const padL = compact ? 53 : 65;
      const padR = compact ? 22 : 58;
      const padT = 26;
      const padB = 46;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const minLog = Math.log10(10);
      const maxLog = Math.log10(800);
      const yFor = (ms) =>
        padT + plotH * (1 - (Math.log10(ms) - minLog) / (maxLog - minLog));
      const xFor = (i) => padL + (i / (RELAY_STAGES.length - 1)) * plotW;

      const gridVals = [15, 30, 87.6, 200, 560];
      const gridSvg = gridVals
        .map((v) => {
          const y = yFor(v);
          return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="3 4"/>
          <text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" fill="#93a4be" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="end">${v} ms</text>`;
        })
        .join("");

      // Colored segments connecting consecutive stages
      let segsSvg = "";
      for (let i = 1; i < RELAY_STAGES.length; i++) {
        const x1 = xFor(i - 1);
        const y1 = yFor(RELAY_STAGES[i - 1].endMs);
        const x2 = xFor(i);
        const y2 = yFor(RELAY_STAGES[i].endMs);
        const col = RELAY_STAGES[i].color;
        const isActiveSeg = i === sel;
        segsSvg += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${col}" stroke-width="${isActiveSeg ? 4 : 2.4}" stroke-opacity="${isActiveSeg ? 1 : 0.65}"/>`;
      }

      // Nodes
      const nodesSvg = RELAY_STAGES.map((st, i) => {
        const x = xFor(i);
        const y = yFor(st.endMs);
        const isSel = i === sel;
        return `<g class="relay-node" data-idx="${i}" tabindex="0" role="button" aria-label="Select ${esc(st.model)} (${fmtMs(st.endMs)})">
          <circle cx="${x}" cy="${y}" r="20" fill="transparent"/>
          ${isSel ? `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="13" fill="${st.color}" fill-opacity="0.22"/>` : ""}
          <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isSel ? 7 : 5.2}" fill="${st.color}" stroke="#0d1322" stroke-width="2"/>
          ${compact ? `<text x="${x}" y="${H - 16}" fill="${isSel ? st.color : "#cbd5e1"}" font-size="12" text-anchor="middle">${st.step}</text>` : `
          <text x="${x.toFixed(1)}" y="${(y - 13).toFixed(1)}" fill="${isSel ? "#ffffff" : "#cbd5e1"}" font-size="${isSel ? 11.5 : 10}" font-weight="${isSel ? 700 : 500}" font-family="JetBrains Mono, monospace" text-anchor="middle">${fmtMs(st.endMs)}</text>
          <text x="${x.toFixed(1)}" y="${H - 22}" fill="${isSel ? st.color : "#93a4be"}" font-size="10.5" font-weight="${isSel ? 600 : 400}" font-family="Inter, sans-serif" text-anchor="middle">${esc(st.shortModel)}</text>
          <text x="${x.toFixed(1)}" y="${H - 8}" fill="#64748b" font-size="9.5" font-family="JetBrains Mono, monospace" text-anchor="middle">${st.stats.tokens} tok</text>`}
        </g>`;
      }).join("");

      svgWrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="5-model optimization relay curve from 560.7 ms to 14.68 ms">
        ${gridSvg}
        ${segsSvg}
        ${nodesSvg}
      </svg>`;

      const speedupText =
        sel === 0
          ? "Baseline 560.70 ms"
          : `${fmtMs(cur.startMs)} → ${fmtMs(cur.endMs)} (−${((1 - cur.endMs / cur.startMs) * 100).toFixed(0)}%)`;

      detailWrap.innerHTML = `
        <div class="relay-detail-top">
          <h3 class="relay-model-title" style="color:${cur.color}">${esc(cur.step)} · ${esc(cur.model)}</h3>
          <span class="relay-delta-badge">${speedupText}</span>
        </div>
        <div class="prompt-bubble">
          <span class="prompt-tag">Actual Human Steering Prompt</span>
          ${esc(cur.prompt)}
        </div>
        <p style="margin:0 0 12px; font-size:13.5px; color:#cbd5e1; max-width:none;">${esc(cur.promptNote)}</p>
        <div class="stage-readout" style="margin-top:0;">
          <div class="readout-box"><div class="readout-label">Human Prompts</div><div class="readout-value cyan">${cur.stats.prompts}</div></div>
          <div class="readout-box"><div class="readout-label">Commands Run</div><div class="readout-value">${cur.stats.cmds}</div></div>
          <div class="readout-box"><div class="readout-label">File Edits</div><div class="readout-value violet">${cur.stats.edits}</div></div>
          <div class="readout-box"><div class="readout-label">Agent Hours</div><div class="readout-value amber">${cur.stats.agentHrs} h</div></div>
          <div class="readout-box"><div class="readout-label">Token Spend</div><div class="readout-value emerald">${cur.stats.tokens}</div></div>
        </div>
        <div class="relay-two-col">
          <div class="relay-card">
            <div class="relay-card-lbl em">Engineering Breakthrough</div>
            ${esc(cur.breakthrough)}
          </div>
          <div class="relay-card">
            <div class="relay-card-lbl coral">Rejected Trap / Ceiling</div>
            ${esc(cur.trap)}
          </div>
        </div>
      `;

      reveal(pillsWrap.children[sel]);
      pillsWrap.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => {
          sel = Number(b.dataset.idx);
          render();
        });
      });
      svgWrap.querySelectorAll(".relay-node").forEach((g) => {
        g.addEventListener("click", () => {
          sel = Number(g.dataset.idx);
          render();
        });
      });
    }

    prevBtn.addEventListener("click", () => {
      if (sel > 0) {
        sel -= 1;
        render();
      }
    });
    nextBtn.addEventListener("click", () => {
      if (sel < RELAY_STAGES.length - 1) {
        sel += 1;
        render();
      }
    });

    observeWidth(svgWrap, render);
  }

  // =========================================================================
  // 2. Chapter 2 — Cluster Swimlane & .bash_history Inverse Law
  // =========================================================================
  function initSwimlane() {
    const filterWrap = document.getElementById("swim-filter");
    const metricWrap = document.getElementById("swim-metric");
    const svgWrap = document.getElementById("swim-svg");
    const readoutWrap = document.getElementById("swim-readout");
    const noteWrap = document.getElementById("swim-note");
    const tagEl = document.getElementById("swim-tag");

    const filters = [
      { id: "top10cuda", label: "Top 10 CUDA" },
      { id: "all20", label: "All Active (20)" },
      { id: "contrast", label: "Swarms vs. Batchers" }
    ];
    const metrics = [
      { id: "jobs", label: "Slurm Jobs" },
      { id: "ssh", label: "SSH Logins" },
      { id: "both", label: "Jobs + SSH" }
    ];

    let curFilter = "top10cuda";
    let curMetric = "jobs";
    let selectedAcct = "asc04"; // wylited
    let selectedHour = null;

    function getRows() {
      const all = SWIMLANE_DATA.accounts;
      if (curFilter === "top10cuda") {
        const cudaHandles = new Set(
          SUBMISSIONS.filter((s) => s.stack === "CUDA sm_70" && s.latestStatus === "passed")
            .slice(0, 10)
            .map((s) => s.handle)
        );
        return all
          .filter((a) => cudaHandles.has(a.handle))
          .sort((a, b) => (a.medianMs || 99999) - (b.medianMs || 99999));
      }
      if (curFilter === "contrast") {
        const pick = new Set([
          "wylited",
          "Benson-mk",
          "berkinarisoy",
          "wuallen57730",
          "nooobkevin",
          "ngantszhang1008mc-create",
          "oak-23",
          "VCRedRain",
          "huangjerry114514",
          "Ob3cure"
        ]);
        return all
          .filter((a) => pick.has(a.handle))
          .sort((a, b) => b.jobs - a.jobs);
      }
      return all.slice(0, 20);
    }

    function render() {
      const rows = getRows();
      if (!rows.some((r) => r.acct === selectedAcct) && rows.length) {
        selectedAcct = rows[0].acct;
        selectedHour = null;
      }

      filterWrap.innerHTML = filters
        .map(
          (f) =>
            `<button type="button" data-f="${f.id}" aria-pressed="${f.id === curFilter}">${f.label}</button>`
        )
        .join("");
      metricWrap.innerHTML = metrics
        .map(
          (m) =>
            `<button type="button" data-m="${m.id}" aria-pressed="${m.id === curMetric}">${m.label}</button>`
        )
        .join("");

      const totJobsShown = rows.reduce((acc, r) => acc + r.jobs, 0);
      const totSshShown = rows.reduce((acc, r) => acc + r.ssh, 0);
      tagEl.textContent = `${rows.length} Accounts · ${fmtNum(totJobsShown)} Jobs · ${fmtNum(totSshShown)} SSH`;

      const totalHours = SWIMLANE_DATA.totalHours;
      const padL = 4;
      const padT = 32;
      const padB = 8;
      const rowH = 40;
      const cellW = 7;
      const W = padL + totalHours * cellW + 88;
      const H = padT + rows.length * rowH + padB;
      const handles = rows.map(row => {
        const color = ARCH_BY_ID[row.archetype]?.color || "#94a3b8";
        return `<button type="button" class="swim-row-hit" data-acct="${row.acct}" aria-pressed="${row.acct === selectedAcct}" style="--dot:${color}">
          <span>${esc(row.handle)}</span>
        </button>`;
      }).join("");

      // Day vertical guidelines
      const daysSvg = SWIMLANE_DATA.dayMarkers
        .map((dm) => {
          const x = padL + dm.hour * cellW;
          return `<line x1="${x.toFixed(1)}" y1="${padT - 4}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="rgba(148,163,184,0.16)"/>
          <text x="${(x + 3).toFixed(1)}" y="${padT - 9}" fill="#93a4be" font-size="9.5" font-family="JetBrains Mono, monospace">${dm.label}</text>`;
        })
        .join("");

      // Rows
      const rowsSvg = rows
        .map((r, ri) => {
          const y = padT + ri * rowH;
          const isSel = r.acct === selectedAcct;
          let bars = "";
          if (curMetric === "jobs" || curMetric === "both") {
            bars += r.jobBins
              .map(([hr, cnt]) => {
                const x = padL + hr * cellW;
                const alpha = Math.min(1, 0.3 + Math.log10(cnt + 1) / 2.2);
                const hBar = curMetric === "both" ? 13 : 24;
                const yBar = curMetric === "both" ? y + 6 : y + 8;
                return `<rect class="swim-cell" data-acct="${r.acct}" data-hr="${hr}" x="${x.toFixed(1)}" y="${yBar}" width="${Math.max(3.2, cellW + 0.5).toFixed(1)}" height="${hBar}" rx="1.5" fill="#38bdf8" fill-opacity="${alpha.toFixed(2)}">
                  <title>${esc(r.handle)} · ${hourToHktLabel(hr)}: ${cnt} Slurm jobs</title>
                </rect>`;
              })
              .join("");
          }
          if (curMetric === "ssh" || curMetric === "both") {
            bars += r.sshBins
              .map(([hr, cnt]) => {
                const x = padL + hr * cellW;
                const alpha = Math.min(1, 0.25 + Math.log10(cnt + 1) / 2.7);
                const hBar = curMetric === "both" ? 13 : 24;
                const yBar = curMetric === "both" ? y + 21 : y + 8;
                return `<rect class="swim-cell" data-acct="${r.acct}" data-hr="${hr}" x="${x.toFixed(1)}" y="${yBar}" width="${Math.max(3.2, cellW + 0.5).toFixed(1)}" height="${hBar}" rx="1.5" fill="#f59e0b" fill-opacity="${alpha.toFixed(2)}">
                  <title>${esc(r.handle)} · ${hourToHktLabel(hr)}: ${cnt} SSH logins</title>
                </rect>`;
              })
              .join("");
          }

          const rightLbl = r.medianMs ? fmtMs(r.medianMs) : r.jobs + " jobs";
          return `<g>
            <rect class="swim-row-hit" data-acct="${r.acct}" x="0" y="${y}" width="${W}" height="${rowH}" fill="${isSel ? "rgba(56,189,248,0.12)" : ri % 2 === 0 ? "rgba(255,255,255,0.015)" : "transparent"}"/>
            ${bars}
            <text x="${W - 6}" y="${y + 24}" fill="${r.medianMs && r.medianMs < 20 ? "#34d399" : "#93a4be"}" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="end">${rightLbl}</text>
          </g>`;
        })
        .join("");

      svgWrap.innerHTML = `<div class="swim-handles" style="--row-height:${rowH}px;--header-height:${padT}px">
        <strong>Handle</strong>${handles}
      </div><svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Hourly Slurm job and SSH login swimlane from Dec 19 to Dec 26 HKT">
        ${daysSvg}
        ${rowsSvg}
      </svg>`;

      const selObj = rows.find((r) => r.acct === selectedAcct) || rows[0];
      if (selObj) {
        let hrDetail = "Click any colored hour block to inspect hourly bursts.";
        if (selectedHour !== null) {
          const jPair = selObj.jobBins.find((b) => b[0] === selectedHour);
          const sPair = selObj.sshBins.find((b) => b[0] === selectedHour);
          hrDetail = `<strong>${hourToHktLabel(selectedHour)}</strong> — <strong>${jPair ? jPair[1] : 0}</strong> Slurm jobs and <strong>${sPair ? sPair[1] : 0}</strong> SSH logins for <code>${esc(selObj.handle)}</code>.`;
        } else {
          hrDetail = `<strong>${esc(selObj.handle)} (${selObj.acct})</strong>: ${fmtNum(selObj.jobs)} Slurm jobs (${selObj.short60Pct}% under 60s), ${fmtNum(selObj.ssh)} SSH logins, ${selObj.gpuMin} GPU-min, and <strong>${selObj.bashLines}</strong> interactive <code>.bash_history</code> lines.`;
        }

        readoutWrap.innerHTML = `
          <div class="readout-box"><div class="readout-label">Account</div><div class="readout-value cyan">${esc(selObj.handle)}</div></div>
          <div class="readout-box"><div class="readout-label">Slurm Jobs / SSH</div><div class="readout-value">${fmtNum(selObj.jobs)} / ${fmtNum(selObj.ssh)}</div></div>
          <div class="readout-box"><div class="readout-label">GPU-Min (&lt;60s)</div><div class="readout-value amber">${selObj.gpuMin}m (${selObj.short60Pct}%)</div></div>
          <div class="readout-box"><div class="readout-label">.bash_history / Score</div><div class="readout-value ${selObj.bashLines <= 8 ? "emerald" : "coral"}">${selObj.bashLines} ln · ${selObj.medianMs ? fmtMs(selObj.medianMs) : "—"}</div></div>
        `;
        noteWrap.innerHTML = hrDetail;
      }

      filterWrap.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => {
          curFilter = b.dataset.f;
          selectedHour = null;
          render();
        });
      });
      metricWrap.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => {
          curMetric = b.dataset.m;
          render();
        });
      });
      svgWrap.querySelectorAll(".swim-row-hit").forEach((el) => {
        el.addEventListener("click", () => {
          selectedAcct = el.dataset.acct;
          selectedHour = null;
          render();
        });
      });
      svgWrap.querySelectorAll(".swim-cell").forEach((el) => {
        el.addEventListener("click", (ev) => {
          ev.stopPropagation();
          selectedAcct = el.dataset.acct;
          selectedHour = Number(el.dataset.hr);
          render();
        });
      });
    }

    render();
  }

  function initInverseLaw() {
    const wrap = document.getElementById("inverse-cols");
    const automated = [
      { handle: "Benson-mk", ms: "11.69 ms", ssh: 1460, bash: 0 },
      { handle: "wylited", ms: "12.82 ms", ssh: 6234, bash: 3 },
      { handle: "ngantszhang1008mc-create", ms: "15.65 ms", ssh: 128, bash: 0 },
      { handle: "berkinarisoy", ms: "31.30 ms", ssh: 794, bash: 8 },
      { handle: "wuallen57730", ms: "34.33 ms", ssh: 712, bash: 0 },
      { handle: "huangjerry114514", ms: "55.52 ms", ssh: 20, bash: 0 }
    ];
    const manual = [
      { handle: "Ob3cure", ms: "118.7 ms (FAIL)", ssh: 60, bash: 523 },
      { handle: "xia770310-a11y", ms: "3.60 s", ssh: 4, bash: 508 },
      { handle: "honlamhuang-collab", ms: "546.0 ms", ssh: 13, bash: 359 },
      { handle: "nouvya", ms: "546.0 ms", ssh: 4, bash: 270 },
      { handle: "lyy-ust", ms: "558.1 ms", ssh: 12, bash: 146 },
      { handle: "0ash-0", ms: "52.44 s", ssh: 5, bash: 126 }
    ];

    const maxBash = 523;
    const colHtml = (title, cls, items, barCol) => `
      <div>
        <div class="inverse-col-title ${cls}">${title}</div>
        ${items
          .map((it) => {
            const pct = Math.max(2, (it.bash / maxBash) * 100);
            return `<div class="inverse-row">
              <span class="inverse-handle" title="${esc(it.handle)}">${esc(it.handle)}</span>
              <div class="inverse-bar-track"><div class="inverse-bar-fill" style="width:${pct.toFixed(1)}%; background:${barCol}"></div></div>
              <span class="inverse-stat">${it.bash} ln · ${it.ms}</span>
            </div>`;
          })
          .join("")}
      </div>
    `;

    wrap.innerHTML =
      colHtml("Top Automated CUDA (0–8 .bash_history lines)", "fast", automated, "#059669") +
      colHtml("Heavy Interactive Shell (126–523 .bash_history lines)", "manual", manual, "#e11d48");
  }

  // =========================================================================
  // 3. Chapter 3 — Switchable-Axis Scatter Plot (MeowAI Signature)
  // =========================================================================
  function initScatter() {
    const axesWrap = document.getElementById("scatter-axes");
    const legendWrap = document.getElementById("scatter-legend");
    const svgWrap = document.getElementById("scatter-svg");
    const inspectorWrap = document.getElementById("scatter-inspector");
    const noteWrap = document.getElementById("scatter-axis-note");
    const tagEl = document.getElementById("scatter-tag");

    const points = SUBMISSIONS.filter((s) => s.medianMs !== null); // 21 passed + Ob3cure's 118.72 ms prior pass

    const AXES = [
      {
        id: "jobs",
        label: "Slurm Jobs",
        key: "jobs",
        ticks: [1, 5, 20, 100, 500, 1500],
        maxVal: 1800,
        log1p: true,
        unit: "jobs",
        insight:
          "<strong>Slurm Jobs vs. Speed:</strong> Job volume separates heavy swarmers (<code>wylited</code> 1,302; <code>Benson-mk</code> 693) from one-shot PyTorch PRs — yet <code>ngantszhang1008mc-create</code> broke 15.65 ms in just <strong>34 jobs</strong> and <code>huangjerry114514</code> hit 55.52 ms in <strong>4 jobs</strong>."
      },
      {
        id: "ssh",
        label: "SSH Logins",
        key: "ssh",
        ticks: [2, 10, 50, 200, 1000, 6500],
        maxVal: 8000,
        log1p: true,
        unit: "SSH",
        insight:
          "<strong>SSH Logins vs. Speed:</strong> The cleanest separator of automated laptop-driven agents from manual workflows. Every sub-35 ms solver crossed 100+ SSH calls (<code>wylited</code> logged 6,234 automated RPC/poll sessions)."
      },
      {
        id: "gpuMin",
        label: "GPU Minutes",
        key: "gpuMin",
        ticks: [0.5, 3, 15, 60, 250, 1000],
        maxVal: 1200,
        log1p: true,
        unit: "GPU-min",
        insight:
          "<strong>GPU Compute Minutes vs. Speed:</strong> Notice the efficiency outliers on the far left: <code>huangjerry114514</code> used <strong>0.58 GPU-min</strong> on the shared V100s (developing on a local RTX), while <code>ngantszhang1008mc-create</code> needed just <strong>28.1 GPU-min</strong> to reach 15.65 ms."
      },
      {
        id: "loc",
        label: "Code Size (LOC)",
        key: "loc",
        ticks: [25, 100, 400, 1500, 5000, 10000],
        maxVal: 12000,
        log1p: false,
        minVal: 20,
        unit: "LOC",
        insight:
          "<strong>Code Size vs. Speed:</strong> Sub-16 ms solvers required 2,205–9,905 LOC of multi-kernel C++/CUDA + accuracy guards — while <code>berkinarisoy</code> achieved a remarkable <strong>31.30 ms in just 992 LOC</strong> (earning 25/25 on Radar)."
      },
      {
        id: "bashLines",
        label: ".bash_history Lines",
        key: "bashLines",
        ticks: [0, 5, 25, 100, 300, 600],
        maxVal: 700,
        log1p: true,
        unit: "lines",
        insight:
          "<strong>The .bash_history Inverse Law on full display:</strong> The fastest cluster accounts pile up along the left wall at <strong>0–8 interactive lines</strong>, while accounts typing 120–523 commands sit up in the 118 ms – 52 s band."
      }
    ];

    let curAxisId = "jobs";
    let selectedHandle = "ngantszhang1008mc-create";
    const enabledArch = new Set(ARCHETYPES.map((a) => a.id));

    function layoutScatter() {
      const compact = svgWrap.clientWidth < 640;
      const W = compact ? Math.max(280, svgWrap.clientWidth - 20) : 780;
      const H = compact ? 310 : 390;
      const padL = compact ? 49 : 66;
      const padR = compact ? 20 : 28;
      const padT = 22;
      const padB = 46;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const minYLog = Math.log10(8);
      const maxYLog = Math.log10(85000);
      const yFor = (ms) =>
        padT + plotH * (1 - (Math.log10(ms) - minYLog) / (maxYLog - minYLog));

      function xFor(val, axis) {
        if (axis.log1p) {
          const lo = Math.log10(1);
          const hi = Math.log10(axis.maxVal + 1);
          return padL + ((Math.log10(Math.max(0, val) + 1) - lo) / (hi - lo)) * plotW;
        }
        const lo = Math.log10(axis.minVal);
        const hi = Math.log10(axis.maxVal);
        return padL + ((Math.log10(Math.max(axis.minVal, val)) - lo) / (hi - lo)) * plotW;
      }

      // Build persistent SVG once so dots glide smoothly between axes!
      const refs = [
        { ms: 44301, lbl: "44,301 ms NumPy Ref", col: "#64748b" },
        { ms: 559.3, lbl: "559.3 ms PyTorch Ref", col: "#94a3b8" },
        { ms: 87.62, lbl: "87.62 ms CUDA Baseline", col: "#f59e0b" },
        { ms: 14.68, lbl: "14.68 ms Staff (nooobkevin)", col: "#34d399" }
      ];
      const yTicks = [10, 30, 100, 500, 3000, 20000, 60000];

      svgWrap.innerHTML = `<svg id="scatter-svg-el" viewBox="0 0 ${W} ${H}" role="img" aria-label="Switchable-axis performance scatter plot">
        <g id="sc-ygrid">
          ${yTicks
            .map((v) => {
              const y = yFor(v);
              const lbl = v >= 1000 ? v / 1000 + "s" : v + "ms";
              return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.1)"/>
              <text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" fill="#93a4be" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="end">${lbl}</text>`;
            })
            .join("")}
        </g>
        <g id="sc-xgrid"></g>
        <g id="sc-refs" class="${compact ? "compact" : ""}">
          ${refs
            .map((r) => {
              const y = yFor(r.ms);
              return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${r.col}" stroke-dasharray="5 4" stroke-opacity="0.5"/>
              <text x="${W - padR - 2}" y="${(y - 4).toFixed(1)}" fill="${r.col}" font-size="9.5" font-family="JetBrains Mono, monospace" text-anchor="end">${r.lbl}</text>`;
            })
            .join("")}
        </g>
        <text display="${compact ? "none" : "inline"}" x="14" y="${padT + plotH / 2}" fill="#93a4be" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="middle" transform="rotate(-90 14 ${padT + plotH / 2})">Median ms (log · faster ↓)</text>
        <text id="sc-xlabel" x="${padL + plotW / 2}" y="${H - 8}" fill="#cbd5e1" font-size="11" font-family="JetBrains Mono, monospace" text-anchor="middle"></text>
        <g id="sc-dots">
          ${points
            .map((s) => {
              const col = ARCH_BY_ID[s.archetype].color;
              const isFailedLatest = s.latestStatus !== "passed";
              const shortLbl =
                s.handle === "ngantszhang1008mc-create"
                  ? "ngantszhang"
                  : s.handle === "huangjerry114514"
                    ? "huangjerry"
                    : s.handle;
              const showDefaultLbl = [
                "Benson-mk",
                "wylited",
                "nooobkevin",
                "ngantszhang1008mc-create",
                "huangjerry114514",
                "berkinarisoy",
                "Ob3cure",
                "warmaster726"
              ].includes(s.handle);
              return `<g class="scatter-dot-g" data-handle="${esc(s.handle)}" tabindex="0" role="button" aria-label="${esc(s.handle)}: ${fmtMs(s.medianMs)}">
                <circle class="sc-hit" cx="0" cy="0" r="10" fill="transparent"/>
                <circle class="sc-halo" cx="0" cy="0" r="13" fill="${col}" fill-opacity="0"/>
                <circle class="sc-pt" cx="0" cy="0" r="${isFailedLatest ? 6 : 6.2}" fill="${isFailedLatest ? "#0d1322" : col}" stroke="${isFailedLatest ? col : "#0d1322"}" stroke-width="${isFailedLatest ? 2.4 : 1.6}"/>
                <text class="sc-lbl" data-featured="${showDefaultLbl}" x="9" y="3.5" fill="#e2e8f0" font-size="9.5" font-family="JetBrains Mono, monospace" opacity="${showDefaultLbl ? 0.85 : 0}">${esc(shortLbl)}</text>
              </g>`;
            })
            .join("")}
        </g>
      </svg>`;

      function renderInspector() {
        const s = SUB_BY_HANDLE[selectedHandle] || points[0];
        const arch = ARCH_BY_ID[s.archetype];
        const statusTag =
          s.latestStatus === "passed"
            ? `${fmtMs(s.medianMs)}`
            : `${fmtMs(s.medianMs)} (Prior Pass · Latest FAIL)`;
        const fmtPart = (value) => {
          if (value === null || value === undefined) return "—";
          return value >= 1000 ? `${(value / 1000).toFixed(2)}s` : `${value.toFixed(2)}ms`;
        };
        inspectorWrap.innerHTML = `
          <div class="inspector-head">
            <span class="inspector-handle">${esc(s.handle)} <span style="color:#93a4be;font-weight:400;">· PR #${s.pr} · ${esc(s.stack)}</span></span>
            <span class="inspector-badge" style="background:${arch.color}22;color:${arch.color};border:1px solid ${arch.color}66;">${esc(arch.short)}</span>
          </div>
          <div class="inspector-metrics">
            <div class="inspector-kv"><div class="k">Official Median</div><div class="v" style="color:${s.medianMs < 20 ? "#34d399" : "#38bdf8"}">${statusTag}</div></div>
            <div class="inspector-kv inspector-timings"><div class="k">Attn / Diff / Hot</div><div class="v">${[s.attnMs, s.diffMs, s.hotMs].map(fmtPart).join(" / ")}</div></div>
            <div class="inspector-kv"><div class="k">Slurm Jobs</div><div class="v">${fmtNum(s.jobs)}</div></div>
            <div class="inspector-kv"><div class="k">SSH Logins</div><div class="v">${fmtNum(s.ssh)}</div></div>
            <div class="inspector-kv"><div class="k">GPU Minutes</div><div class="v">${s.gpuMin} m</div></div>
            <div class="inspector-kv"><div class="k">LOC / .bash_hist</div><div class="v">${fmtNum(s.loc)} / ${s.bashLines}</div></div>
            <div class="inspector-kv"><div class="k">Radar Score</div><div class="v">${s.radarScore}/25 (LLM ${s.llmScore})</div></div>
          </div>
          <p class="inspector-desc">${esc(s.note)}</p>
        `;
      }

      function updatePositions() {
        const axis = AXES.find((a) => a.id === curAxisId);
        tagEl.textContent = `X: ${axis.label} · Y: Official Median ms (Log)`;
        noteWrap.innerHTML = axis.insight;
        document.getElementById("sc-xlabel").textContent = `${axis.label} (${axis.log1p ? "log(1+x)" : "log"} scale) →`;

        axesWrap.innerHTML = AXES.map(
          (a) =>
            `<button type="button" data-axis="${a.id}" aria-pressed="${a.id === curAxisId}">${a.label}</button>`
        ).join("");
        axesWrap.querySelectorAll("button").forEach((b) => {
          b.addEventListener("click", () => {
            curAxisId = b.dataset.axis;
            updatePositions();
          });
        });

        legendWrap.innerHTML = ARCHETYPES.map((a) => {
          const on = enabledArch.has(a.id);
          return `<button type="button" class="legend-chip ${on ? "" : "dimmed"}" data-arch="${a.id}" aria-pressed="${on}">
            <span class="legend-dot" style="background:${a.color}"></span>${esc(a.short)}
          </button>`;
        }).join("");
        legendWrap.querySelectorAll("button").forEach((b) => {
          b.addEventListener("click", () => {
            const id = b.dataset.arch;
            if (enabledArch.has(id) && enabledArch.size > 1) {
              enabledArch.delete(id);
            } else {
              enabledArch.add(id);
            }
            updatePositions();
          });
        });

        // Update X gridlines
        const xgrid = document.getElementById("sc-xgrid");
        xgrid.innerHTML = axis.ticks
          .filter((tick, index) => !compact || index % 2 === 0)
          .map((tv) => {
            const x = xFor(tv, axis);
            return `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="rgba(148,163,184,0.1)"/>
            <text x="${x.toFixed(1)}" y="${H - padB + 15}" fill="#93a4be" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="middle">${fmtNum(tv)}</text>`;
          })
          .join("");

        const occupied = [];
        const labels = [];
        if (!compact) {
          svgWrap.querySelectorAll("#sc-refs text").forEach(label => occupied.push(label.getBBox()));
        }
        document.querySelectorAll("#sc-dots .scatter-dot-g").forEach((g) => {
          const s = SUB_BY_HANDLE[g.dataset.handle];
          const x = xFor(s[axis.key], axis);
          const y = yFor(s.medianMs);
          const on = enabledArch.has(s.archetype);
          const isSel = s.handle === selectedHandle;
          g.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
          g.style.opacity = on ? "1" : "0.14";
          g.setAttribute("tabindex", on ? "0" : "-1");
          g.style.pointerEvents = on ? "" : "none";
          occupied.push({ x: x - 9, y: y - 9, width: 18, height: 18 });
          const halo = g.querySelector(".sc-halo");
          halo.setAttribute("fill-opacity", isSel ? "0.28" : "0");
          const lbl = g.querySelector(".sc-lbl");
          lbl.setAttribute("opacity", "0");
          lbl.setAttribute("font-weight", isSel ? "700" : "400");
          if (on && (isSel || (!compact && lbl.dataset.featured === "true"))) {
            labels.push({ lbl, x, y, isSel });
          }
        });
        labels.sort((first, second) => Number(second.isSel) - Number(first.isSel));
        for (const { lbl, x, y, isSel } of labels) {
          const width = lbl.getComputedTextLength() + 4;
          const center = Math.min(W - width, Math.max(padL, x - width / 2));
          const positions = [[x + 11, y - 8], [x - width - 11, y - 8], [center, y - 28], [center, y + 11]];
          let placed = false;
          for (const [left, top] of positions) {
            if (left < padL || left + width > W || top < 0 || top + 16 > H - padB) continue;
            if (occupied.some(box => left < box.x + box.width && left + width > box.x && top < box.y + box.height && top + 16 > box.y)) continue;
            occupied.push({ x: left, y: top, width, height: 16 });
            lbl.setAttribute("x", left + 2 - x);
            lbl.setAttribute("y", top + 12 - y);
            lbl.setAttribute("opacity", "1");
            placed = true;
            break;
          }
          if (!placed && isSel) {
            const fallbackTop = Math.min(H - padB - 18, Math.max(4, y - 24));
            lbl.setAttribute("x", center + 2 - x);
            lbl.setAttribute("y", fallbackTop + 12 - y);
            lbl.setAttribute("opacity", "1");
          }
        }

        renderInspector();
      }

      const svgEl = document.getElementById("scatter-svg-el");
      svgEl.addEventListener("click", (ev) => {
        if (ev.detail === 0) return;
        const rect = svgEl.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const mx = ((ev.clientX - rect.left) / rect.width) * W;
        const my = ((ev.clientY - rect.top) / rect.height) * H;
        const axis = AXES.find((a) => a.id === curAxisId);
        let best = null;
        let bestDist = 28;
        for (const s of points) {
          if (!enabledArch.has(s.archetype)) continue;
          const dx = xFor(s[axis.key], axis) - mx;
          const dy = yFor(s.medianMs) - my;
          const dist = Math.hypot(dx, dy);
          if (dist < bestDist) {
            bestDist = dist;
            best = s.handle;
          }
        }
        if (best) {
          selectedHandle = best;
          updatePositions();
        }
      });

      document.querySelectorAll("#sc-dots .scatter-dot-g").forEach((g) => {
        const pick = () => {
          selectedHandle = g.dataset.handle;
          updatePositions();
        };
        g.addEventListener("click", (ev) => {
          if (ev.detail === 0) pick();
        });
        if (matchMedia("(hover: hover)").matches) g.addEventListener("mouseenter", pick);
      });

      updatePositions();
    }
    observeWidth(svgWrap, layoutScatter);
  }

  // =========================================================================
  // 4. Chapter 4 — Five Harness Archetypes
  // =========================================================================
  function initArchetypes() {
    const tabsWrap = document.getElementById("arch-tabs");
    const panelWrap = document.getElementById("arch-panel");
    const tagEl = document.getElementById("arch-tag");
    let curIdx = 0;

    function render() {
      const a = ARCHETYPES[curIdx];
      tagEl.textContent = `Archetype ${curIdx + 1} of 5 · ${a.rangeMs}`;
      tabsWrap.innerHTML = ARCHETYPES.map(
        (item, i) =>
          `<button type="button" data-idx="${i}" aria-pressed="${i === curIdx}">${i + 1}. ${esc(item.short)}</button>`
      ).join("");

      const memberChips = a.members
        .map((h) => {
          const s = SUB_BY_HANDLE[h];
          const msStr = s ? (s.latestStatus === "passed" ? fmtMs(s.medianMs) : "FAIL") : "—";
          const prStr = s ? `PR #${s.pr}` : "";
          return `<span class="member-chip">${esc(h)} <span style="color:#64748b">${prStr}</span> <span class="ms">${msStr}</span></span>`;
        })
        .join("");

      panelWrap.innerHTML = `
        <div class="relay-detail" style="margin-top:0; border-left:3px solid ${a.color};">
          <div class="relay-detail-top">
            <h3 class="relay-model-title" style="color:${a.color}">${esc(a.name)}</h3>
            <span class="relay-delta-badge" style="color:${a.color};border-color:${a.color}66;background:${a.color}1a;">${a.count} PRs · ${esc(a.rangeMs)}</span>
          </div>
          <div style="font:12px var(--mono); color:#93a4be; margin-bottom:10px;">Typical Telemetry: ${esc(a.typicalLoop)}</div>
          <div class="member-strip">${memberChips}</div>
          <div class="arch-card-grid">
            <div class="arch-subcard">
              <h4 style="color:#38bdf8">Workflow Anatomy</h4>
              <p>${esc(a.anatomy)}</p>
            </div>
            <div class="arch-subcard">
              <h4 style="color:#fb7185">Observed Ceiling</h4>
              <p>${esc(a.ceiling)}</p>
            </div>
            <div class="arch-subcard">
              <h4 style="color:#34d399">Field Takeaway</h4>
              <p>${esc(a.lesson)}</p>
            </div>
          </div>
        </div>
      `;

      tabsWrap.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => {
          curIdx = Number(b.dataset.idx);
          render();
        });
      });
    }

    render();
  }

  // =========================================================================
  // 5. Chapter 5 — Five Forensic Surprises Microscope
  // =========================================================================
  function initMicroscope() {
    const tabsWrap = document.getElementById("micro-tabs");
    const stageWrap = document.getElementById("micro-stage");
    const tagEl = document.getElementById("micro-tag");

    const TABS = [
      { id: "pcie", label: "1. Asymmetric PCIe Bus", tag: "Tab 1 of 5 · slurm-cn01 Topology" },
      { id: "radar", label: "2. The requests Regex", tag: "Tab 2 of 5 · Agents Grading Agents" },
      { id: "oneline", label: "3. One-Line Killers", tag: "Tab 3 of 5 · Hidden Failures" },
      { id: "hack", label: "4. HACK_BOUNDS Shield", tag: "Tab 4 of 5 · Reachability Slicing" },
      { id: "shadow", label: "5. Law of the Shadow", tag: "Tab 5 of 5 · 24-Bit Wire Packing" }
    ];
    let curTab = "pcie";

    function renderPcie() {
      const p = MICROSCOPE.pcie;
      return `
        <div class="svg-frame pcie-diagram">
          <div class="host-root">slurm-cn01 Host Root</div>
          <div class="micro-grid-2">
            ${p.gpus.map(gpu => `
              <div class="pcie-link ${gpu.status}">
                <strong>GPU ${gpu.idx} · ${esc(gpu.busId)}</strong>
                <div>${esc(gpu.link)} · ${gpu.status === "full" ? "Full link" : "4× throttled slot"}</div>
                <div>Measured H2D ~${gpu.bwGBs} GB/s</div>
                <div class="bandwidth"><div style="width:${100 * gpu.bwGBs / p.gpus[1].bwGBs}%"></div></div>
                33.6 MB FP64 grid · ~${gpu.grid33mbMs} ms one-way
              </div>`).join("")}
          </div>
        </div>
        <div class="arch-card-grid" style="margin-top:14px;">
          ${p.discoverers
            .map(
              (d) => `<div class="arch-subcard">
                <h4 style="color:#38bdf8">${esc(d.acct)} · ${esc(d.handle)}</h4>
                <p>${esc(d.method)}</p>
              </div>`
            )
            .join("")}
        </div>
        <p class="stage-note">
          <strong>Four independent detective stories:</strong> Without any hint from staff, four teams noticed 4×
          variance across Slurm runs on <code>slurm-cn01</code>, inspected PCIe link widths, and wrote UUID/Bus-ID
          or live-bandwidth selectors so their solvers wouldn't get sandbagged by the ×4 slot.
        </p>
      `;
    }

    function renderRadar() {
      const rc = MICROSCOPE.radarComedy;
      const bars = rc.cases.map(item => {
        const color = item.radar < item.llm ? "var(--coral)" : item.radar === 25 ? "var(--emerald)" : "var(--cyan)";
        return `<div class="score-row">
          <div>${esc(item.handle)} · ${item.medianMs} ms</div>
          <div class="score-bars">
            <div style="width:${item.llm * 4}%"></div>
            <div style="width:${item.radar * 4}%;background:${color}"></div>
          </div>
          <strong style="color:${color}">${item.llm} → ${item.radar}</strong>
        </div>`;
      }).join("");
      return `
        <div class="prompt-bubble" style="border-left-color:#fb7185; margin-top:0;">
          <span class="prompt-tag" style="color:#fb7185;">${esc(rc.sourceFile)} · Static Regex That Fired On C++ Comments</span>
          ("network_import", re.compile(r"${esc(rc.regex)}"))
        </div>
        <div class="svg-frame">
          <div class="score-key">LLM review → Radar score (/25)<br>
            <span style="color:var(--coral)">Red flag / CPU cap</span> · <span style="color:var(--emerald)">25/25</span>
          </div>
          ${bars}
        </div>
        <p class="stage-note">
          <strong>Agents grading agents:</strong> <code>radar.py</code> ran DeepSeek Flash two-stage reviews on every PR,
          but its Python-oriented <code>\\brequests\\b</code> regex matched harmless English comments in C++ CUDA files
          (<code>// A full list requests a retry</code> in <code>Benson-mk</code> PR #10 and <code>wylited</code> PR #18),
          capping their <code>engineering</code> score at <strong>2.0/5.0</strong> while <code>berkinarisoy</code> (31.30 ms)
          earned the only <strong>25.0/25.0</strong>. See our recalibrated rubric in
          <a href="../radar-v2/index.html" style="color:#38bdf8;">Radar 2.0 Explorer →</a>
        </p>
      `;
    }

    function renderOneLine() {
      return `
        <div class="micro-grid-2">
          ${MICROSCOPE.oneLineBugs
            .map(
              (b) => `<div class="arch-subcard">
                <h4 style="color:#fb7185">PR #${b.pr} · ${esc(b.handle)} — ${esc(b.title)}</h4>
                <p style="margin-bottom:8px;"><strong style="color:#34d399;">Public check:</strong> ${esc(b.passedPublic)}</p>
                <p style="margin-bottom:10px;"><strong style="color:#fb7185;">Judge failure:</strong> ${esc(b.failedHidden)}</p>
                <div class="code-slab bad">${esc(b.badSnippet)}</div>
                <div class="code-slab good">${esc(b.fixSnippet)}</div>
              </div>`
            )
            .join("")}
        </div>
        <p class="stage-note">
          <strong>Why automated edge-case sweeps matter:</strong> Both failures were single-line oversights completely
          invisible on <code>public_bench</code> (where <code>N = 1024 ≠ D = 64</code>) or inside an interactive shell
          where PyTorch had been loaded by hand.
        </p>
      `;
    }

    function renderHack() {
      const hs = MICROSCOPE.hackShield;
      return `
        <div class="micro-table-wrap">
          <table class="micro-table">
            <thead>
              <tr>
                <th>Parameter</th>
                <th>HACK_BOUNDS Limit</th>
                <th>Hidden Bench Scale</th>
                <th>Sub-16ms Solver Fast-Path Gate</th>
                <th>Reachable in Hack?</th>
              </tr>
            </thead>
            <tbody>
              ${hs.bounds
                .map(
                  (row) => `<tr>
                    <td><code>${esc(row.param)}</code></td>
                    <td data-label="HACK_BOUNDS limit"><strong>${esc(row.hackMax)}</strong></td>
                    <td data-label="Hidden bench scale">${esc(row.benchVal)}</td>
                    <td data-label="Sub-16ms fast-path gate">${esc(row.gate)}</td>
                    <td data-label="Reachable in hack?">${row.reachable ? '<span class="pill-live">LIVE SURFACE</span>' : '<span class="pill-dead">DEAD CODE</span>'}</td>
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
        <div class="arch-card-grid" style="margin-top:14px;">
          ${hs.solvers
            .map(
              (s) => `<div class="arch-subcard">
                <h4 style="color:#34d399">PR #${s.pr} · ${esc(s.handle)} (${s.ms} ms)</h4>
                <p style="margin-bottom:6px;"><strong>Shielded:</strong> ${esc(s.fastGate)}</p>
                <p><strong>Real surface:</strong> ${esc(s.attackSurface)}</p>
              </div>`
            )
            .join("")}
        </div>
        <p class="stage-note">
          <strong>Reachability slicing beats blind fuzzing:</strong> Because <code>HACK_BOUNDS</code> caps
          <code>N ≤ 1024</code>, <code>H,W ≤ 512</code>, and <code>steps ≤ 30</code>, the riskiest high-speed paths
          (<code>N ≥ 3072</code>, <code>steps ≥ 96</code>, <code>H·W·T &gt; 2²³</code>) never execute during adversarial
          hacking. Effective AI red-teaming had to target reachable small-shape dispatch, catastrophic cancellation,
          and error-budget stacking. Explore the full red-team methodology in
          <a href="../brief/index.html" style="color:#38bdf8;">Hacking Brief →</a>
        </p>
      `;
    }

    function renderShadow() {
      const diff = MICROSCOPE.shadowLaw.diffusion;
      const hot = MICROSCOPE.shadowLaw.hotspot;
      function drawTrack(label, bars, totalLabel, totalCol) {
        const segments = bars.map(bar => `
          <span class="${bar.sub ? "sub-bar" : ""}" title="${bar.txt}" style="left:${bar.start * 20}%;width:${bar.dur * 20}%;background:${bar.col}"></span>`).join("");
        const legend = bars.map(bar => `<span style="color:${bar.col}">${bar.txt}</span>`).join(" · ");
        return `<div class="shadow-track">
          <div class="track-head">${label} <strong style="color:${totalCol}">${totalLabel}</strong></div>
          <div class="track-bars">${segments}</div>
          <div class="track-key">${legend}</div>
        </div>`;
      }

      return `
        <div class="svg-frame shadow-chart">
            <strong style="color:var(--cyan)">${esc(diff.label)} — Upload exposed</strong>
            ${drawTrack(
              "FP32 (4 B/cell)",
              [
                { start: 0, dur: 0.42, col: "#f59e0b", txt: "Attn" },
                { start: 0.42, dur: 1.38, col: "#fb7185", txt: "H2D 4B (1.38ms)" },
                { start: 1.8, dur: 2.95, col: "#38bdf8", txt: "Stencil + D2H" }
              ],
              "6.34 ms",
              "#cbd5e1"
            )}
            ${drawTrack(
              "24-bit (3 B/cell)",
              [
                { start: 0, dur: 0.22, col: "#a78bfa", txt: "Pack" },
                { start: 0.22, dur: 1.03, col: "#34d399", txt: "H2D 3B (1.03ms)" },
                { start: 1.25, dur: 2.95, col: "#38bdf8", txt: "Stencil + D2H" }
              ],
              "6.06 ms (−0.28)",
              "#34d399"
            )}

            <strong style="color:var(--coral)">${esc(hot.label)} — Upload hidden in attention shadow</strong>
            ${drawTrack(
              "FP32 (4 B/cell)",
              [
                { start: 0, dur: 2.15, col: "#f59e0b", txt: "Heavy Attention (2.15ms)" },
                { start: 0.1, dur: 0.78, col: "#34d399", txt: "H2D 4B (in shadow)", sub: true },
                { start: 2.15, dur: 2.46, col: "#38bdf8", txt: "Scatter + Stencil + D2H" }
              ],
              "4.61 ms (WIN)",
              "#34d399"
            )}
            ${drawTrack(
              "24-bit (3 B/cell)",
              [
                { start: 0, dur: 0.21, col: "#a78bfa", txt: "Pack" },
                { start: 0.21, dur: 2.15, col: "#f59e0b", txt: "Attention (delayed)" },
                { start: 2.36, dur: 2.43, col: "#38bdf8", txt: "Scatter + Stencil + D2H" }
              ],
              "4.79 ms (+0.18)",
              "#fb7185"
            )}
            <div class="track-key">Pack = CPU 24-bit packing · H2D = PCIe upload · D2H = download</div>
        </div>
        <div class="relay-two-col">
          <div class="relay-card"><div class="relay-card-lbl em">Diffusion (Exposed Wire)</div>${esc(diff.verdict)}</div>
          <div class="relay-card"><div class="relay-card-lbl coral">Hotspot (Shadowed Wire)</div>${esc(hot.verdict)}</div>
        </div>
      `;
    }

    function render() {
      const tab = TABS.find((t) => t.id === curTab);
      tagEl.textContent = tab.tag;
      tabsWrap.innerHTML = TABS.map(
        (t) =>
          `<button type="button" data-tab="${t.id}" aria-pressed="${t.id === curTab}">${t.label}</button>`
      ).join("");

      if (curTab === "pcie") stageWrap.innerHTML = renderPcie();
      else if (curTab === "radar") stageWrap.innerHTML = renderRadar();
      else if (curTab === "oneline") stageWrap.innerHTML = renderOneLine();
      else if (curTab === "hack") stageWrap.innerHTML = renderHack();
      else stageWrap.innerHTML = renderShadow();

      tabsWrap.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => {
          curTab = b.dataset.tab;
          render();
        });
      });
    }

    render();
  }

  // =========================================================================
  // 6. Chapter 6 — Sortable Economics Matrix & Spillover Timeline
  // =========================================================================
  function initEconomics() {
    const wrap = document.getElementById("econ-table-wrap");
    const tagEl = document.getElementById("econ-tag");
    const top10 = SUBMISSIONS.filter((s) => s.stack === "CUDA sm_70" && s.latestStatus === "passed").slice(0, 10);

    const cols = [
      { key: "medianMs", label: "Median ms", asc: true },
      { key: "jobs", label: "Slurm Jobs", asc: true },
      { key: "gpuMin", label: "GPU-Min", asc: true },
      { key: "ssh", label: "SSH", asc: true },
      { key: "loc", label: "LOC", asc: true },
      { key: "bashLines", label: ".bash_hist", asc: true },
      { key: "radarScore", label: "Radar", asc: false }
    ];
    let sortKey = "medianMs";
    let sortAsc = true;
    const sort = document.getElementById("econ-sort");
    const direction = document.getElementById("econ-direction");
    sort.innerHTML = cols.map(column => `<option value="${column.key}">${column.label}</option>`).join("");
    function sortBy(key) {
      sortAsc = key === sortKey ? !sortAsc : cols.find(column => column.key === key).asc;
      sortKey = key;
      render();
    }
    sort.addEventListener("change", () => sortBy(sort.value));
    direction.addEventListener("click", () => sortBy(sortKey));

    function render() {
      const sorted = [...top10].sort((a, b) =>
        sortAsc ? a[sortKey] - b[sortKey] : b[sortKey] - a[sortKey]
      );
      const colMeta = cols.find((c) => c.key === sortKey);
      tagEl.textContent = `Sorted by ${colMeta.label} (${sortAsc ? "asc" : "desc"})`;

      sort.value = sortKey;
      direction.textContent = sortAsc ? "↑ Asc" : "↓ Desc";
      direction.setAttribute("aria-label", sortAsc ? "Sort descending" : "Sort ascending");
      wrap.innerHTML = `<table class="econ-table">
        <thead>
          <tr>
            <th>Handle (PR)</th>
            ${cols
              .map((c) => {
                const isCur = c.key === sortKey;
                const arrow = isCur ? (sortAsc ? " ↑" : " ↓") : "";
                return `<th data-key="${c.key}" class="${isCur ? "sorted" : ""}" aria-sort="${isCur ? (sortAsc ? "ascending" : "descending") : "none"}"><button type="button">${c.label}${arrow}</button></th>`;
              })
              .join("")}
          </tr>
        </thead>
        <tbody>
          ${sorted
            .map((s, index) => {
              const arch = ARCH_BY_ID[s.archetype];
              const sortedCls = (key) => (key === sortKey ? " is-sorted" : "");
              return `<tr>
                <td class="econ-handle"><span class="econ-rank" style="color:${arch.color}">#${index + 1}</span> <code>${esc(s.handle)}</code> <span class="econ-pr">PR #${s.pr}</span></td>
                <td class="econ-ms${sortedCls("medianMs")}" data-key="medianMs" style="color:${s.medianMs < 16 ? "#34d399" : "#f8fafc"};font-weight:600;">${s.medianMs.toFixed(2)} ms</td>
                <td class="econ-metric${sortedCls("jobs")}" data-key="jobs" data-label="Jobs">${fmtNum(s.jobs)}</td>
                <td class="econ-metric${sortedCls("gpuMin")}" data-key="gpuMin" data-label="GPU-min">${s.gpuMin}</td>
                <td class="econ-metric${sortedCls("ssh")}" data-key="ssh" data-label="SSH">${fmtNum(s.ssh)}</td>
                <td class="econ-metric${sortedCls("loc")}" data-key="loc" data-label="LOC">${fmtNum(s.loc)}</td>
                <td class="econ-metric${sortedCls("bashLines")}" data-key="bashLines" data-label=".bash_hist">${s.bashLines}</td>
                <td class="econ-metric${sortedCls("radarScore")}" data-key="radarScore" data-label="Radar" style="color:${s.radarScore === 25 ? "#34d399" : s.radarScore < s.llmScore ? "#fb7185" : "#cbd5e1"}">${s.radarScore.toFixed(1)}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;

      wrap.querySelectorAll("th[data-key]").forEach((th) => {
        th.addEventListener("click", () => {
          sortBy(th.dataset.key);
        });
      });
    }

    render();
  }

  function initSpillover() {
    const list = document.getElementById("spillover-list");
    list.innerHTML = SPILLOVER_TIMELINE.map(
      (ev) => `<li class="spillover-item">
        <div class="spillover-meta">${esc(ev.date)} · <strong>${esc(ev.handle)}</strong> (PR #${ev.pr}) <span class="ms-tag">${ev.ms.toFixed(2)} ms</span></div>
        <div class="spillover-text">${esc(ev.event)}</div>
      </li>`
    ).join("");
  }

  // =========================================================================
  // 7. Chapter 7 — Four Open Questions
  // =========================================================================
  function initQuestions() {
    const wrap = document.getElementById("q-grid");
    const openSet = new Set(["01", "02", "03", "04"]);

    function render() {
      wrap.innerHTML = OPEN_QUESTIONS.map((q) => {
        const isOpen = openSet.has(q.num);
        return `<button type="button" class="q-card" data-q="${q.num}" aria-expanded="${isOpen}">
          <div class="q-num">Question ${q.num} · ${isOpen ? "Expanded −" : "Expand +"}</div>
          <div class="q-title">${esc(q.title)}</div>
          <p class="q-prompt">${esc(q.prompt)}</p>
          ${isOpen ? `<div class="q-body">${esc(q.body)}</div>` : ""}
        </button>`;
      }).join("");

      wrap.querySelectorAll(".q-card").forEach((btn) => {
        btn.addEventListener("click", () => {
          const id = btn.dataset.q;
          if (openSet.has(id)) openSet.delete(id);
          else openSet.add(id);
          render();
        });
      });
    }

    render();
  }

  // Boot all modules
  document.addEventListener("DOMContentLoaded", () => {
    initChrome();
    initHeroPreview();
    initRelay();
    initSwimlane();
    initInverseLaw();
    initScatter();
    initArchetypes();
    initMicroscope();
    initEconomics();
    initSpillover();
    initQuestions();
  });
})();
