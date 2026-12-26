(() => {
  "use strict";

  const REPO_URL = "https://github.com/hkust-asc/ws26-02-perf-challenge";
  const CUTOFF_ISO = "2026-12-27T00:00:00+08:00";
  const HANDLE_RE = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$/;
  const SHA_RE = /^(?:[0-9a-f]{40}|[0-9a-f]{64})$/i;
  const REGIMES = [
    { key: "attention", label: "Attention", alias: "bench_attn" },
    { key: "diffusion", label: "Diffusion", alias: "bench_stencil" },
    { key: "hotspot", label: "Hotspot", alias: "bench_hotspot" }
  ];

  const CPU_REF_MS = 44301.50;
  const GPU_REF_MS = 559.33;
  const OPTIMIZED_REF_MS = 87.62;

  const BASELINES = [
    {
      id: "ref-optimized",
      isRef: true,
      handle: "Optimized CUDA",
      stack: "CUDA C++",
      subtitle: "Organizer · Mixed precision",
      device: "GPU",
      ms: OPTIMIZED_REF_MS,
      date: "17 Dec 2026"
    },
    {
      id: "ref-gpu",
      isRef: true,
      handle: "PyTorch CUDA",
      stack: "PyTorch CUDA",
      subtitle: "DeepSeek Flash · V100 PCIe",
      device: "GPU",
      ms: GPU_REF_MS,
      date: "17 Dec 2026"
    },
    {
      id: "ref-cpu",
      isRef: true,
      handle: "NumPy",
      stack: "NumPy",
      subtitle: "DeepSeek Flash · 4 vCPUs",
      device: "CPU",
      ms: CPU_REF_MS,
      date: "17 Dec 2026"
    }
  ];

  const TERMINAL_SNIPPETS = {
    demo: [
      { dim: "# On slurm-head after copying the starter (see README)" },
      { cmd: "cd ~/ws26-02-perf-challenge" },
      { cmd: "srun -p gpu --gpus-per-node=1 --time=00:15:00 --pty bash" },
      { cmd: "module load python/3.12-sci && python3 eval.py --suite demo" },
      { dim: "# smoke PASS · public_small PASS" }
    ],
    batch: [
      { cmd: "cd ~/ws26-02-perf-challenge" },
      { cmd: "job=$(sbatch --parsable run_slurm.sh)" },
      { cmd: "squeue -j \"$job\" && cat \"slurm-$job.out\"" },
      { dim: "# runs all 4 public suites + 5 timed trials on V100" }
    ],
    submit: [
      { dim: "# After git add in the README submission steps" },
      { cmd: "git -C ~/asc-pr branch --show-current" },
      { cmd: "git -C ~/asc-pr diff --cached --name-only" },
      { dim: "# Only your submissions/ folder should appear" },
      { dim: "# Push the submit branch, then open a PR on GitHub" }
    ],
    hack: [
      { cmd: "python3 make_hack_example.py" },
      { cmd: "python3 eval.py --verify-hack example_hack.npz --solution solution.py" },
      { dim: "# exit 0: counterexample broke target · exit 1: defended" }
    ]
  };

  const MS_FMT = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  });

  const HKT_FMT = new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Hong_Kong",
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23"
  });

  const state = {
    entries: [],
    updated: null,
    loadError: false,
    view: "table",
    device: "all",
    scale: "log",
    stack: "all",
    query: "",
    showBaselines: true,
    termTab: "demo"
  };

  const el = {};

  function $(id) {
    return document.getElementById(id);
  }

  function elNode(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function stackMeta(stackName) {
    const s = String(stackName || "").toLowerCase();
    if (s.includes("triton")) return { abbr: "TR", bg: "#eff6ff", fg: "#1d4ed8", bd: "#bfdbfe" };
    if (s.includes("pytorch") || s.includes("torch")) return { abbr: "PT", bg: "#fff1ee", fg: "#d64527", bd: "#fbc7bc" };
    if (s.includes("cuda") || s.includes("cupy") || s.includes("nvcc")) return { abbr: "CU", bg: "#edf9f0", fg: "#237a38", bd: "#b7e4c2" };
    if (s.includes("rust")) return { abbr: "RS", bg: "#fdf2ec", fg: "#a83c12", bd: "#f5c7b0" };
    if (s.includes("c++") || s.includes("cpp")) return { abbr: "C+", bg: "#eef4fb", fg: "#0b4f8a", bd: "#bfd5ee" };
    if (s.includes("openmp") || s === "c" || s.startsWith("c ")) return { abbr: "C", bg: "#eef2f9", fg: "#2b4278", bd: "#c7d3eb" };
    if (s.includes("numba")) return { abbr: "NB", bg: "#ecfafd", fg: "#0369a1", bd: "#bae6fd" };
    if (s.includes("jax")) return { abbr: "JX", bg: "#f3efff", fg: "#5b21b6", bd: "#ddd6fe" };
    if (s.includes("numpy") || s.includes("scipy")) return { abbr: "NP", bg: "#eef4fc", fg: "#2d5ca8", bd: "#c4d7f5" };
    if (s.includes("open")) return { abbr: "#1", bg: "#fdf0e6", fg: "#c2410c", bd: "#f6d3b8" };
    const clean = (stackName || "PY").replace(/[^A-Za-z0-9]/g, "").slice(0, 2).toUpperCase() || "PY";
    return { abbr: clean, bg: "#f3f1ec", fg: "#57534e", bd: "#dcd8cf" };
  }

  function makeStackBadge(stackName, large) {
    const meta = stackMeta(stackName);
    const wrap = elNode("span", large ? "stack-badge stack-badge--lg" : "stack-badge");
    wrap.style.background = meta.bg;
    wrap.style.borderColor = meta.bd;
    wrap.title = stackName || "Stack";

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    const text = document.createElementNS(svgNS, "text");
    text.setAttribute("x", "12");
    text.setAttribute("y", "16");
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("font-family", "JetBrains Mono, ui-monospace, monospace");
    text.setAttribute("font-size", meta.abbr.length > 1 ? "10.5" : "12");
    text.setAttribute("font-weight", "700");
    text.setAttribute("fill", meta.fg);
    text.textContent = meta.abbr;
    svg.appendChild(text);
    wrap.appendChild(svg);
    return wrap;
  }

  function formatMs(ms) {
    return MS_FMT.format(ms);
  }

  function formatSpeedup(ms) {
    const ratio = CPU_REF_MS / ms;
    if (ratio >= 100) return `${Math.round(ratio).toLocaleString("en-US")}×`;
    if (ratio >= 10) return `${ratio.toFixed(1)}×`;
    return `${ratio.toFixed(2)}×`;
  }

  function computeBarPercent(ms, rows, scale) {
    if (!rows.length) return 100;
    const minMs = Math.min(...rows.map((r) => r.ms));
    const maxMs = Math.max(...rows.map((r) => r.ms), CPU_REF_MS);
    if (scale === "linear") {
      const pct = (minMs / ms) * 100;
      return Math.max(4, Math.min(100, pct));
    }
    const logMin = Math.log10(minMs);
    const logMax = Math.log10(Math.max(maxMs * 1.15, minMs * 2));
    const logVal = Math.log10(ms);
    const norm = 1 - (logVal - logMin) / Math.max(0.01, logMax - logMin);
    return Math.max(12, Math.min(100, 14 + norm * 86));
  }

  function validMs(value) {
    return Number.isFinite(value) && value > 0;
  }

  function normalizeHistory(history) {
    if (!Array.isArray(history)) return [];
    return history
      .filter((run) => typeof run?.sha === "string" && SHA_RE.test(run.sha) && validMs(run.ms))
      .map(({ sha, ms, at }) => ({
        sha, ms, at: typeof at === "string" && Number.isFinite(Date.parse(at)) ? at : null
      }));
  }

  function normalizeRegimes(raw) {
    if (!raw || typeof raw !== "object") return null;
    const regimes = {};
    for (const { key, alias } of REGIMES) {
      const value = raw[key] ?? raw[alias];
      if (!validMs(value)) return null;
      regimes[key] = value;
    }
    return regimes;
  }

  function normalizeEntry(raw) {
    if (!raw || typeof raw !== "object") return null;
    const handle = typeof raw.handle === "string" ? raw.handle.trim() : "";
    const stack = typeof raw.stack === "string" ? raw.stack.trim() : "";
    const device = raw.device === "CPU" || raw.device === "GPU" ? raw.device : "";
    const sha = typeof raw.sha === "string" ? raw.sha.trim() : "";
    const pr = Number(raw.pr);
    const ms = Number(raw.ms);
    if (!HANDLE_RE.test(handle) || !stack || !device || !SHA_RE.test(sha)) return null;
    if (!Number.isInteger(pr) || pr <= 0 || !validMs(ms)) return null;
    const radar = raw.radar && typeof raw.radar === "object" ? raw.radar : null;
    const history = normalizeHistory(raw.history);
    const regimes = normalizeRegimes(raw.regimes);
    return { isRef: false, handle, stack, device, pr, sha, ms, radar, history, regimes };
  }

  function normalizePayload(payload) {
    if (!payload || typeof payload !== "object" || !Array.isArray(payload.entries)) {
      throw new Error("Invalid leaderboard.json schema");
    }
    let updated = null;
    if (typeof payload.updated === "string" && !Number.isNaN(Date.parse(payload.updated))) {
      updated = new Date(payload.updated);
    }
    const entries = payload.entries.map(normalizeEntry).filter(Boolean);
    entries.sort((a, b) => a.ms - b.ms || a.pr - b.pr || a.handle.localeCompare(b.handle));
    entries.forEach((entry, index) => {
      entry.rank = index && entry.ms === entries[index - 1].ms ? entries[index - 1].rank : index + 1;
    });
    return { updated, entries };
  }

  function renderTerminal() {
    const lines = TERMINAL_SNIPPETS[state.termTab] || TERMINAL_SNIPPETS.demo;
    const frag = document.createDocumentFragment();
    lines.forEach((line) => {
      const code = document.createElement("code");
      if (line.dim) {
        code.className = "t-dim";
        code.textContent = line.dim;
      } else {
        const prompt = elNode("span", "t-prompt", "$ ");
        code.append(prompt, document.createTextNode(line.cmd));
      }
      frag.appendChild(code);
    });
    el.termBody.replaceChildren(frag);
    el.termTabs.forEach((btn) => {
      btn.setAttribute("aria-selected", String(btn.dataset.term === state.termTab));
    });
  }

  async function copyTerminalCommands() {
    const lines = TERMINAL_SNIPPETS[state.termTab] || [];
    const text = lines.filter((l) => l.cmd).map((l) => l.cmd).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      el.termCopy.textContent = "Copied";
      setTimeout(() => {
        el.termCopy.textContent = "Copy";
      }, 1500);
    } catch {
      el.termCopy.textContent = "Press Ctrl+C";
      setTimeout(() => {
        el.termCopy.textContent = "Copy";
      }, 1500);
    }
  }

  function updateCountdownAndSchedule() {
    const now = new Date();
    const cutoff = new Date(CUTOFF_ISO);
    const diffMs = cutoff.getTime() - now.getTime();
    if (diffMs <= 0) {
      el.statCountdown.textContent = "Closed";
      el.statCountdownLabel.textContent = "initial PR window";
    } else {
      const totalHours = Math.floor(diffMs / 3600000);
      const days = Math.floor(totalHours / 24);
      const hours = totalHours % 24;
      el.statCountdown.textContent = days > 0 ? `${days}d ${hours}h` : `${hours}h`;
      el.statCountdownLabel.textContent = "to Dec 27 cutoff";
    }

    const hktDateStr = new Intl.DateTimeFormat("en-CA", {
      timeZone: "Asia/Hong_Kong",
      year: "numeric",
      month: "2-digit",
      day: "2-digit"
    }).format(now);

    const parts = {};
    HKT_FMT.formatToParts(now).forEach((p) => {
      parts[p.type] = p.value;
    });
    el.hktNow.textContent = `Now: ${parts.day} ${parts.month} ${parts.year} · ${parts.hour}:${parts.minute} HKT`;

    document.querySelectorAll("#schedule-rail .rail__item").forEach((item) => {
      const active = hktDateStr >= item.dataset.start && hktDateStr <= item.dataset.end;
      item.classList.toggle("is-active", active);
    });
  }

  function renderHero() {
    const count = state.entries.length;
    el.statEntries.textContent = String(count);
    el.statEntriesLabel.textContent = count === 1 ? "qualified entry" : "qualified entries";

    if (count > 0) {
      const best = state.entries[0];
      el.statBest.textContent = `${formatMs(best.ms)} ms`;
      el.statBestLabel.textContent = `fastest (#1 ${best.handle})`;
      el.statSpeedup.textContent = formatSpeedup(best.ms);
      el.leadersEyebrow.textContent = "Current leaders";
    } else {
      el.statBest.textContent = `${formatMs(OPTIMIZED_REF_MS)} ms`;
      el.statBestLabel.textContent = "fastest reference";
      el.statSpeedup.textContent = formatSpeedup(OPTIMIZED_REF_MS);
      el.leadersEyebrow.textContent = "Reference runs";
    }

    const frag = document.createDocumentFragment();

    if (count > 0) {
      state.entries.slice(0, 3).forEach((entry) => {
        const btn = elNode("button", "news__row");
        btn.type = "button";
        btn.addEventListener("click", () => openEntryModal(entry));

        const badge = makeStackBadge(entry.stack, true);
        const textWrap = document.createElement("div");
        textWrap.append(elNode("span", "news__title", entry.handle));
        const sub = elNode("span", "news__sub");
        sub.append(
          elNode("span", "news__rk", `#${entry.rank}`),
          document.createTextNode(` · ${entry.stack} · ${entry.device}`)
        );
        textWrap.append(sub);

        const metric = elNode("div", "news__metric");
        metric.append(
          document.createTextNode(`${formatMs(entry.ms)} ms`),
          elNode("small", "", formatSpeedup(entry.ms))
        );
        const chev = elNode("span", "news__chev", "›");
        btn.append(badge, textWrap, metric, chev);
        frag.appendChild(btn);
      });
    } else {
      BASELINES.forEach((ref) => {
        const btn = elNode("button", "news__row");
        btn.type = "button";
        btn.addEventListener("click", () => openEntryModal(ref));

        const badge = makeStackBadge(ref.stack, true);
        const textWrap = document.createElement("div");
        textWrap.append(elNode("span", "news__title", ref.handle));
        const sub = elNode("span", "news__sub");
        sub.append(
          elNode("span", "news__rk--ref", ref.device),
          document.createTextNode(` · ${ref.subtitle}`)
        );
        textWrap.append(sub);

        const metric = elNode("div", "news__metric");
        metric.append(
          document.createTextNode(`${formatMs(ref.ms)} ms`),
          elNode("small", "", formatSpeedup(ref.ms))
        );
        btn.append(badge, textWrap, metric, elNode("span", "news__chev", "›"));
        frag.appendChild(btn);
      });
    }

    el.heroLeaders.replaceChildren(frag);
  }

  function populateStacks() {
    const seen = new Map();
    [...state.entries, ...BASELINES].forEach((row) => {
      const key = row.stack.toLowerCase();
      if (!seen.has(key)) seen.set(key, row.stack);
    });
    const prev = state.stack;
    const frag = document.createDocumentFragment();
    const allOpt = document.createElement("option");
    allOpt.value = "all";
    allOpt.textContent = "All stacks";
    frag.appendChild(allOpt);

    Array.from(seen.values())
      .sort((a, b) => a.localeCompare(b))
      .forEach((stack) => {
        const opt = document.createElement("option");
        opt.value = stack;
        opt.textContent = stack;
        frag.appendChild(opt);
      });
    el.stackFilter.replaceChildren(frag);
    el.stackFilter.value = seen.has(prev.toLowerCase()) ? prev : "all";
    state.stack = el.stackFilter.value;
  }

  function getFilteredRows() {
    const pool = state.showBaselines ? [...state.entries, ...BASELINES] : [...state.entries];
    const filtered = pool.filter((row) => {
      if (state.device !== "all" && row.device !== state.device) return false;
      if (state.stack !== "all" && row.stack.toLowerCase() !== state.stack.toLowerCase()) return false;
      if (state.query) {
        const hay = `${row.handle} ${row.stack} ${row.device}`.toLowerCase();
        if (!hay.includes(state.query)) return false;
      }
      return true;
    });
    filtered.sort((left, right) => left.ms - right.ms);
    return filtered;
  }

  function hasActiveFilters() {
    return state.device !== "all" || state.stack !== "all" || state.query !== "" || !state.showBaselines;
  }

  function renderBoard() {
    const rows = getFilteredRows();
    const totalEntries = state.entries.length;
    const visibleEntries = rows.filter((r) => !r.isRef).length;
    const visibleRefs = rows.filter((r) => r.isRef).length;

    el.boardChip.textContent =
      totalEntries > 0 ? `${totalEntries} ranked` : "Leaderboard";

    const parts = [];
    parts.push(`${visibleEntries} qualified ${visibleEntries === 1 ? "run" : "runs"}`);
    if (visibleRefs > 0) parts.push(`${visibleRefs} REF ${visibleRefs === 1 ? "baseline" : "baselines"}`);
    el.ledgerStatus.textContent = parts.join(" · ");
    el.resetFilters.hidden = !hasActiveFilters();

    if (state.updated) {
      const p = {};
      HKT_FMT.formatToParts(state.updated).forEach((item) => {
        p[item.type] = item.value;
      });
      el.updatedStatus.textContent = `Updated ${p.day} ${p.month} · ${p.hour}:${p.minute} HKT`;
    } else {
      el.updatedStatus.textContent = totalEntries > 0 ? "Updated recently" : "Awaiting first PR";
    }

    el.barsScaleChip.textContent =
      state.scale === "log" ? "Log scale · fuller bar = faster" : "Linear throughput · fuller bar = faster";

    const empty = rows.length === 0;
    el.emptyFilter.hidden = !empty;
    el.tableView.hidden = empty || state.view !== "table";
    el.barsView.hidden = empty || state.view !== "bars";

    if (!empty) {
      renderTable(rows);
      renderBars(rows, el.barsList);
    }
    renderTrackCards();
  }

  function commitLink(sha) {
    const link = elNode("a", "mono-link", sha.slice(0, 7));
    link.href = `${REPO_URL}/commit/${sha}`;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return link;
  }

  function bestRun({ history, sha }) {
    return history.reduce((best, run) =>
      run.ms < best.ms || (run.ms === best.ms && run.sha === sha) ? run : best
    );
  }

  function historyChart(history, best, compact) {
    const svgNode = (tag) => document.createElementNS("http://www.w3.org/2000/svg", tag);
    const svg = svgNode("svg");
    const width = compact ? 72 : 480;
    const height = compact ? 24 : 100;
    const pad = compact ? 4 : 8;
    const count = history.length;
    const first = formatMs(history[0].ms);
    const summary = count === 1 ? `1 run: ${first} ms`
      : `${count} runs: ${first} → ${formatMs(history[count - 1].ms)} ms`;
    const title = svgNode("title");
    title.textContent = `${summary} · Best ${formatMs(best.ms)} ms at ${best.sha.slice(0, 7)}`;
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", title.textContent);
    svg.setAttribute("class", compact ? "sparkline" : "history-chart");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.append(title);

    const max = history.reduce((value, run) => Math.max(value, run.ms), best.ms);
    const points = history.map((run, index) => {
      const position = count > 1 ? index / (count - 1) : 0.5;
      const latency = max > best.ms ? (max - run.ms) / (max - best.ms) : 0.5;
      return { run, cx: pad + position * (width - 2 * pad), cy: pad + latency * (height - 2 * pad) };
    });
    if (count > 1) {
      const line = svgNode("polyline");
      line.setAttribute("points", points.map(({ cx, cy }) => `${cx},${cy}`).join(" "));
      svg.append(line);
    }
    points.forEach(({ run, cx, cy }) => {
      if (compact && run !== best) return;
      const dot = svgNode("circle");
      dot.setAttribute("cx", cx);
      dot.setAttribute("cy", cy);
      dot.setAttribute("r", run === best ? (compact ? 3 : 6) : 4);
      if (run === best) dot.setAttribute("class", "best-point");
      if (!compact) {
        const label = svgNode("title");
        label.textContent = `${run.sha.slice(0, 7)} · ${formatMs(run.ms)} ms${run === best ? " · Best" : ""}`;
        dot.append(label);
      }
      svg.append(dot);
    });
    return svg;
  }

  function renderTable(rows) {
    const frag = document.createDocumentFragment();

    rows.forEach((row) => {
      const tr = document.createElement("tr");
      if (row.isRef) tr.className = "row-ref";
      tr.dataset.clickable = "true";
      tr.addEventListener("click", (evt) => {
        if (evt.target.closest("a")) return;
        openEntryModal(row);
      });

      const tdRk = elNode("td", "rk");
      if (row.isRef) {
        tdRk.append(elNode("span", "chip chip--ref", "REF"));
      } else {
        tdRk.textContent = String(row.rank);
      }

      const tdImpl = document.createElement("td");
      const impl = elNode("div", "impl");
      impl.append(makeStackBadge(row.stack, false));
      const text = document.createElement("div");
      const name = elNode("button", "impl__name", row.handle);
      name.type = "button";
      name.setAttribute("aria-haspopup", "dialog");
      text.append(name, elNode("div", "impl__sub", row.isRef ? row.subtitle : `${row.stack} · @${row.handle}`));
      impl.append(text);
      tdImpl.append(impl);

      const tdMs = elNode("td", "num");
      const score = elNode("div", "score");
      const val = document.createElement("span");
      val.append(elNode("b", "", formatMs(row.ms)), elNode("span", "score__unit", "ms"));
      const bar = elNode("span", "score__bar");
      const fill = document.createElement("i");
      fill.style.width = `${computeBarPercent(row.ms, rows, state.scale).toFixed(1)}%`;
      bar.append(fill);
      score.append(val, bar);
      tdMs.append(score);

      const tdSpd = elNode("td", "num mono", formatSpeedup(row.ms));

      const tdHistory = elNode("td", "history-cell");
      if (row.history?.length > 1) {
        tdHistory.append(historyChart(row.history, bestRun(row), true));
      } else {
        tdHistory.textContent = row.isRef ? "—" : "1 run";
      }

      const tdDev = elNode("td", "hide-sm");
      tdDev.append(elNode("span", row.device === "GPU" ? "chip chip--gpu" : "chip chip--cpu", row.device));

      const tdPr = elNode("td", "num hide-sm");
      if (row.isRef) {
        tdPr.textContent = "—";
        tdPr.classList.add("muted");
      } else {
        const prA = elNode("a", "mono-link", `#${row.pr}`);
        prA.href = `${REPO_URL}/pull/${row.pr}`;
        prA.target = "_blank";
        prA.rel = "noopener noreferrer";
        tdPr.append(prA);
      }

      const tdSha = elNode("td", "num hide-sm");
      if (row.isRef) {
        tdSha.textContent = "—";
        tdSha.classList.add("muted", "mono");
      } else {
        tdSha.append(commitLink(row.sha));
      }

      tr.append(tdRk, tdImpl, tdMs, tdSpd, tdHistory, tdDev, tdPr, tdSha);
      frag.appendChild(tr);
    });

    el.tbody.replaceChildren(frag);
  }

  function renderBars(rows, container) {
    const frag = document.createDocumentFragment();
    rows.forEach((row, idx) => {
      const cls = ["tbar"];
      if (row.isRef) cls.push("tbar--ref");
      else if (idx === 0 || row.rank === 1) cls.push("tbar--first");
      const btn = elNode("button", cls.join(" "));
      btn.type = "button";
      btn.addEventListener("click", () => openEntryModal(row));

      const fill = elNode("span", "tbar__fill");
      fill.style.width = `${computeBarPercent(row.ms, rows, state.scale).toFixed(1)}%`;
      const rk = elNode("span", "tbar__rk", row.isRef ? "REF" : String(row.rank));
      const badge = makeStackBadge(row.stack, false);
      const name = elNode("span", "tbar__name", row.handle);
      const val = elNode("span", "tbar__val", `${formatMs(row.ms)} ms`);
      const spd = elNode("span", "tbar__sub", formatSpeedup(row.ms));

      btn.append(fill, rk, badge, name, val, spd);
      frag.appendChild(btn);
    });
    container.replaceChildren(frag);
  }

  function renderTrackCards() {
    const renderOne = (device, container, countEl) => {
      const entries = state.entries.filter((e) => e.device === device);
      const refs = BASELINES.filter((ref) => state.showBaselines && ref.device === device);
      const combined = [...entries, ...refs].sort((a, b) => a.ms - b.ms).slice(0, 6);
      renderBars(combined, container);
      const count = `${entries.length} ${entries.length === 1 ? "entry" : "entries"}`;
      countEl.textContent = refs.length ? `${count} + ${refs.length} REF` : count;
    };
    $("track-cards").hidden = !state.entries.length || hasActiveFilters();
    renderOne("GPU", el.gpuTrackBars, el.gpuTrackCount);
    renderOne("CPU", el.cpuTrackBars, el.cpuTrackCount);
  }

  function buildRadarSvg(radar) {
    const axes = [
      { key: "cpu", label: "CPU" },
      { key: "gpu", label: "GPU" },
      { key: "algorithm", label: "Algorithm" },
      { key: "system", label: "System" },
      { key: "rigor", label: "Rigor" }
    ];
    const values = axes.map((a) => {
      const v = Number(radar[a.key]);
      return Number.isFinite(v) ? Math.max(0, Math.min(5, v)) : 0;
    });
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 260 220");
    svg.setAttribute("width", "240");
    svg.setAttribute("height", "204");
    const cx = 130;
    const cy = 114;
    const R = 74;

    for (let ring = 1; ring <= 5; ring += 1) {
      const pts = axes.map((_, i) => {
        const ang = -Math.PI / 2 + (i * 2 * Math.PI) / axes.length;
        const r = (R * ring) / 5;
        return `${(cx + r * Math.cos(ang)).toFixed(1)},${(cy + r * Math.sin(ang)).toFixed(1)}`;
      });
      const poly = document.createElementNS(svgNS, "polygon");
      poly.setAttribute("points", pts.join(" "));
      poly.setAttribute("fill", "none");
      poly.setAttribute("stroke", "#dcd8cf");
      poly.setAttribute("stroke-width", "1");
      svg.appendChild(poly);
    }

    axes.forEach((a, i) => {
      const ang = -Math.PI / 2 + (i * 2 * Math.PI) / axes.length;
      const x2 = cx + R * Math.cos(ang);
      const y2 = cy + R * Math.sin(ang);
      const line = document.createElementNS(svgNS, "line");
      line.setAttribute("x1", String(cx));
      line.setAttribute("y1", String(cy));
      line.setAttribute("x2", x2.toFixed(1));
      line.setAttribute("y2", y2.toFixed(1));
      line.setAttribute("stroke", "#e7e4dd");
      svg.appendChild(line);

      const lx = cx + (R + 20) * Math.cos(ang);
      const ly = cy + (R + 18) * Math.sin(ang);
      const label = document.createElementNS(svgNS, "text");
      label.setAttribute("x", lx.toFixed(1));
      label.setAttribute("y", (ly + 4).toFixed(1));
      label.setAttribute("text-anchor", "middle");
      label.setAttribute("font-family", "JetBrains Mono, monospace");
      label.setAttribute("font-size", "10.5");
      label.setAttribute("fill", "#57534e");
      label.textContent = `${a.label} ${values[i].toFixed(1)}`;
      svg.appendChild(label);
    });

    const dataPts = values.map((v, i) => {
      const ang = -Math.PI / 2 + (i * 2 * Math.PI) / axes.length;
      const r = (R * v) / 5;
      return `${(cx + r * Math.cos(ang)).toFixed(1)},${(cy + r * Math.sin(ang)).toFixed(1)}`;
    });
    const area = document.createElementNS(svgNS, "polygon");
    area.setAttribute("points", dataPts.join(" "));
    area.setAttribute("fill", "rgba(37, 99, 235, 0.18)");
    area.setAttribute("stroke", "#2563eb");
    area.setAttribute("stroke-width", "2");
    svg.appendChild(area);
    return svg;
  }

  function regimeSection(regimes) {
    const section = elNode("section", "modal-section");
    const values = elNode("dl", "regime-list");
    REGIMES.forEach(({ key, label }) => {
      const item = elNode("div");
      item.append(elNode("dt", "", label), elNode("dd", "mono", `${formatMs(regimes[key])} ms`));
      values.append(item);
    });
    section.append(elNode("h4", "", "Workload medians"), values);
    return section;
  }

  function historySection(entry) {
    const history = entry.history;
    const best = bestRun(entry);
    const section = elNode("section", "modal-section");
    section.append(elNode("h4", "", "Optimization progression"), historyChart(history, best, false));
    if (history.length > 1) {
      section.append(elNode("p", "history-note", "Latency change vs previous run · Lower is better"));
    }

    const list = elNode("ol", "history-list");
    history.forEach((run, index) => {
      const item = elNode("li");
      const commit = elNode("span");
      commit.append(commitLink(run.sha));
      if (run === best) commit.append(elNode("span", "history-best", "Best"));
      const latency = elNode("span", "mono", `${formatMs(run.ms)} ms`);
      const delta = elNode("span", "mono muted", "—");
      if (index > 0) {
        const change = run.ms - history[index - 1].ms;
        delta.textContent = `${change > 0 ? "+" : ""}${formatMs(change)} ms`;
        if (change < 0) delta.classList.add("history-gain");
      }
      const timestamp = elNode("time", "muted", "—");
      if (run.at) {
        const date = new Date(run.at);
        timestamp.dateTime = date.toISOString();
        timestamp.textContent = `${HKT_FMT.format(date)} HKT`;
      }
      item.append(commit, latency, delta, timestamp);
      list.append(item);
    });
    section.append(list);
    return section;
  }

  function openEntryModal(entry) {
    const frag = document.createDocumentFragment();

    const head = elNode("div", "modal-head");
    head.append(makeStackBadge(entry.stack, true));
    const titleWrap = document.createElement("div");
    const h3 = elNode("h3", "", entry.handle);
    h3.id = "modal-title";
    const subText = entry.isRef
      ? `${entry.stack} · Calibration baseline (${entry.date})`
      : `Rank #${entry.rank} · ${entry.stack} · ${entry.device}`;
    titleWrap.append(h3, elNode("div", "modal-sub", subText));
    head.append(titleWrap);
    frag.appendChild(head);

    const kpis = elNode("div", "kpis");
    const addKpi = (label, value, main) => {
      const box = elNode("div", main ? "kpi kpi--main" : "kpi");
      box.append(elNode("span", "", label), elNode("b", "", value));
      kpis.appendChild(box);
    };
    addKpi("Median wall time", `${formatMs(entry.ms)} ms`, true);
    addKpi("vs NumPy", formatSpeedup(entry.ms), false);
    addKpi("vs PyTorch", `${(GPU_REF_MS / entry.ms).toFixed(2)}×`, false);
    addKpi("vs optimized CUDA", `${(OPTIMIZED_REF_MS / entry.ms).toPrecision(3)}×`, false);
    frag.appendChild(kpis);

    if (entry.regimes) frag.append(regimeSection(entry.regimes));
    if (entry.history?.length) frag.append(historySection(entry));

    if (entry.radar) {
      const box = elNode("div", "radar-box");
      box.append(buildRadarSvg(entry.radar));
      frag.appendChild(box);
    }

    const actions = elNode("div", "modal-actions");
    if (entry.isRef) {
      const p = elNode(
        "p",
        "muted",
        "Each trial adds the times for three workloads. The median of three totals sets the score. Reference runs are unranked."
      );
      p.style.margin = "0 0 8px";
      p.style.fontSize = "13.5px";
      frag.appendChild(p);
      const submitA = elNode("a", "btn-dark", "Submit a solution ↗");
      submitA.href = `${REPO_URL}#submit-a-pull-request`;
      submitA.target = "_blank";
      submitA.rel = "noopener noreferrer";
      actions.append(submitA);
    } else {
      const codeA = elNode("a", "btn-dark", "View submission ↗");
      codeA.href = `${REPO_URL}/tree/${entry.sha}/submissions/${encodeURIComponent(entry.handle)}`;
      codeA.target = "_blank";
      codeA.rel = "noopener noreferrer";
      const prA = elNode("a", "btn-line", `PR #${entry.pr} ↗`);
      prA.href = `${REPO_URL}/pull/${entry.pr}`;
      prA.target = "_blank";
      prA.rel = "noopener noreferrer";
      const shaA = elNode("a", "btn-line", `Commit ${entry.sha.slice(0, 7)} ↗`);
      shaA.href = `${REPO_URL}/commit/${entry.sha}`;
      shaA.target = "_blank";
      shaA.rel = "noopener noreferrer";
      actions.append(codeA, prA, shaA);
    }
    frag.appendChild(actions);

    el.modalContent.replaceChildren(frag);
    if (typeof el.modal.showModal === "function") {
      el.modal.showModal();
    }
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function buildSimulation() {
    const N = 24;
    const D = 8;
    const G = 16;
    const STEPS = 20;
    const DT = 0.08;
    const rand = mulberry32(20261217);
    const randn = () => {
      const u1 = Math.max(1e-9, rand());
      const u2 = rand();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };

    const P = Array.from({ length: N }, () => Array.from({ length: D }, () => randn() * 1.1));
    const M = Array.from({ length: D }, () => Array.from({ length: D }, () => randn() * 0.5));

    const PM = P.map((row) =>
      Array.from({ length: D }, (_, b) => row.reduce((acc, v, a) => acc + v * M[a][b], 0))
    );
    const invSqrtD = 1 / Math.sqrt(D);
    const A = Array.from({ length: N }, (_, i) => {
      const scores = P.map((pj) => PM[i].reduce((acc, v, b) => acc + v * pj[b], 0) * invSqrtD);
      const m = Math.max(...scores);
      const exps = scores.map((s) => Math.exp(s - m));
      const sum = exps.reduce((a, b) => a + b, 0);
      return exps.map((e) => e / sum);
    });
    const energy = A.map((weights) => {
      let e = 0;
      for (let d = 0; d < D; d += 1) {
        let ud = 0;
        for (let j = 0; j < N; j += 1) ud += weights[j] * P[j][d];
        e += ud * ud;
      }
      return e;
    });

    const pts = Array.from({ length: N }, (_, i) => {
      const ang = (i / N) * Math.PI * 2 - Math.PI / 2;
      const ring = i % 2 === 0 ? 1.0 : 0.72;
      return {
        id: i,
        nx: 0.5 + 0.37 * ring * Math.cos(ang),
        ny: 0.5 + 0.37 * ring * Math.sin(ang)
      };
    });

    const hotspots = [
      [4, 5],
      [4, 11],
      [10, 4],
      [11, 11],
      [7, 8]
    ];
    const coordsHotspot = Array.from({ length: N }, (_, i) => hotspots[i % hotspots.length]);
    const coordsUniform = Array.from({ length: N }, () => [
      Math.floor(rand() * G),
      Math.floor(rand() * G)
    ]);

    const baseGrid = Array.from({ length: G }, () =>
      Array.from({ length: G }, () => (rand() - 0.5) * 0.9)
    );

    function makeScatter(coords) {
      const grid = baseGrid.map((row) => row.slice());
      const buckets = new Map();
      coords.forEach(([r, c], i) => {
        grid[r][c] += energy[i];
        const key = `${r},${c}`;
        if (!buckets.has(key)) buckets.set(key, []);
        buckets.get(key).push(i);
      });
      return { coords, grid, buckets };
    }

    const scatterHotspot = makeScatter(coordsHotspot);
    const scatterUniform = makeScatter(coordsUniform);

    const initStencil = scatterHotspot.grid.map((row) => row.slice());
    initStencil[0][5] += 4.2;
    initStencil[15][10] += 3.8;
    initStencil[7][0] += 3.4;

    const frames = [initStencil];
    for (let s = 0; s < STEPS; s += 1) {
      const cur = frames[s];
      const next = Array.from({ length: G }, () => new Array(G).fill(0));
      for (let r = 0; r < G; r += 1) {
        const up = (r - 1 + G) % G;
        const dn = (r + 1) % G;
        for (let c = 0; c < G; c += 1) {
          const lt = (c - 1 + G) % G;
          const rt = (c + 1) % G;
          const center = cur[r][c];
          const lap = cur[up][c] + cur[dn][c] + cur[r][lt] + cur[r][rt] - 4 * center;
          next[r][c] = center + DT * (0.2 * lap - 0.1 * Math.tanh(center) + 0.05 * Math.sin(center));
        }
      }
      frames.push(next);
    }

    return {
      N,
      G,
      STEPS,
      A,
      energy,
      pts,
      scatterHotspot,
      scatterUniform,
      frames
    };
  }

  const sim = buildSimulation();
  const viz = {
    stage: "attention",
    activeParticle: 0,
    scatterMode: "hotspot",
    selectedCell: [4, 5],
    stencilStep: 0,
    stencilCell: [0, 5],
    playing: false,
    timer: null
  };

  function mixRgb(a, b, t) {
    const r = Math.round(a[0] + (b[0] - a[0]) * t);
    const g = Math.round(a[1] + (b[1] - a[1]) * t);
    const bl = Math.round(a[2] + (b[2] - a[2]) * t);
    return `rgb(${r},${g},${bl})`;
  }

  function heatColor(val) {
    const t = Math.max(0, Math.min(1, (val + 0.6) / 6.2));
    if (t < 0.35) {
      const u = t / 0.35;
      return mixRgb([248, 247, 244], [212, 229, 246], u);
    }
    if (t < 0.72) {
      const u = (t - 0.35) / 0.37;
      return mixRgb([212, 229, 246], [59, 130, 246], u);
    }
    const u = (t - 0.72) / 0.28;
    return mixRgb([59, 130, 246], [214, 81, 54], u);
  }

  function getGridGeom(w, h) {
    const size = Math.min(w - 72, h - 56);
    const cell = size / sim.G;
    const ox = (w - size) / 2;
    const oy = (h - size) / 2 - 4;
    return { ox, oy, size, cell };
  }

  function drawWorkload() {
    const canvas = el.canvas;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = 640;
    const cssH = 440;
    if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
      canvas.width = cssW * dpr;
      canvas.height = cssH * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    if (viz.stage === "attention") drawAttention(ctx, cssW, cssH);
    else if (viz.stage === "scatter") drawScatter(ctx, cssW, cssH);
    else drawStencil(ctx, cssW, cssH);
  }

  function drawAttention(ctx, w, h) {
    const active = viz.activeParticle;
    const weights = sim.A[active];
    const src = sim.pts[active];
    const sx = src.nx * w;
    const sy = src.ny * h;

    ctx.save();
    ctx.strokeStyle = "#e7e4dd";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 5]);
    ctx.beginPath();
    ctx.ellipse(w * 0.5, h * 0.5, w * 0.37, h * 0.37, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.ellipse(w * 0.5, h * 0.5, w * 0.266, h * 0.266, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    const maxW = Math.max(...weights);
    sim.pts.forEach((pt, j) => {
      const wj = weights[j];
      if (wj < 0.015) return;
      const tx = pt.nx * w;
      const ty = pt.ny * h;
      const norm = wj / maxW;
      ctx.save();
      ctx.strokeStyle =
        norm > 0.65
          ? `rgba(37,99,235,${0.28 + norm * 0.68})`
          : `rgba(115,155,208,${0.16 + norm * 0.55})`;
      ctx.lineWidth = 0.8 + norm * 3.4;
      ctx.beginPath();
      const mx = (sx + tx) / 2 + (w * 0.5 - (sx + tx) / 2) * 0.28;
      const my = (sy + ty) / 2 + (h * 0.5 - (sy + ty) / 2) * 0.28;
      ctx.moveTo(sx, sy);
      ctx.quadraticCurveTo(mx, my, tx, ty);
      ctx.stroke();
      ctx.restore();
    });

    sim.pts.forEach((pt, i) => {
      const px = pt.nx * w;
      const py = pt.ny * h;
      const isSel = i === active;
      const r = isSel ? 12 : 5.5 + Math.min(4.5, sim.energy[i] * 1.4);

      if (isSel) {
        ctx.beginPath();
        ctx.arc(px, py, r + 6, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(37, 99, 235, 0.14)";
        ctx.fill();
      }

      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = isSel ? "#2563eb" : weights[i] / maxW > 0.45 ? "#8fbbe8" : "#ffffff";
      ctx.fill();
      ctx.lineWidth = isSel ? 2 : 1.3;
      ctx.strokeStyle = isSel ? "#1d4ed8" : "#57534e";
      ctx.stroke();

      ctx.fillStyle = isSel ? "#ffffff" : "#57534e";
      ctx.font = `${isSel ? "600 10px" : "500 9px"} "JetBrains Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(i), px, py + 0.5);
    });

    el.attnPid.textContent = `#${active}`;
    el.attnMax.textContent = maxW.toFixed(2);
    el.attnEnergy.textContent = sim.energy[active].toFixed(2);
    const top5 = weights
      .map((val, j) => ({ j, val }))
      .sort((a, b) => b.val - a.val)
      .slice(0, 5);
    const frag = document.createDocumentFragment();
    top5.forEach(({ j, val }) => {
      const row = elNode("div", "mini-bar");
      row.append(elNode("span", "", `p${j}`));
      const track = elNode("span", "mini-bar__track");
      const fill = document.createElement("i");
      fill.style.width = `${((val / maxW) * 100).toFixed(1)}%`;
      track.append(fill);
      row.append(track, elNode("span", "", val.toFixed(2)));
      frag.appendChild(row);
    });
    el.attnBars.replaceChildren(frag);
    el.vizHud.textContent = `A[${active}, ·] = softmax(S[${active}, ·]) · ΣA = 1.00 · E[${active}] = ${sim.energy[active].toFixed(3)}`;
  }

  function drawScatter(ctx, w, h) {
    const data = viz.scatterMode === "hotspot" ? sim.scatterHotspot : sim.scatterUniform;
    const { ox, oy, cell } = getGridGeom(w, h);

    for (let r = 0; r < sim.G; r += 1) {
      for (let c = 0; c < sim.G; c += 1) {
        const key = `${r},${c}`;
        const hits = data.buckets.get(key) || [];
        const x = ox + c * cell;
        const y = oy + r * cell;
        ctx.fillStyle = hits.length > 1 ? "#fdf0e6" : hits.length === 1 ? "#e6f0fb" : "#ffffff";
        ctx.fillRect(x, y, cell, cell);
        ctx.strokeStyle = "#e7e4dd";
        ctx.lineWidth = 1;
        ctx.strokeRect(x, y, cell, cell);
      }
    }

    data.coords.forEach(([r, c], i) => {
      const tx = ox + (c + 0.5) * cell;
      const ty = oy + (r + 0.5) * cell;
      const sx = ox - 28;
      const sy = oy + ((i + 0.5) / sim.N) * (sim.G * cell);
      const hits = data.buckets.get(`${r},${c}`) || [];
      const isCollision = hits.length > 1;
      ctx.save();
      ctx.strokeStyle = isCollision ? "rgba(214,81,54,0.34)" : "rgba(37,99,235,0.28)";
      ctx.lineWidth = isCollision ? 1.3 : 1;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.quadraticCurveTo(ox - 6, (sy + ty) / 2, tx, ty);
      ctx.stroke();
      ctx.fillStyle = isCollision ? "#d65136" : "#2563eb";
      ctx.beginPath();
      ctx.arc(sx, sy, 2.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });

    let maxStack = 1;
    let collisionCount = 0;
    data.buckets.forEach((list, key) => {
      const [r, c] = key.split(",").map(Number);
      const cx = ox + (c + 0.5) * cell;
      const cy = oy + (r + 0.5) * cell;
      if (list.length > maxStack) maxStack = list.length;
      if (list.length > 1) {
        collisionCount += list.length - 1;
        ctx.beginPath();
        ctx.arc(cx, cy, cell * 0.48, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(214, 81, 54, 0.2)";
        ctx.fill();
        ctx.strokeStyle = "#d65136";
        ctx.lineWidth = 1.8;
        ctx.stroke();

        ctx.fillStyle = "#9a2f15";
        ctx.font = '700 10px "JetBrains Mono", monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(`×${list.length}`, cx, cy + 0.5);
      } else {
        ctx.beginPath();
        ctx.arc(cx, cy, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = "#2563eb";
        ctx.fill();
      }
    });

    const [sr, sc] = viz.selectedCell;
    ctx.strokeStyle = "#1c1b19";
    ctx.lineWidth = 2;
    ctx.strokeRect(ox + sc * cell + 1, oy + sr * cell + 1, cell - 2, cell - 2);

    const selHits = data.buckets.get(`${sr},${sc}`) || [];
    const sumE = selHits.reduce((acc, idx) => acc + sim.energy[idx], 0);
    el.scatN.textContent = String(sim.N);
    el.scatMax.textContent = `×${maxStack}`;
    el.scatCol.textContent = String(collisionCount);
    el.scatReadout.textContent =
      selHits.length > 0
        ? `cell (${sr}, ${sc}) · ${selHits.length} writes [${selHits.map((i) => `p${i}`).join(", ")}] · +${sumE.toFixed(2)}`
        : `cell (${sr}, ${sc}) · 0 particles deposited`;
    el.vizHud.textContent =
      viz.scatterMode === "hotspot"
        ? `Hotspot mode · ${collisionCount} duplicate writes need atomicAdd / privatization`
        : `Uniform mode · ${collisionCount} collisions across ${sim.G}×${sim.G} grid`;
  }

  function drawStencil(ctx, w, h) {
    const frame = sim.frames[viz.stencilStep];
    const { ox, oy, cell } = getGridGeom(w, h);

    for (let r = 0; r < sim.G; r += 1) {
      for (let c = 0; c < sim.G; c += 1) {
        ctx.fillStyle = heatColor(frame[r][c]);
        ctx.fillRect(ox + c * cell, oy + r * cell, cell, cell);
        ctx.strokeStyle = "rgba(28,27,25,0.08)";
        ctx.lineWidth = 0.7;
        ctx.strokeRect(ox + c * cell, oy + r * cell, cell, cell);
      }
    }

    const [r, c] = viz.stencilCell;
    const up = (r - 1 + sim.G) % sim.G;
    const dn = (r + 1) % sim.G;
    const lt = (c - 1 + sim.G) % sim.G;
    const rt = (c + 1) % sim.G;
    const neighbors = [
      { nr: up, nc: c, wrapped: r === 0 },
      { nr: dn, nc: c, wrapped: r === sim.G - 1 },
      { nr: r, nc: lt, wrapped: c === 0 },
      { nr: r, nc: rt, wrapped: c === sim.G - 1 }
    ];

    const cx = ox + (c + 0.5) * cell;
    const cy = oy + (r + 0.5) * cell;

    neighbors.forEach(({ nr, nc, wrapped }) => {
      const nx = ox + (nc + 0.5) * cell;
      const ny = oy + (nr + 0.5) * cell;
      ctx.save();
      ctx.strokeStyle = wrapped ? "#d65136" : "#1c1b19";
      ctx.lineWidth = wrapped ? 2 : 1.6;
      if (wrapped) ctx.setLineDash([4, 3]);
      ctx.strokeRect(ox + nc * cell + 1, oy + nr * cell + 1, cell - 2, cell - 2);
      ctx.beginPath();
      if (wrapped) {
        const midX = (cx + nx) / 2 + (nr === r ? 0 : 18);
        const midY = (cy + ny) / 2 + (nc === c ? 0 : 18);
        ctx.moveTo(cx, cy);
        ctx.quadraticCurveTo(midX, midY, nx, ny);
      } else {
        ctx.moveTo(cx, cy);
        ctx.lineTo(nx, ny);
      }
      ctx.stroke();
      ctx.restore();
    });

    ctx.strokeStyle = "#1c1b19";
    ctx.lineWidth = 2.4;
    ctx.strokeRect(ox + c * cell + 1, oy + r * cell + 1, cell - 2, cell - 2);
    ctx.fillStyle = "#1c1b19";
    ctx.beginPath();
    ctx.arc(cx, cy, 3.5, 0, Math.PI * 2);
    ctx.fill();

    const centerVal = frame[r][c];
    const lap = frame[up][c] + frame[dn][c] + frame[r][lt] + frame[r][rt] - 4 * centerVal;
    const hasWrap = neighbors.some((n) => n.wrapped);

    el.stenRc.textContent = `(${r}, ${c})`;
    el.stenLap.textContent = lap.toFixed(2);
    el.stenWrap.textContent = hasWrap ? "Periodic" : "Interior";
    el.stencilT.textContent = String(viz.stencilStep);
    el.stencilRange.value = String(viz.stencilStep);
    el.vizHud.textContent = `t=${viz.stencilStep} · u(${r},${c})=${centerVal.toFixed(2)} · Δ₅u=${lap.toFixed(2)}${hasWrap ? " · wraps across edge" : ""}`;
  }

  function setVizStage(stage) {
    viz.stage = stage;
    stopStencilPlay();
    el.stageBtns.forEach((btn) => {
      btn.setAttribute("aria-selected", String(btn.dataset.stage === stage));
    });
    el.vizPanelAttention.hidden = stage !== "attention";
    el.vizPanelScatter.hidden = stage !== "scatter";
    el.vizPanelStencil.hidden = stage !== "stencil";
    drawWorkload();
  }

  function stopStencilPlay() {
    viz.playing = false;
    if (viz.timer) {
      clearInterval(viz.timer);
      viz.timer = null;
    }
    if (el.stencilPlay) el.stencilPlay.textContent = "Play";
  }

  function toggleStencilPlay() {
    if (viz.playing) {
      stopStencilPlay();
      return;
    }
    viz.playing = true;
    el.stencilPlay.textContent = "Pause";
    viz.timer = setInterval(() => {
      viz.stencilStep = (viz.stencilStep + 1) % (sim.STEPS + 1);
      drawWorkload();
    }, 260);
  }

  function handleCanvasPointer(evt) {
    const rect = el.canvas.getBoundingClientRect();
    const x = ((evt.clientX - rect.left) / rect.width) * 640;
    const y = ((evt.clientY - rect.top) / rect.height) * 440;

    if (viz.stage === "attention") {
      let best = -1;
      let bestDist = 26;
      sim.pts.forEach((pt, i) => {
        const d = Math.hypot(pt.nx * 640 - x, pt.ny * 440 - y);
        if (d < bestDist) {
          bestDist = d;
          best = i;
        }
      });
      if (best !== -1 && best !== viz.activeParticle) {
        viz.activeParticle = best;
        drawWorkload();
      }
    } else {
      const { ox, oy, cell } = getGridGeom(640, 440);
      const c = Math.floor((x - ox) / cell);
      const r = Math.floor((y - oy) / cell);
      if (r >= 0 && r < sim.G && c >= 0 && c < sim.G) {
        if (viz.stage === "scatter") {
          if (viz.selectedCell[0] !== r || viz.selectedCell[1] !== c) {
            viz.selectedCell = [r, c];
            drawWorkload();
          }
        } else if (viz.stencilCell[0] !== r || viz.stencilCell[1] !== c) {
          viz.stencilCell = [r, c];
          drawWorkload();
        }
      }
    }
  }

  function initScrollSpy() {
    const navLinks = Array.from(document.querySelectorAll("[data-nav]"));
    const sections = navLinks.map((a) => document.getElementById(a.dataset.nav)).filter(Boolean);
    if (!("IntersectionObserver" in window)) return;
    const obs = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (!visible.length) return;
        const id = visible[0].target.id;
        navLinks.forEach((a) => {
          if (a.dataset.nav === id) a.setAttribute("aria-current", "page");
          else a.removeAttribute("aria-current");
        });
      },
      { rootMargin: "-20% 0px -55% 0px", threshold: [0.1, 0.4] }
    );
    sections.forEach((s) => obs.observe(s));
  }

  function cacheDom() {
    el.statEntries = $("stat-entries");
    el.statEntriesLabel = $("stat-entries-label");
    el.statBest = $("stat-best");
    el.statBestLabel = $("stat-best-label");
    el.statSpeedup = $("stat-speedup");
    el.statCountdown = $("stat-countdown");
    el.statCountdownLabel = $("stat-countdown-label");
    el.leadersEyebrow = $("leaders-eyebrow");
    el.heroLeaders = $("hero-leaders");

    el.termTabs = Array.from(document.querySelectorAll(".term-tab"));
    el.termBody = $("term-body");
    el.termCopy = $("term-copy");

    el.viewBtns = Array.from(document.querySelectorAll("[data-view]"));
    el.deviceBtns = Array.from(document.querySelectorAll("[data-device]"));
    el.scaleBtns = Array.from(document.querySelectorAll("[data-scale]"));
    el.handleFilter = $("handle-filter");
    el.stackFilter = $("stack-filter");
    el.showBaselines = $("show-baselines");
    el.resetFilters = $("reset-filters");
    el.clearNoMatch = $("clear-nomatch");

    el.boardChip = $("board-chip");
    el.updatedStatus = $("updated-status");
    el.ledgerStatus = $("ledger-status");
    el.ledgerError = $("ledger-error");
    el.tableView = $("table-view");
    el.barsView = $("bars-view");
    el.barsScaleChip = $("bars-scale-chip");
    el.barsList = $("bars-list");
    el.tbody = $("leaderboard-body");
    el.emptyFilter = $("empty-filter");
    el.gpuTrackBars = $("gpu-track-bars");
    el.gpuTrackCount = $("gpu-track-count");
    el.cpuTrackBars = $("cpu-track-bars");
    el.cpuTrackCount = $("cpu-track-count");

    el.stageBtns = Array.from(document.querySelectorAll("[data-stage]"));
    el.canvas = $("workload-canvas");
    el.vizHud = $("viz-hud");
    el.vizPanelAttention = $("viz-panel-attention");
    el.vizPanelScatter = $("viz-panel-scatter");
    el.vizPanelStencil = $("viz-panel-stencil");
    el.attnPid = $("attn-pid");
    el.attnMax = $("attn-max");
    el.attnEnergy = $("attn-energy");
    el.attnBars = $("attn-bars");
    el.scatterBtns = Array.from(document.querySelectorAll("[data-scatter]"));
    el.scatN = $("scat-n");
    el.scatMax = $("scat-max");
    el.scatCol = $("scat-col");
    el.scatReadout = $("scat-readout");
    el.stencilPlay = $("stencil-play");
    el.stencilStep = $("stencil-step");
    el.stencilReset = $("stencil-reset");
    el.stencilRange = $("stencil-range");
    el.stencilT = $("stencil-t");
    el.stenRc = $("sten-rc");
    el.stenLap = $("sten-lap");
    el.stenWrap = $("sten-wrap");

    el.hktNow = $("hkt-now");
    el.modal = $("entry-modal");
    el.modalContent = $("modal-content");
  }

  function bindEvents() {
    el.termTabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.termTab = btn.dataset.term;
        renderTerminal();
      });
    });
    el.termCopy.addEventListener("click", copyTerminalCommands);

    el.viewBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.view = btn.dataset.view;
        el.viewBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        renderBoard();
      });
    });

    el.deviceBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.device = btn.dataset.device;
        el.deviceBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        renderBoard();
      });
    });

    el.scaleBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.scale = btn.dataset.scale;
        el.scaleBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        renderBoard();
      });
    });

    document.querySelectorAll("[data-jump-device]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.device = btn.dataset.jumpDevice;
        el.deviceBtns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.device === state.device)));
        renderBoard();
        $("leaderboard").scrollIntoView({ behavior: "smooth" });
      });
    });

    el.handleFilter.addEventListener("input", () => {
      state.query = el.handleFilter.value.trim().toLowerCase();
      renderBoard();
    });

    el.stackFilter.addEventListener("change", () => {
      state.stack = el.stackFilter.value;
      renderBoard();
    });

    el.showBaselines.addEventListener("change", () => {
      state.showBaselines = el.showBaselines.checked;
      renderBoard();
    });

    const doReset = () => {
      state.device = "all";
      state.stack = "all";
      state.query = "";
      state.showBaselines = true;
      el.handleFilter.value = "";
      el.stackFilter.value = "all";
      el.showBaselines.checked = true;
      el.deviceBtns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.device === "all")));
      renderBoard();
    };
    el.resetFilters.addEventListener("click", doReset);
    el.clearNoMatch.addEventListener("click", doReset);

    el.stageBtns.forEach((btn) => {
      btn.addEventListener("click", () => setVizStage(btn.dataset.stage));
    });

    el.scatterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        viz.scatterMode = btn.dataset.scatter;
        el.scatterBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        drawWorkload();
      });
    });

    el.stencilPlay.addEventListener("click", toggleStencilPlay);
    el.stencilStep.addEventListener("click", () => {
      stopStencilPlay();
      viz.stencilStep = (viz.stencilStep + 1) % (sim.STEPS + 1);
      drawWorkload();
    });
    el.stencilReset.addEventListener("click", () => {
      stopStencilPlay();
      viz.stencilStep = 0;
      drawWorkload();
    });
    el.stencilRange.addEventListener("input", () => {
      stopStencilPlay();
      viz.stencilStep = Number(el.stencilRange.value);
      drawWorkload();
    });

    el.canvas.addEventListener("mousemove", handleCanvasPointer);
    el.canvas.addEventListener("click", handleCanvasPointer);

    el.modal.addEventListener("click", (evt) => {
      if (evt.target === el.modal) el.modal.close();
    });
  }

  async function loadLeaderboard() {
    try {
      const res = await fetch(new URL("leaderboard.json", window.location.href), { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const norm = normalizePayload(data);
      state.entries = norm.entries;
      state.updated = norm.updated;
      state.loadError = false;
    } catch (err) {
      state.loadError = true;
      console.error("Failed to load leaderboard.json:", err);
    }
    el.ledgerError.hidden = !state.loadError;
    populateStacks();
    renderHero();
    renderBoard();
  }

  function init() {
    cacheDom();
    bindEvents();
    renderTerminal();
    updateCountdownAndSchedule();
    populateStacks();
    renderHero();
    renderBoard();
    drawWorkload();
    initScrollSpy();
    loadLeaderboard();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
