(() => {
  "use strict";

  const C = {
    bg: "#070b16",
    panel: "#111a2e",
    panel2: "#16213a",
    grid: "rgba(148,163,184,0.12)",
    axis: "rgba(148,163,184,0.38)",
    ink: "#e5ecf7",
    muted: "#93a4be",
    dim: "#52627a",
    cyan: "#38bdf8",
    amber: "#f59e0b",
    violet: "#a78bfa",
    emerald: "#34d399",
    coral: "#fb7185",
    white: "#f8fafc"
  };

  const FONT_MONO = '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  const FONT_SANS = '"Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';
  const FONT_SERIF = '"Newsreader", "Iowan Old Style", Georgia, serif';

  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const byId = id => document.getElementById(id);

  function fmtMs(val) {
    if (val >= 1000) return val.toLocaleString("en-US", { maximumFractionDigits: 1 }) + " ms";
    if (val >= 100) return val.toFixed(1) + " ms";
    if (val >= 10) return val.toFixed(2) + " ms";
    return val.toFixed(2) + " ms";
  }

  function readoutBox(label, value, tone = "") {
    return `<div class="readout-box"><div class="readout-label">${label}</div><div class="readout-value ${tone}">${value}</div></div>`;
  }

  function makeSeg(containerId, labels, initial, onSelect) {
    const el = byId(containerId);
    if (!el) return () => {};
    el.innerHTML = "";
    const buttons = labels.map((label, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = label;
      btn.setAttribute("aria-pressed", String(idx === initial));
      btn.addEventListener("click", () => select(idx));
      el.appendChild(btn);
      return btn;
    });
    function select(idx) {
      buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(i === idx)));
      onSelect(idx);
    }
    onSelect(initial);
    return select;
  }

  function bindCanvas(canvas, heightFn, drawFn) {
    let lastW = 0;
    let lastH = 0;
    const render = () => {
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(240, Math.round(rect.width || canvas.parentElement?.clientWidth || 600));
      const h = Math.round(heightFn(w));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
        canvas.style.height = h + "px";
      }
      lastW = w;
      lastH = h;
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      drawFn(ctx, w, h);
    };
    const ro = new ResizeObserver(() => render());
    ro.observe(canvas);
    render();
    return () => {
      if (lastW === 0) render();
      else {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, lastW, lastH);
        drawFn(ctx, lastW, lastH);
      }
    };
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  function drawArrow(ctx, x1, y1, x2, y2, color, width = 1.6, head = 6) {
    const ang = Math.atan2(y2 - y1, x2 - x1);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(ang - 0.45), y2 - head * Math.sin(ang - 0.45));
    ctx.lineTo(x2 - head * Math.cos(ang + 0.45), y2 - head * Math.sin(ang + 0.45));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function initProgressAndNav() {
    const bar = byId("read-progress");
    const links = Array.from(document.querySelectorAll("#chapter-nav a"));
    const sections = links.map(a => byId(a.hash.slice(1))).filter(Boolean);
    function update() {
      const scrollTop = window.scrollY || document.documentElement.scrollTop;
      const docH = document.documentElement.scrollHeight - window.innerHeight;
      if (bar) bar.style.width = (docH > 0 ? Math.min(100, (scrollTop / docH) * 100) : 0) + "%";
      let active = links[0];
      for (let i = 0; i < sections.length; i++) {
        if (sections[i].getBoundingClientRect().top <= 160) active = links[i];
      }
      links.forEach(a => a.setAttribute("aria-current", a === active ? "location" : "false"));
    }
    window.addEventListener("scroll", update, { passive: true });
    update();
  }

  function initHardwareTiers() {
    const host = byId("hardware-tiers");
    if (!host) return;
    host.innerHTML = HARDWARE_TIERS.map(t => `
      <div class="tier-row" title="${t.note}">
        <div class="tier-name">${t.label}</div>
        <div class="tier-bar-wrap"><div class="tier-bar" style="width:${Math.max(2, t.ratio * 100)}%;background:${t.color}"></div></div>
        <div class="tier-val">${t.value}</div>
      </div>
    `).join("");
  }

  /* ================= HERO: 3-STAGE LIVE PHYSICS ================= */
  function initHero() {
    const canvas = byId("hero-canvas");
    const slider = byId("hero-step");
    const out = byId("hero-step-out");
    const label = byId("hero-step-label");
    const tag = byId("hero-tag");
    const playBtn = byId("hero-play");

    const N = 26;
    const MAX_STEPS = 160;
    const dt = 0.08;
    const hotspots = [
      { r: 6, c: 7, amp: 2.3 },
      { r: 19, c: 18, amp: 2.0 },
      { r: 13, c: 13, amp: 2.6 },
      { r: 5, c: 20, amp: 1.5 },
      { r: 21, c: 6, amp: 1.7 }
    ];

    const frames = [];
    let cur = new Float32Array(N * N);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        let v = 0.14 * Math.sin(r * 0.48) * Math.cos(c * 0.48);
        for (const h of hotspots) {
          let dr = Math.abs(r - h.r); dr = Math.min(dr, N - dr);
          let dc = Math.abs(c - h.c); dc = Math.min(dc, N - dc);
          v += h.amp * Math.exp(-(dr * dr + dc * dc) / 4.2);
        }
        cur[r * N + c] = v;
      }
    }
    frames.push(Float32Array.from(cur));
    for (let s = 1; s <= MAX_STEPS; s++) {
      const nxt = new Float32Array(N * N);
      for (let r = 0; r < N; r++) {
        const ru = (r + N - 1) % N;
        const rd = (r + 1) % N;
        for (let c = 0; c < N; c++) {
          const cl = (c + N - 1) % N;
          const cr = (c + 1) % N;
          const u = cur[r * N + c];
          const lap = cur[ru * N + c] + cur[rd * N + c] + cur[r * N + cl] + cur[r * N + cr] - 4 * u;
          nxt[r * N + c] = u + dt * (0.2 * lap - 0.1 * Math.tanh(u) + 0.05 * Math.sin(u));
        }
      }
      cur = nxt;
      frames.push(Float32Array.from(cur));
    }

    const particles = Array.from({ length: 18 }, (_, i) => {
      const ang = (i / 18) * Math.PI * 2;
      const rad = 0.28 + 0.12 * Math.sin(i * 2.1);
      return {
        x: 0.5 + rad * Math.cos(ang),
        y: 0.5 + rad * Math.sin(ang) * 0.85,
        target: hotspots[i % hotspots.length],
        score: i === 0 ? 1.0 : (i === 5 || i === 12 ? 0.86 : 0.18 + 0.25 * Math.abs(Math.sin(i * 1.7)))
      };
    });

    let mode = 2; // 0 Attention, 1 Scatter, 2 Diffusion
    let step = 32;
    let playing = !reducedMotion;

    const proj = (r, c, hVal, w, h) => {
      const cx = w * 0.5;
      const cy = h * 0.54;
      const span = Math.min(w * 0.78, h * 1.18);
      const u = c / (N - 1) - 0.5;
      const v = r / (N - 1) - 0.5;
      const x = cx + (u - v) * span * 0.52;
      const y = cy + (u + v) * span * 0.25 - hVal * Math.min(68, h * 0.24);
      return [x, y];
    };

    const draw = (ctx, w, h) => {
      const compact = w < 420;
      if (mode === 0) {
        const focus = Math.floor((step / MAX_STEPS) * particles.length) % particles.length;
        const pts = particles.map((p, i) => {
          const drift = 0.015 * Math.sin(step * 0.05 + i);
          return [
            (p.x + drift) * w,
            (p.y + 0.02 * Math.cos(step * 0.04 + i)) * h
          ];
        });
        const [fx, fy] = pts[focus];
        ctx.save();
        // Attention edges from focused query particle
        for (let i = 0; i < particles.length; i++) {
          if (i === focus) continue;
          const isPeak = i === (focus + 3) % particles.length || i === (focus + 11) % particles.length;
          const wt = isPeak ? 0.92 : 0.12 + 0.18 * ((i * 7 + focus) % 5) / 4;
          const [tx, ty] = pts[i];
          const mx = (fx + tx) * 0.5;
          const my = (fy + ty) * 0.5 - (isPeak ? 34 : 14);
          ctx.beginPath();
          ctx.moveTo(fx, fy);
          ctx.quadraticCurveTo(mx, my, tx, ty);
          ctx.strokeStyle = isPeak ? "rgba(245,158,11,0.92)" : `rgba(56,189,248,${0.12 + wt * 0.45})`;
          ctx.lineWidth = isPeak ? 2.6 : 0.9 + wt * 1.4;
          ctx.stroke();
        }
        // Particle nodes
        pts.forEach(([x, y], i) => {
          const isFocus = i === focus;
          const isPeak = i === (focus + 3) % particles.length || i === (focus + 11) % particles.length;
          ctx.beginPath();
          ctx.arc(x, y, isFocus ? 9 : isPeak ? 6.5 : 4.2, 0, Math.PI * 2);
          ctx.fillStyle = isFocus ? C.violet : isPeak ? C.amber : C.cyan;
          ctx.fill();
          if (isFocus || isPeak) {
            ctx.beginPath();
            ctx.arc(x, y, isFocus ? 15 : 11, 0, Math.PI * 2);
            ctx.strokeStyle = isFocus ? "rgba(167,139,250,0.45)" : "rgba(245,158,11,0.45)";
            ctx.lineWidth = 1.4;
            ctx.stroke();
          }
        });
        ctx.font = `500 ${compact ? 11 : 12}px ${FONT_MONO}`;
        ctx.fillStyle = C.ink;
        ctx.fillText(`Query P[${focus}] · Top keys`, 16, 24);
        ctx.fillStyle = C.amber;
        ctx.fillText("peak → FP64 refine", 16, 42);
        ctx.fillStyle = C.cyan;
        ctx.fillText("tail → Tensor Core", 16, 58);
        ctx.restore();
        return;
      }

      if (mode === 1) {
        // Draw base grid wireframe
        ctx.strokeStyle = "rgba(56,189,248,0.16)";
        ctx.lineWidth = 0.8;
        for (let r = 0; r < N; r += 2) {
          ctx.beginPath();
          for (let c = 0; c < N; c++) {
            const [x, y] = proj(r, c, 0, w, h);
            if (c === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
          ctx.stroke();
        }
        for (let c = 0; c < N; c += 2) {
          ctx.beginPath();
          for (let r = 0; r < N; r++) {
            const [x, y] = proj(r, c, 0, w, h);
            if (r === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
          ctx.stroke();
        }
        const phase = (step % 80) / 80;
        // Energy pillars at hotspot cells
        hotspots.forEach((hs, idx) => {
          const [gx, gy] = proj(hs.r, hs.c, 0, w, h);
          const height = (28 + idx * 9) * (0.45 + 0.55 * Math.sin(phase * Math.PI * 2 + idx) * 0.5 + 0.28);
          const grad = ctx.createLinearGradient(gx, gy, gx, gy - height);
          grad.addColorStop(0, "rgba(251,113,133,0.95)");
          grad.addColorStop(1, "rgba(245,158,11,0.18)");
          ctx.strokeStyle = grad;
          ctx.lineWidth = 5;
          ctx.beginPath();
          ctx.moveTo(gx, gy);
          ctx.lineTo(gx, gy - height);
          ctx.stroke();
          ctx.beginPath();
          ctx.ellipse(gx, gy, 11, 5, 0, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(251,113,133,0.28)";
          ctx.fill();
          ctx.strokeStyle = C.coral;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        });
        // Arcing particle deposits
        particles.forEach((p, i) => {
          const t = (phase + i / particles.length) % 1;
          const sx = w * (0.12 + 0.76 * (i / (particles.length - 1)));
          const sy = 38 + 14 * Math.sin(i * 1.9);
          const [ex, ey] = proj(p.target.r, p.target.c, 0, w, h);
          const cx = (sx + ex) * 0.5;
          const cy = Math.min(sy, ey) - 24;
          const mt = 1 - t;
          const px = mt * mt * sx + 2 * mt * t * cx + t * t * ex;
          const py = mt * mt * sy + 2 * mt * t * cy + t * t * ey;
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.quadraticCurveTo(cx, cy, ex, ey);
          ctx.strokeStyle = "rgba(251,113,133,0.14)";
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(px, py, 3.2, 0, Math.PI * 2);
          ctx.fillStyle = C.amber;
          ctx.fill();
        });
        ctx.font = `500 ${compact ? 11 : 12}px ${FONT_MONO}`;
        ctx.fillStyle = C.ink;
        ctx.fillText("Hotspot collision wells", 16, 24);
        ctx.fillStyle = C.coral;
        ctx.fillText("atomicAdd(double*) serialized on L2", 16, 42);
        return;
      }

      // Mode 2: Real periodic 5-point reaction-diffusion wireframe
      const field = frames[Math.max(0, Math.min(MAX_STEPS, Math.round(step)))];
      let maxVal = 0.01;
      for (let i = 0; i < field.length; i++) if (Math.abs(field[i]) > maxVal) maxVal = Math.abs(field[i]);
      const norm = v => v / Math.max(1.2, maxVal * 0.9);
      const valColor = v => {
        const t = Math.max(0, Math.min(1, v / 1.9));
        if (t > 0.6) return `rgba(245,158,11,${0.32 + t * 0.65})`;
        if (t > 0.28) return `rgba(167,139,250,${0.25 + t * 0.65})`;
        return `rgba(56,189,248,${0.22 + t * 0.7})`;
      };

      ctx.lineWidth = compact ? 0.9 : 1.15;
      for (let r = 0; r < N; r++) {
        ctx.beginPath();
        let avg = 0;
        for (let c = 0; c < N; c++) {
          const fv = field[r * N + c];
          avg += fv;
          const [x, y] = proj(r, c, norm(fv), w, h);
          if (c === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = valColor(avg / N + 0.32);
        ctx.stroke();
      }
      for (let c = 0; c < N; c++) {
        ctx.beginPath();
        let peak = 0;
        for (let r = 0; r < N; r++) {
          const fv = field[r * N + c];
          if (fv > peak) peak = fv;
          const [x, y] = proj(r, c, norm(fv), w, h);
          if (r === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = valColor(peak * 0.55);
        ctx.stroke();
      }
      ctx.font = `500 ${compact ? 11 : 12}px ${FONT_MONO}`;
      ctx.fillStyle = C.ink;
      ctx.fillText(`t = ${Math.round(step)} / ${MAX_STEPS}`, 16, 24);
      ctx.fillStyle = C.muted;
      ctx.fillText(`max |u| = ${maxVal.toFixed(2)}`, 16, 42);
    };

    const redraw = bindCanvas(canvas, w => Math.min(340, Math.max(250, Math.round(w * 0.62))), draw);

    const modeMeta = [
      ["1. Attention", "Particle pair coupling", "Query index"],
      ["2. Scatter", "Hotspot collision wells", "Deposit wave"],
      ["3. Diffusion", "Periodic Diffusion", "Stencil step"]
    ];
    makeSeg("hero-modes", modeMeta.map(m => m[0]), 2, idx => {
      mode = idx;
      tag.textContent = modeMeta[idx][1];
      label.textContent = modeMeta[idx][2];
      redraw();
    });

    function syncPlayBtn() {
      playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play";
    }
    syncPlayBtn();

    playBtn.addEventListener("click", () => {
      playing = !playing;
      syncPlayBtn();
    });
    slider.addEventListener("input", () => {
      step = Number(slider.value);
      out.textContent = String(Math.round(step));
      redraw();
    });

    let lastTs = performance.now();
    function tick(ts) {
      const dtSec = Math.min(0.1, (ts - lastTs) / 1000);
      lastTs = ts;
      if (playing) {
        step = (step + dtSec * 16) % (MAX_STEPS + 1);
        slider.value = String(Math.round(step));
        out.textContent = String(Math.round(step));
        redraw();
      }
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  /* ================= FIG 01: V100 ARCHITECTURE BOTTLENECKS ================= */
  function initWalls() {
    const canvas = byId("walls-canvas");
    const readout = byId("wall-readout");
    const note = byId("wall-note");
    let activeIdx = 0;
    let animPhase = 0;

    const nodes = [
      { id: "cpu", label: "Host CPU", sub: "4 vCPU · RAM", color: C.muted },
      { id: "pcie", label: "PCIe ×16", sub: "~12 GB/s", color: C.coral },
      { id: "hbm", label: "HBM2 VRAM", sub: "900 GB/s", color: C.amber },
      { id: "sram", label: "SMEM / Regs", sub: "14+ TB/s", color: C.cyan },
      { id: "compute", label: "ALU / TC / SFU", sub: "7T · 112T", color: C.emerald }
    ];

    const draw = (ctx, w, h) => {
      const stage = NAIVE_WALLS[activeIdx];
      const compact = w < 560;
      const padX = compact ? 16 : 30;
      const gap = compact ? 10 : 22;
      const boxW = compact ? (w - padX * 2) : (w - padX * 2 - gap * 4) / 5;
      const boxH = compact ? 38 : 92;

      const rects = nodes.map((nd, i) => {
        if (compact) {
          return { x: padX, y: 20 + i * (boxH + 18), w: boxW, h: boxH, nd };
        }
        return { x: padX + i * (boxW + gap), y: h * 0.5 - boxH / 2 - 6, w: boxW, h: boxH, nd };
      });

      const hotMap = {
        pcie: 1,
        hbm: 2,
        l2: 2,
        sfu: 4
      };
      const hotNode = hotMap[stage.hotspotPipe] ?? 2;

      // Connectors + animated packets
      for (let i = 0; i < rects.length - 1; i++) {
        const a = rects[i];
        const b = rects[i + 1];
        const isChoked =
          (stage.hotspotPipe === "pcie" && i === 0) ||
          (stage.hotspotPipe === "pcie" && i === 1) ||
          (stage.hotspotPipe === "hbm" && i === 2) ||
          (stage.hotspotPipe === "l2" && i === 2) ||
          (stage.hotspotPipe === "sfu" && i === 3);

        const col = isChoked ? C.coral : "rgba(56,189,248,0.45)";
        if (compact) {
          const x = a.x + a.w / 2;
          drawArrow(ctx, x, a.y + a.h, x, b.y, col, isChoked ? 2.5 : 1.5, 5);
          const py = a.y + a.h + ((animPhase + i * 0.25) % 1) * (b.y - (a.y + a.h));
          ctx.beginPath();
          ctx.arc(x, py, isChoked ? 4 : 2.8, 0, Math.PI * 2);
          ctx.fillStyle = isChoked ? C.coral : C.cyan;
          ctx.fill();
        } else {
          const y = a.y + a.h / 2;
          drawArrow(ctx, a.x + a.w, y, b.x, y, col, isChoked ? 3 : 1.6, 6);
          const px = a.x + a.w + ((animPhase * (isChoked ? 0.55 : 1.1) + i * 0.21) % 1) * (b.x - (a.x + a.w));
          ctx.beginPath();
          ctx.arc(px, y, isChoked ? 4.5 : 3, 0, Math.PI * 2);
          ctx.fillStyle = isChoked ? C.coral : C.cyan;
          ctx.fill();
          if (isChoked) {
            ctx.beginPath();
            ctx.arc(px - 8, y, 3.2, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(251,113,133,0.45)";
            ctx.fill();
          }
        }
      }

      // Draw hardware boxes
      rects.forEach((r, i) => {
        const isHot = i === hotNode;
        ctx.save();
        if (isHot) {
          ctx.shadowColor = stage.color;
          ctx.shadowBlur = 14 + 5 * Math.sin(animPhase * Math.PI * 2);
        }
        roundRectPath(ctx, r.x, r.y, r.w, r.h, 8);
        ctx.fillStyle = isHot ? "rgba(38,24,42,0.96)" : C.panel2;
        ctx.fill();
        ctx.lineWidth = isHot ? 2.2 : 1.2;
        ctx.strokeStyle = isHot ? stage.color : "rgba(148,163,184,0.28)";
        ctx.stroke();
        ctx.restore();

        ctx.textAlign = "center";
        if (compact) {
          ctx.font = `600 12.5px ${FONT_SANS}`;
          ctx.fillStyle = isHot ? C.white : C.ink;
          ctx.fillText(`${r.nd.label}  ·  ${r.nd.sub}`, r.x + r.w / 2, r.y + r.h / 2 + 4);
        } else {
          ctx.font = `600 13px ${FONT_SANS}`;
          ctx.fillStyle = isHot ? C.white : C.ink;
          ctx.fillText(r.nd.label, r.x + r.w / 2, r.y + 34);
          ctx.font = `500 11.5px ${FONT_MONO}`;
          ctx.fillStyle = isHot ? stage.color : C.muted;
          ctx.fillText(r.nd.sub, r.x + r.w / 2, r.y + 58);
          if (isHot) {
            ctx.font = `600 10.5px ${FONT_MONO}`;
            ctx.fillStyle = C.coral;
            ctx.fillText("▲ BOTTLENECK", r.x + r.w / 2, r.y + r.h + 18);
          }
        }
      });

      ctx.textAlign = "left";
      ctx.font = `500 ${compact ? 11 : 12}px ${FONT_MONO}`;
      ctx.fillStyle = stage.color;
      const caption = stage.hotspotPipe === "l2"
        ? "L2 atomic queue serializes 8,192 updates onto 6 lines"
        : stage.equation;
      if (!compact) {
        ctx.textAlign = "center";
        ctx.fillText(caption, w / 2, 26);
      }
      ctx.textAlign = "left";
    };

    const redraw = bindCanvas(canvas, w => (w < 560 ? 290 : 210), draw);

    makeSeg("wall-choices", NAIVE_WALLS.map(s => s.name), 0, idx => {
      activeIdx = idx;
      const st = NAIVE_WALLS[idx];
      readout.innerHTML =
        readoutBox("Primary wall", st.bottleneck, st.hotspotPipe === "pcie" || st.hotspotPipe === "l2" ? "coral" : st.hotspotPipe === "hbm" ? "amber" : "cyan") +
        readoutBox("Data movement", st.traffic, "white") +
        readoutBox("Arithmetic intensity", st.intensity, "violet");
      note.innerHTML = `<strong>Why it stalls:</strong> ${st.why} <br><strong>Decomposition:</strong> ${st.decomp}`;
      redraw();
    });

    if (!reducedMotion) {
      let last = performance.now();
      const loop = ts => {
        const dt = Math.min(0.1, (ts - last) / 1000);
        last = ts;
        animPhase = (animPhase + dt * 0.65) % 1;
        if (canvas.getBoundingClientRect().bottom > 0 && canvas.getBoundingClientRect().top < window.innerHeight) {
          redraw();
        }
        requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);
    }
  }

  /* ================= FIG 02: 4-STEP ATTENTION DECOMPOSITION ================= */
  function initAttention() {
    const canvas = byId("attn-canvas");
    const titleEl = byId("attn-title");
    const subEl = byId("attn-sub");
    const idxEl = byId("attn-idx");
    const prevBtn = byId("attn-prev");
    const nextBtn = byId("attn-next");
    const slidersBox = byId("attn-sliders");
    const deltaSlider = byId("delta-slider");
    const gapSlider = byId("gap-slider");
    const deltaOut = byId("delta-out");
    const gapOut = byId("gap-out");
    const readout = byId("attn-readout");

    const steps = [
      {
        label: "1. Naive",
        title: "Step 1 — Materializing S floods HBM2",
        sub: "Writing an N × N score matrix and weight matrix moves 1.6 GiB of off-chip memory just to reduce each row to one scalar."
      },
      {
        label: "2. Tiled Flash",
        title: "Step 2 — Online softmax with K ≡ V ≡ P",
        sub: "Because K and V are the same matrix P, each 128-row tile loads once into SRAM and computes both QPᵀ and AP while keeping only (m, ℓ, U) in registers."
      },
      {
        label: "3. Split-FP16",
        title: "Step 3 — Recover ~21 bits from 10-bit Tensor Cores",
        sub: "Splitting Q and P into hi + lo FP16 slices lets three Volta m8n8k4 Tensor Core products approximate FP32/FP64 at a fraction of the cost."
      },
      {
        label: "4. Tail + Peak",
        title: "Step 4 — Tensor Core tail, exact FP64 peak",
        sub: "Drag Δ and the Top-2 gap. Pure FP16 loses accuracy on near-ties; refining just the few peak entries above m − Δ restores full precision."
      }
    ];

    let curStep = 0;

    function quant10(x, refScale) {
      // Simulate 10-bit mantissa quantization relative to refScale
      const step = Math.max(1e-6, Math.abs(refScale) / 1024);
      return Math.round(x / step) * step;
    }

    function computeSim(delta, gap) {
      const M = 40;
      const scores = [];
      const vals = [];
      scores.push(10.0);
      scores.push(10.0 - gap);
      for (let i = 2; i < M; i++) {
        const drop = gap + 0.38 + (i - 2) * 0.24 + 0.14 * Math.sin(i * 1.9);
        scores.push(10.0 - drop);
      }
      scores.sort((a, b) => b - a);
      for (let i = 0; i < M; i++) {
        vals.push(0.45 + 1.15 * (0.5 + 0.5 * Math.sin(i * 2.3 + 0.4)));
      }
      const maxS = scores[0];
      const thresh = maxS - delta;
      // Exact softmax
      let exSum = 0;
      const wEx = scores.map(s => { const e = Math.exp(s - maxS); exSum += e; return e; });
      let eEx = 0;
      for (let i = 0; i < M; i++) { wEx[i] /= exSum; eEx += wEx[i] * vals[i]; }
      // Pure FP16 simulated (coarse score quantization with ~1e-2 scale jitter on S ~ 10)
      const sQ = scores.map(s => quant10(s, 32.0));
      const maxQ = Math.max(...sQ);
      let qSum = 0;
      const wQ = sQ.map(s => { const e = Math.exp(s - maxQ); qSum += e; return e; });
      let eQ = 0;
      for (let i = 0; i < M; i++) { wQ[i] /= qSum; eQ += wQ[i] * vals[i]; }
      // Hybrid: exact for s >= thresh, FP16 quantized for tail
      let hSum = 0;
      const refined = scores.map(s => s >= thresh);
      const wH = scores.map((s, i) => {
        const sv = refined[i] ? s : sQ[i];
        const e = Math.exp(sv - maxS);
        hSum += e;
        return e;
      });
      let eH = 0;
      for (let i = 0; i < M; i++) { wH[i] /= hSum; eH += wH[i] * vals[i]; }

      const refCount = refined.filter(Boolean).length;
      const errFP16 = Math.abs(eQ - eEx) / Math.max(1e-12, Math.abs(eEx));
      const errHyb = Math.abs(eH - eEx) / Math.max(1e-12, Math.abs(eEx));
      return { scores, wEx, refined, thresh, maxS, refCount, total: M, errFP16, errHyb };
    }

    const draw = (ctx, w, h) => {
      const compact = w < 520;
      if (curStep === 0) {
        const cx = w / 2;
        const matSize = Math.min(compact ? 115 : 165, h * 0.62);
        const y0 = h * 0.52 - matSize / 2;
        // Q & P^T
        roundRectPath(ctx, cx - matSize * 1.48, y0 + 26, compact ? 38 : 54, matSize - 52, 6);
        ctx.fillStyle = "rgba(56,189,248,0.22)"; ctx.fill();
        ctx.strokeStyle = C.cyan; ctx.lineWidth = 1.6; ctx.stroke();
        ctx.fillStyle = C.cyan; ctx.font = `600 12px ${FONT_MONO}`; ctx.textAlign = "center";
        ctx.fillText("Q", cx - matSize * 1.48 + (compact ? 19 : 27), y0 + matSize / 2 + 4);

        // Giant S & A matrix
        roundRectPath(ctx, cx - matSize / 2 - 14, y0, matSize, matSize, 8);
        ctx.fillStyle = "rgba(245,158,11,0.18)"; ctx.fill();
        ctx.strokeStyle = C.amber; ctx.lineWidth = 2.2; ctx.stroke();
        // Faint internal grid
        ctx.strokeStyle = "rgba(245,158,11,0.2)"; ctx.lineWidth = 0.8;
        for (let i = 1; i < 6; i++) {
          const gx = cx - matSize / 2 - 14 + (matSize * i) / 6;
          const gy = y0 + (matSize * i) / 6;
          ctx.beginPath(); ctx.moveTo(gx, y0); ctx.lineTo(gx, y0 + matSize); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(cx - matSize / 2 - 14, gy); ctx.lineTo(cx + matSize / 2 - 14, gy); ctx.stroke();
        }
        ctx.fillStyle = C.amber; ctx.font = `700 ${compact ? 14 : 18}px ${FONT_SERIF}`;
        ctx.fillText("N × N Matrix", cx - 14, y0 + matSize / 2 - 4);
        ctx.font = `600 ${compact ? 11 : 12.5}px ${FONT_MONO}`;
        ctx.fillStyle = C.white;
        ctx.fillText("1.6 GiB in HBM2", cx - 14, y0 + matSize / 2 + 18);

        drawArrow(ctx, cx - matSize * 1.48 + (compact ? 42 : 58), y0 + matSize / 2, cx - matSize / 2 - 18, y0 + matSize / 2, C.muted, 1.8);
        drawArrow(ctx, cx + matSize / 2 - 10, y0 + matSize / 2, cx + matSize / 2 + (compact ? 24 : 44), y0 + matSize / 2, C.coral, 2);

        // Tiny output vector E
        const ex = cx + matSize / 2 + (compact ? 28 : 48);
        roundRectPath(ctx, ex, y0 + 26, 20, matSize - 52, 4);
        ctx.fillStyle = "rgba(52,211,153,0.28)"; ctx.fill();
        ctx.strokeStyle = C.emerald; ctx.lineWidth = 1.6; ctx.stroke();
        ctx.fillStyle = C.emerald; ctx.font = `600 12px ${FONT_MONO}`;
        ctx.fillText("E", ex + 10, y0 + matSize / 2 + 4);
        ctx.textAlign = "left";
        return;
      }

      if (curStep === 1) {
        // Streaming tile in SRAM reusing P as K and V
        const bx = compact ? 18 : 46;
        const bw = w - bx * 2;
        const midY = h * 0.5;
        roundRectPath(ctx, bx, midY - 56, compact ? 92 : 138, 112, 8);
        ctx.fillStyle = "rgba(245,158,11,0.12)"; ctx.fill();
        ctx.strokeStyle = "rgba(245,158,11,0.45)"; ctx.setLineDash([4, 4]); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = C.amber; ctx.font = `600 ${compact ? 10.5 : 12}px ${FONT_MONO}`; ctx.textAlign = "center";
        ctx.fillText("HBM2: P tile", bx + (compact ? 46 : 69), midY - 68);
        // Active slice of P
        roundRectPath(ctx, bx + 12, midY - 22, compact ? 68 : 114, 34, 5);
        ctx.fillStyle = "rgba(56,189,248,0.28)"; ctx.fill();
        ctx.strokeStyle = C.cyan; ctx.lineWidth = 2; ctx.stroke();
        ctx.fillStyle = C.white; ctx.fillText("P_j (1× load)", bx + (compact ? 46 : 69), midY);

        // On-chip SRAM block
        const sx = w * 0.5 - (compact ? 58 : 88);
        const sw = compact ? 116 : 176;
        roundRectPath(ctx, sx, midY - 68, sw, 136, 10);
        ctx.fillStyle = "rgba(56,189,248,0.14)"; ctx.fill();
        ctx.strokeStyle = C.cyan; ctx.lineWidth = 2; ctx.stroke();
        ctx.fillStyle = C.cyan; ctx.font = `600 ${compact ? 10.5 : 12}px ${FONT_MONO}`;
        ctx.fillText("SRAM / Registers", sx + sw / 2, midY - 46);
        ctx.fillStyle = C.ink; ctx.font = `500 ${compact ? 11 : 12.5}px ${FONT_MONO}`;
        ctx.fillText("1. S = Q · P_jᵀ", sx + sw / 2, midY - 12);
        ctx.fillText("2. rescale (m, ℓ)", sx + sw / 2, midY + 14);
        ctx.fillText("3. U += w · P_j", sx + sw / 2, midY + 40);

        drawArrow(ctx, bx + (compact ? 94 : 140), midY - 4, sx - 6, midY - 4, C.cyan, 2.2);

        // Output registers
        const ox = bx + bw - (compact ? 72 : 122);
        const ow = compact ? 72 : 122;
        roundRectPath(ctx, ox, midY - 44, ow, 88, 8);
        ctx.fillStyle = "rgba(52,211,153,0.16)"; ctx.fill();
        ctx.strokeStyle = C.emerald; ctx.lineWidth = 1.8; ctx.stroke();
        ctx.fillStyle = C.emerald; ctx.font = `600 ${compact ? 11 : 12}px ${FONT_MONO}`;
        ctx.fillText("No N×N write!", ox + ow / 2, midY - 10);
        ctx.fillStyle = C.white; ctx.fillText("128 KiB tile", ox + ow / 2, midY + 16);
        drawArrow(ctx, sx + sw + 6, midY, ox - 6, midY, C.emerald, 2.2);
        ctx.textAlign = "left";
        return;
      }

      if (curStep === 2) {
        // Mantissa bit splitting + 3 MMA terms
        const pad = compact ? 18 : 42;
        const barY = 48;
        const totalW = w - pad * 2;
        ctx.font = `600 ${compact ? 11 : 12}px ${FONT_MONO}`;
        ctx.fillStyle = C.ink;
        ctx.fillText("Splitting mantissa bits for Volta m8n8k4 Tensor Cores:", pad, 28);

        // FP16 hi + FP16 lo + discarded
        const wHi = totalW * 0.36;
        const wLo = totalW * 0.36;
        const wRest = totalW - wHi - wLo - 12;
        roundRectPath(ctx, pad, barY, wHi, 34, 6);
        ctx.fillStyle = "rgba(56,189,248,0.26)"; ctx.fill(); ctx.strokeStyle = C.cyan; ctx.lineWidth = 1.8; ctx.stroke();
        roundRectPath(ctx, pad + wHi + 6, barY, wLo, 34, 6);
        ctx.fillStyle = "rgba(167,139,250,0.26)"; ctx.fill(); ctx.strokeStyle = C.violet; ctx.lineWidth = 1.8; ctx.stroke();
        roundRectPath(ctx, pad + wHi + wLo + 12, barY, wRest, 34, 6);
        ctx.fillStyle = "rgba(82,98,122,0.22)"; ctx.fill(); ctx.strokeStyle = C.dim; ctx.lineWidth = 1; ctx.stroke();

        ctx.textAlign = "center";
        ctx.fillStyle = C.white; ctx.fillText(compact ? "FP16 hi" : "FP16 hi (10 bits)", pad + wHi / 2, barY + 21);
        ctx.fillText(compact ? "FP16 lo" : "FP16 lo (+10 bits)", pad + wHi + 6 + wLo / 2, barY + 21);
        ctx.fillStyle = C.muted; ctx.fillText(compact ? "tail" : "dropped → FP64", pad + wHi + wLo + 12 + wRest / 2, barY + 21);

        // 4 product boxes
        const terms = [
          { t: "Q_hi · P_hiᵀ", sub: "Main scale", col: C.cyan, alpha: 1 },
          { t: "Q_hi · P_loᵀ", sub: "+10b residual", col: C.violet, alpha: 1 },
          { t: "Q_lo · P_hiᵀ", sub: "+10b residual", col: C.violet, alpha: 1 },
          { t: "Q_lo · P_loᵀ", sub: "Skipped (≈10⁻⁶)", col: C.dim, alpha: 0.45 }
        ];
        const cardGap = 10;
        const cardW = (totalW - cardGap * 3) / 4;
        const cardY = 114;
        terms.forEach((tr, i) => {
          const x = pad + i * (cardW + cardGap);
          ctx.save(); ctx.globalAlpha = tr.alpha;
          roundRectPath(ctx, x, cardY, cardW, 74, 8);
          ctx.fillStyle = i === 3 ? "rgba(15,23,42,0.4)" : "rgba(19,28,49,0.9)";
          ctx.fill();
          ctx.strokeStyle = tr.col;
          ctx.lineWidth = i === 3 ? 1 : 1.8;
          if (i === 3) ctx.setLineDash([4, 3]);
          ctx.stroke(); ctx.setLineDash([]);
          ctx.fillStyle = i === 3 ? C.muted : C.white;
          ctx.font = `600 ${compact ? 10 : 12.5}px ${FONT_MONO}`;
          ctx.fillText(tr.t, x + cardW / 2, cardY + 32);
          ctx.fillStyle = tr.col;
          ctx.font = `500 ${compact ? 9.5 : 11}px ${FONT_SANS}`;
          ctx.fillText(tr.sub, x + cardW / 2, cardY + 54);
          ctx.restore();
        });
        ctx.fillStyle = C.emerald;
        ctx.font = `600 ${compact ? 11 : 12.5}px ${FONT_MONO}`;
        ctx.fillText("3× m8n8k4 tensor products → ~21 bits effective mantissa", w / 2, 222);
        ctx.textAlign = "left";
        return;
      }

      // Step 3: Live interactive Tail vs Peak Softmax simulator
      const delta = Number(deltaSlider.value);
      const gap = Number(gapSlider.value);
      const sim = computeSim(delta, gap);
      const padL = compact ? 34 : 50;
      const padR = 18;
      const padT = 32;
      const padB = 34;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;
      const maxW = Math.max(0.05, sim.wEx[0] * 1.12);

      // Axes
      ctx.strokeStyle = C.axis;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, padT); ctx.lineTo(padL, padT + padB * 0 + plotH); ctx.lineTo(padL + plotW, padT + plotH);
      ctx.stroke();

      // Bars for sorted keys
      const bw = plotW / sim.total;
      let cutIdx = sim.total;
      for (let i = 0; i < sim.total; i++) {
        if (!sim.refined[i] && cutIdx === sim.total) cutIdx = i;
        const barH = Math.max(2, (sim.wEx[i] / maxW) * plotH);
        const x = padL + i * bw + 1;
        const y = padT + plotH - barH;
        ctx.fillStyle = sim.refined[i] ? C.violet : "rgba(56,189,248,0.65)";
        ctx.fillRect(x, y, Math.max(2, bw - 2), barH);
      }

      // Vertical threshold line at m - Δ
      const cutX = padL + cutIdx * bw;
      ctx.save();
      ctx.strokeStyle = C.amber;
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(cutX, padT - 4); ctx.lineTo(cutX, padT + plotH);
      ctx.stroke();
      ctx.restore();

      ctx.font = `600 ${compact ? 10.5 : 11.5}px ${FONT_MONO}`;
      ctx.fillStyle = C.amber;
      const lx = Math.min(w - 110, Math.max(padL + 6, cutX + 6));
      ctx.fillText(`m − Δ (${delta.toFixed(2)})`, lx, padT + 14);
      ctx.fillStyle = C.violet;
      ctx.fillText("FP64 peak", padL + 6, padT - 10);
      ctx.fillStyle = C.cyan;
      ctx.textAlign = "right";
      ctx.fillText("Tensor Core tail →", padL + plotW, padT - 10);
      ctx.textAlign = "center";
      ctx.fillStyle = C.muted;
      ctx.fillText("Keys sorted by attention score sᵢⱼ (high → low)", padL + plotW / 2, h - 10);
      ctx.textAlign = "left";

      readout.innerHTML =
        readoutBox("Refined in FP64", `${sim.refCount} / ${sim.total} (${((sim.refCount / sim.total) * 100).toFixed(0)}%)`, "violet") +
        readoutBox("Pure FP16 rel error", sim.errFP16.toExponential(2), sim.errFP16 > 1e-5 ? "coral" : "emerald") +
        readoutBox("Hybrid rel error", sim.errHyb.toExponential(2), sim.errHyb > 1e-5 ? "amber" : "emerald");
    };

    const redraw = bindCanvas(canvas, w => (curStep === 3 ? (w < 500 ? 235 : 265) : (w < 500 ? 225 : 245)), draw);

    function renderStep(idx) {
      curStep = idx;
      const info = steps[idx];
      titleEl.textContent = info.title;
      subEl.textContent = info.sub;
      idxEl.textContent = `${idx + 1} / ${steps.length}`;
      prevBtn.disabled = idx === 0;
      nextBtn.disabled = idx === steps.length - 1;
      slidersBox.hidden = idx !== 3;
      if (idx !== 3) {
        const staticReadouts = [
          readoutBox("HBM2 intermediate", "1.6 GiB (N=10,240)", "coral") + readoutBox("Data reuse", "1× per load", "amber") + readoutBox("Compute unit", "FP64 (7 TFLOPS)", "violet"),
          readoutBox("HBM2 intermediate", "0 bytes (in SRAM)", "emerald") + readoutBox("Loads of P", "Halved (K ≡ V ≡ P)", "cyan") + readoutBox("Tile size", "128 KiB", "white"),
          readoutBox("Mantissa recovery", "~21 bits (3× MMA)", "violet") + readoutBox("Peak throughput", "37 TFLOPS eff.", "cyan") + readoutBox("Tail sensitivity", "Low", "emerald")
        ];
        readout.innerHTML = staticReadouts[idx];
      }
      redraw();
    }

    const selectSeg = makeSeg("attn-steps", steps.map(s => s.label), 0, renderStep);
    prevBtn.addEventListener("click", () => { if (curStep > 0) selectSeg(curStep - 1); });
    nextBtn.addEventListener("click", () => { if (curStep < steps.length - 1) selectSeg(curStep + 1); });
    deltaSlider.addEventListener("input", () => { deltaOut.textContent = Number(deltaSlider.value).toFixed(2); redraw(); });
    gapSlider.addEventListener("input", () => { gapOut.textContent = Number(gapSlider.value).toFixed(2); redraw(); });
  }

  /* ================= FIG 03A: LIGHT CONES & HALO PEELING ================= */
  function initLightCone() {
    const tileCanvas = byId("cone-tile-canvas");
    const stCanvas = byId("cone-st-canvas");
    const stepSlider = byId("cone-step");
    const stepOut = byId("cone-step-out");
    const playBtn = byId("cone-play");
    const readout = byId("cone-readout");
    const note = byId("cone-note");

    const depths = [1, 2, 4, 8, 12];
    let R = 8;
    let t = 4;
    let playing = false;

    const drawTile = (ctx, w, h) => {
      const coreW = 64, coreH = 32;
      const inW = coreW + 2 * R, inH = coreH + 2 * R;
      const scale = Math.min((w - 36) / inW, (h - 52) / inH);
      const cx = w / 2, cy = h / 2 + 10;

      // Halo rings from outer R down to 1
      for (let r = R; r >= 1; r--) {
        const rw = (coreW + 2 * r) * scale;
        const rh = (coreH + 2 * r) * scale;
        const peeled = r > R - t;
        ctx.fillStyle = peeled ? "rgba(30,41,59,0.28)" : "rgba(245,158,11,0.22)";
        ctx.fillRect(cx - rw / 2, cy - rh / 2, rw, rh);
        ctx.strokeStyle = peeled ? "rgba(148,163,184,0.16)" : "rgba(245,158,11,0.65)";
        ctx.lineWidth = r === R - t ? 1.8 : 0.8;
        ctx.strokeRect(cx - rw / 2, cy - rh / 2, rw, rh);
      }

      // Valid core
      const cw = coreW * scale, ch = coreH * scale;
      ctx.fillStyle = t >= R ? "rgba(52,211,153,0.3)" : "rgba(56,189,248,0.28)";
      ctx.fillRect(cx - cw / 2, cy - ch / 2, cw, ch);
      ctx.strokeStyle = t >= R ? C.emerald : C.cyan;
      ctx.lineWidth = 2;
      ctx.strokeRect(cx - cw / 2, cy - ch / 2, cw, ch);

      ctx.textAlign = "center";
      ctx.font = `600 12px ${FONT_MONO}`;
      ctx.fillStyle = C.white;
      ctx.fillText("64 × 32 output", cx, cy + 4);
      ctx.fillStyle = C.ink;
      ctx.font = `600 11px ${FONT_MONO}`;
      ctx.fillText(`2D Tile · active radius ${R - t}`, cx, 20);
      ctx.textAlign = "left";
    };

    const drawST = (ctx, w, h) => {
      const padL = 36, padR = 20, padT = 46, padB = 34;
      const plotW = w - padL - padR, plotH = h - padT - padB;
      const coreW = 64, maxSpan = 64 + 2 * R;
      const sx = x => padL + ((x + R) / maxSpan) * plotW;
      const sy = st => padT + plotH - (st / R) * plotH;

      // Full light-cone trapezoid
      ctx.beginPath();
      ctx.moveTo(sx(-R), sy(0));
      ctx.lineTo(sx(coreW + R), sy(0));
      ctx.lineTo(sx(coreW), sy(R));
      ctx.lineTo(sx(0), sy(R));
      ctx.closePath();
      ctx.fillStyle = "rgba(245,158,11,0.16)";
      ctx.fill();
      ctx.strokeStyle = C.amber;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // Core column
      ctx.fillStyle = "rgba(56,189,248,0.16)";
      ctx.fillRect(sx(0), sy(R), sx(coreW) - sx(0), sy(0) - sy(R));

      // Current progress up to step t
      const curL = -R + t;
      const curR = coreW + R - t;
      ctx.beginPath();
      ctx.moveTo(sx(-R), sy(0));
      ctx.lineTo(sx(coreW + R), sy(0));
      ctx.lineTo(sx(curR), sy(t));
      ctx.lineTo(sx(curL), sy(t));
      ctx.closePath();
      ctx.fillStyle = "rgba(56,189,248,0.34)";
      ctx.fill();

      // Scanline
      ctx.strokeStyle = C.emerald;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(sx(curL), sy(t));
      ctx.lineTo(sx(curR), sy(t));
      ctx.stroke();

      ctx.font = `600 11px ${FONT_MONO}`;
      ctx.textAlign = "center";
      ctx.fillStyle = C.ink;
      ctx.fillText("Space-Time Light Cone (x, t)", w / 2, 18);
      ctx.fillStyle = C.emerald;
      ctx.fillText(`HBM write (valid: 64)`, sx(coreW / 2), padT - 8);
      ctx.fillStyle = C.amber;
      ctx.fillText(`HBM read (${64 + 2 * R} wide)`, sx(coreW / 2), h - 10);
      ctx.textAlign = "left";
      ctx.fillStyle = C.muted;
      ctx.fillText("t=R", 6, sy(R) + 4);
      ctx.fillText("t=0", 6, sy(0) + 4);
    };

    const rTile = bindCanvas(tileCanvas, w => Math.min(250, Math.max(200, Math.round(w * 0.62))), drawTile);
    const rST = bindCanvas(stCanvas, w => Math.min(250, Math.max(200, Math.round(w * 0.62))), drawST);

    function updateMeta() {
      const inW = 64 + 2 * R, inH = 32 + 2 * R;
      const haloCells = inW * inH - 64 * 32;
      const haloPct = ((haloCells / (64 * 32)) * 100).toFixed(0);
      const passes = Math.ceil(160 / R);
      const verdict = R === 8 ? ["Sweet spot (v155)", "emerald"]
        : R === 12 ? ["Halo too heavy", "coral"]
        : R === 4 ? ["Safe baseline", "cyan"]
        : ["Memory-bound", "amber"];
      readout.innerHTML =
        readoutBox("HBM2 passes (S=160)", `${passes}×`, R >= 8 ? "emerald" : "amber") +
        readoutBox("Halo overhead", `+${haloPct}% cells`, R > 8 ? "coral" : "cyan") +
        readoutBox("Input tile", `${inW} × ${inH}`, "white") +
        readoutBox("V100 verdict", verdict[0], verdict[1]);
      note.innerHTML = R === 12
        ? "<strong>Diminishing returns:</strong> At R = 12 the halo alone adds 130% redundant cells and strains per-SM registers/SRAM — slower than R = 8."
        : R === 8
          ? "<strong>Why R = 8 wins:</strong> HBM2 passes drop 8× (160 → 20) while keeping warp-shuffle boundaries compact inside V100's register file."
          : "Every extra step computed on-chip eliminates a full round-trip to HBM2, at the cost of a wider halo border.";
    }

    makeSeg("cone-depths", depths.map(d => d === 1 ? "R=1" : `R=${d}`), 3, idx => {
      R = depths[idx];
      t = Math.min(t, R);
      stepSlider.max = String(R);
      stepSlider.value = String(t);
      stepOut.textContent = `${t} / ${R}`;
      updateMeta();
      rTile(); rST();
    });

    stepSlider.addEventListener("input", () => {
      t = Number(stepSlider.value);
      stepOut.textContent = `${t} / ${R}`;
      rTile(); rST();
    });

    playBtn.addEventListener("click", () => {
      playing = !playing;
      playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play";
    });

    let acc = 0, last = performance.now();
    const tick = ts => {
      const dt = Math.min(0.1, (ts - last) / 1000);
      last = ts;
      if (playing) {
        acc += dt;
        if (acc >= 0.48) {
          acc = 0;
          t = (t + 1) % (R + 1);
          stepSlider.value = String(t);
          stepOut.textContent = `${t} / ${R}`;
          rTile(); rST();
        }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  /* ================= FIG 03B: POLE-CANCELED RATIONAL REACTION ================= */
  function initReaction() {
    const canvas = byId("rx-canvas");
    const slider = byId("rx-u");
    const uOut = byId("rx-u-out");
    const readout = byId("rx-readout");
    const rs = RATIONAL_SOLVER;

    const exactFn = u => -0.1 * Math.tanh(u) + 0.05 * Math.sin(u);
    const taylor5Fn = u => u * (-0.05 + u * u * (0.025 - (31 / 2400) * u * u));
    const ratFn = u => {
      const s = u * u;
      const p = (((rs.p4 * s + rs.p3) * s + rs.p2) * s + rs.p1) * s + rs.p0;
      return (u * p) / (s + rs.pole);
    };

    let errMode = true; // Start on Log Error view so the pole cancellation jumps out immediately

    const draw = (ctx, w, h) => {
      const compact = w < 500;
      const padL = compact ? 42 : 56, padR = 20, padT = 30, padB = 34;
      const plotW = w - padL - padR, plotH = h - padT - padB;
      const xOf = u => padL + ((u + 3) / 6) * plotW;

      // Safe zone |u| <= 2
      ctx.fillStyle = "rgba(52,211,153,0.08)";
      ctx.fillRect(xOf(-2), padT, xOf(2) - xOf(-2), plotH);
      ctx.strokeStyle = "rgba(52,211,153,0.35)";
      ctx.setLineDash([4, 4]);
      [-2, 2].forEach(b => {
        ctx.beginPath(); ctx.moveTo(xOf(b), padT); ctx.lineTo(xOf(b), padT + plotH); ctx.stroke();
      });
      ctx.setLineDash([]);

      // Pole indicator at ±π/2 ≈ ±1.57
      ctx.strokeStyle = "rgba(167,139,250,0.45)";
      ctx.setLineDash([2, 3]);
      [-Math.PI / 2, Math.PI / 2].forEach(p => {
        ctx.beginPath(); ctx.moveTo(xOf(p), padT); ctx.lineTo(xOf(p), padT + plotH); ctx.stroke();
      });
      ctx.setLineDash([]);

      if (!errMode) {
        const yOf = v => padT + plotH * 0.5 - (v / 0.14) * (plotH * 0.46);
        // Zero axis
        ctx.strokeStyle = C.axis;
        ctx.beginPath(); ctx.moveTo(padL, yOf(0)); ctx.lineTo(padL + plotW, yOf(0)); ctx.stroke();

        const plotCurve = (fn, color, width, dash = []) => {
          ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash);
          ctx.beginPath();
          for (let i = 0; i <= 240; i++) {
            const u = -3 + (6 * i) / 240;
            const y = Math.max(padT - 2, Math.min(padT + plotH + 2, yOf(fn(u))));
            if (i === 0) ctx.moveTo(xOf(u), y); else ctx.lineTo(xOf(u), y);
          }
          ctx.stroke(); ctx.restore();
        };
        plotCurve(taylor5Fn, C.coral, 1.7, [5, 4]);
        plotCurve(exactFn, C.white, 2.2);
        plotCurve(ratFn, C.emerald, 2.2);

        ctx.font = `500 11px ${FONT_MONO}`;
        ctx.fillStyle = C.muted;
        ctx.textAlign = "right";
        [-0.1, 0, 0.1].forEach(v => ctx.fillText(v.toFixed(1), padL - 6, yOf(v) + 4));
      } else {
        const minExp = -10, maxExp = -1;
        const yOfErr = e => {
          const lg = Math.max(minExp, Math.min(maxExp, Math.log10(Math.max(1e-12, e))));
          return padT + ((maxExp - lg) / (maxExp - minExp)) * plotH;
        };
        // Grid lines
        ctx.font = `500 10.5px ${FONT_MONO}`;
        ctx.textAlign = "right";
        for (let ex = -10; ex <= -2; ex += 2) {
          const y = yOfErr(Math.pow(10, ex));
          ctx.strokeStyle = C.grid;
          ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
          ctx.fillStyle = C.muted;
          ctx.fillText(`1e${ex}`, padL - 6, y + 4);
        }
        // Tolerance line 1e-6
        const tolY = yOfErr(1e-6);
        ctx.strokeStyle = C.amber; ctx.lineWidth = 1.4; ctx.setLineDash([6, 4]);
        ctx.beginPath(); ctx.moveTo(padL, tolY); ctx.lineTo(padL + plotW, tolY); ctx.stroke();
        ctx.setLineDash([]);
        ctx.textAlign = "left";
        ctx.fillStyle = C.amber;
        ctx.fillText("atol = 1e-6", padL + 6, tolY - 5);

        const plotErr = (fn, color, width) => {
          ctx.strokeStyle = color; ctx.lineWidth = width;
          ctx.beginPath();
          for (let i = 0; i <= 260; i++) {
            const u = -3 + (6 * i) / 260;
            const y = yOfErr(Math.abs(exactFn(u) - fn(u)));
            if (i === 0) ctx.moveTo(xOf(u), y); else ctx.lineTo(xOf(u), y);
          }
          ctx.stroke();
        };
        plotErr(taylor5Fn, C.coral, 1.9);
        plotErr(ratFn, C.emerald, 2.3);
      }

      // Probe crosshair
      const pu = Number(slider.value);
      const px = xOf(pu);
      ctx.strokeStyle = C.cyan;
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + plotH); ctx.stroke();

      // X ticks & legend
      ctx.textAlign = "center";
      ctx.fillStyle = C.muted;
      ctx.font = `500 11px ${FONT_MONO}`;
      [-3, -2, -1, 0, 1, 2, 3].forEach(u => ctx.fillText(String(u), xOf(u), h - 10));
      ctx.fillStyle = C.emerald;
      ctx.fillText("Fast path |u| ≤ 2", xOf(0), padT + 14);
      ctx.fillStyle = C.violet;
      ctx.textAlign = "left";
      ctx.fillText(compact ? "±π/2" : "±π/2 pole", xOf(Math.PI / 2) + 5, padT + 32);

      ctx.textAlign = "left";
      ctx.font = `600 ${compact ? 10 : 11}px ${FONT_MONO}`;
      ctx.fillStyle = C.emerald;
      ctx.fillText("— v155 deg-4/4", padL, 18);
      ctx.fillStyle = C.coral;
      ctx.fillText("— Taylor-5", padL + (compact ? 108 : 132), 18);
      if (!errMode) {
        ctx.fillStyle = C.white;
        ctx.fillText("— Exact", padL + (compact ? 188 : 225), 18);
      }

      const exVal = exactFn(pu);
      const errRat = Math.abs(exVal - ratFn(pu));
      const errTay = Math.abs(exVal - taylor5Fn(pu));
      const inFast = Math.abs(pu) <= rs.guard;
      readout.innerHTML =
        readoutBox("Exact r(u)", exVal.toFixed(6), "white") +
        readoutBox("v155 error", errRat.toExponential(2), errRat < 1e-6 ? "emerald" : "amber") +
        readoutBox("Taylor-5 error", errTay.toExponential(2), errTay < 1e-6 ? "emerald" : "coral") +
        readoutBox("Kernel path", inFast ? "Fast FMA (4+rcp)" : "Exact warp guard", inFast ? "emerald" : "violet");
    };

    const redraw = bindCanvas(canvas, w => (w < 500 ? 250 : 285), draw);
    makeSeg("rx-modes", ["Log₁₀ Error", "Function Curve"], 0, idx => {
      errMode = idx === 0;
      redraw();
    });
    slider.addEventListener("input", () => { uOut.textContent = Number(slider.value).toFixed(2); redraw(); });
  }

  /* ================= FIG 04: BAND PIPELINE & CRITICAL-PATH SHADOW ================= */
  function initPipeline() {
    const stCanvas = byId("pipe-st-canvas");
    const ganttCanvas = byId("pipe-gantt-canvas");
    const timeSlider = byId("pipe-time");
    const timeOut = byId("pipe-time-out");
    const playBtn = byId("pipe-play");
    const readout = byId("pipe-readout");
    const note = byId("pipe-note");

    let wkKey = "diffusion";
    let pipelined = true;
    let fmtBytes = 3;
    let prog = 0.58;
    let playing = false;

    const bandColors = [C.cyan, C.violet, C.emerald, C.amber];

    function computeModel() {
      const wk = PIPELINE_WORKLOADS[wkKey];
      const upBytes = wk.cells * fmtBytes;
      const wireMs = upBytes / (11.8e6); // ~11.8 GB/s PCIe Gen3 x16
      const packMs = wk.packOverhead[fmtBytes];
      const isDiff = wkKey === "diffusion";
      const attnMs = isDiff ? 0.33 : 1.98;
      const compMs = isDiff ? 4.10 : 2.15;
      const dlMs = wk.downloadMs;

      if (!pipelined) {
        const upStart = 0;
        const upEnd = packMs + wireMs;
        const compStart = upEnd;
        const compEnd = compStart + attnMs + compMs;
        const dlStart = compEnd;
        const dlEnd = dlStart + dlMs;
        return { wk, upBytes, wireMs, packMs, attnMs, compMs, dlMs, total: dlEnd, upStart, upEnd, compStart, compEnd, dlStart, dlEnd };
      }

      // Overlapped 3-stream: upload runs during attention; compute begins after band 0 arrives
      const nb = wk.bands.length;
      const b0Ratio = wk.bands[0] / wk.H;
      const firstBandUp = (packMs + wireMs) * b0Ratio;
      const upEnd = packMs + wireMs;
      const compStart = Math.max(attnMs, firstBandUp);
      const compEnd = Math.max(compStart + compMs, upEnd + compMs * (1 - b0Ratio) + 0.15);
      const dlStart = compStart + compMs / nb;
      const dlTail = isDiff ? 1.11 : 0.50;
      const fmtPenalty = !isDiff && fmtBytes === 3 ? 0.10 : (!isDiff && fmtBytes === 8 ? 0.95 : 0);
      const dlEnd = Math.max(compEnd + dlTail + fmtPenalty, dlStart + dlMs);
      return { wk, upBytes, wireMs, packMs, attnMs, compMs, dlMs, total: dlEnd, upStart: 0, upEnd, compStart, compEnd, dlStart, dlEnd };
    }

    const drawST = (ctx, w, h) => {
      const m = computeModel();
      const wk = m.wk;
      const padL = 38, padR = 16, padT = 32, padB = 30;
      const pw = w - padL - padR, ph = h - padT - padB;
      const xOf = s => padL + (s / wk.S) * pw;
      const yOf = row => padT + (row / wk.H) * ph;

      ctx.strokeStyle = C.axis;
      ctx.strokeRect(padL, padT, pw, ph);

      if (!pipelined) {
        const curS = prog < 0.35 ? 0 : Math.min(wk.S, ((prog - 0.35) / 0.42) * wk.S);
        ctx.fillStyle = "rgba(56,189,248,0.28)";
        ctx.fillRect(padL, padT, (curS / wk.S) * pw, ph);
        ctx.font = `600 11px ${FONT_MONO}`;
        ctx.fillStyle = C.ink;
        ctx.textAlign = "center";
        ctx.fillText("Sequential: wait for full grid", w / 2, 19);
        ctx.fillStyle = C.muted;
        ctx.fillText(prog < 0.35 ? "Waiting on PCIe upload..." : "Advancing all rows together", w / 2, padT + ph / 2);
        ctx.fillText(`step t = ${Math.round(curS)} / ${wk.S}`, w / 2, h - 9);
        ctx.textAlign = "left";
        return;
      }

      // Reverse-ordered band geometry (trapezoid + parallelograms + seam triangle)
      let curBottom = wk.H;
      const nb = wk.bands.length;
      const activeIdx = Math.floor(prog * (nb + 1));

      for (let b = 0; b < nb; b++) {
        const bw = wk.bands[b];
        const bTop = curBottom - bw;
        const bBot = curBottom;
        curBottom = bTop;
        const active = b < activeIdx || (b === activeIdx && prog > 0.02);
        const col = bandColors[b % bandColors.length];

        ctx.beginPath();
        if (b === 0) {
          ctx.moveTo(xOf(0), yOf(bTop));
          ctx.lineTo(xOf(0), yOf(wk.H));
          ctx.lineTo(xOf(wk.S), yOf(wk.H - wk.S));
          ctx.lineTo(xOf(wk.S), yOf(bTop + wk.S));
        } else {
          ctx.moveTo(xOf(0), yOf(bTop));
          ctx.lineTo(xOf(0), yOf(bBot));
          ctx.lineTo(xOf(wk.S), yOf(bBot + wk.S));
          ctx.lineTo(xOf(wk.S), yOf(bTop + wk.S));
        }
        ctx.closePath();
        ctx.fillStyle = active ? col + "44" : "rgba(148,163,184,0.08)";
        ctx.fill();
        ctx.strokeStyle = active ? col : "rgba(148,163,184,0.28)";
        ctx.lineWidth = active ? 1.8 : 1;
        ctx.stroke();

        ctx.fillStyle = active ? C.white : C.muted;
        ctx.font = `600 10.5px ${FONT_MONO}`;
        ctx.fillText(`B${b}`, xOf(wk.S * 0.12), yOf((bTop + bBot) * 0.5) + 4);
      }

      // Wrap-around periodic seam triangle at top/bottom edge
      const seamDone = prog >= 0.82;
      ctx.beginPath();
      ctx.moveTo(xOf(0), yOf(0));
      ctx.lineTo(xOf(wk.S), yOf(0));
      ctx.lineTo(xOf(wk.S), yOf(wk.S));
      ctx.closePath();
      ctx.fillStyle = seamDone ? "rgba(251,113,133,0.45)" : "rgba(251,113,133,0.12)";
      ctx.fill();
      ctx.strokeStyle = C.coral;
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(xOf(0), yOf(wk.H));
      ctx.lineTo(xOf(wk.S), yOf(wk.H - wk.S));
      ctx.lineTo(xOf(wk.S), yOf(wk.H));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.font = `600 11px ${FONT_MONO}`;
      ctx.fillStyle = C.ink;
      ctx.textAlign = "center";
      ctx.fillText("Reverse Space-Time Bands", w / 2, 19);
      ctx.fillStyle = C.muted;
      ctx.fillText(`Steps 0 → ${wk.S} · Red Δ = periodic seam (0 ≡ H)`, w / 2, h - 9);
      ctx.textAlign = "left";
      ctx.fillText("0", 12, padT + 8);
      ctx.fillText("H", 12, padT + ph);
    };

    const drawGantt = (ctx, w, h) => {
      const m = computeModel();
      const maxT = pipelined ? 10 : 12;
      const padL = w < 420 ? 64 : 84, padR = 16, padT = 34, padB = 30;
      const pw = w - padL - padR;
      const xOf = t => padL + (Math.min(maxT, t) / maxT) * pw;
      const laneH = 38;
      const lanes = [
        { lbl: "S1 · H2D", y: padT + 8 },
        { lbl: "S0 · GPU", y: padT + 60 },
        { lbl: "S2 · D2H", y: padT + 112 }
      ];

      // Grid ticks
      ctx.font = `500 10px ${FONT_MONO}`;
      ctx.textAlign = "center";
      for (let t = 0; t <= maxT; t += 2) {
        const x = xOf(t);
        ctx.strokeStyle = C.grid;
        ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + 158); ctx.stroke();
        ctx.fillStyle = C.muted;
        ctx.fillText(`${t}ms`, x, h - 10);
      }

      // Lane labels
      ctx.textAlign = "right";
      ctx.font = `600 ${w < 420 ? 10 : 11}px ${FONT_MONO}`;
      lanes.forEach(l => {
        ctx.fillStyle = C.muted;
        ctx.fillText(l.lbl, padL - 8, l.y + laneH / 2 + 4);
        ctx.fillStyle = "rgba(15,23,42,0.45)";
        roundRectPath(ctx, padL, l.y, pw, laneH, 6);
        ctx.fill();
      });

      const bar = (laneIdx, s, e, col, label) => {
        const bx = xOf(s), bw = Math.max(4, xOf(e) - bx);
        const by = lanes[laneIdx].y + 4, bh = laneH - 8;
        roundRectPath(ctx, bx, by, bw, bh, 5);
        ctx.fillStyle = col;
        ctx.fill();
        if (bw > 34) {
          ctx.fillStyle = "#06111f";
          ctx.font = `700 10px ${FONT_MONO}`;
          ctx.textAlign = "center";
          ctx.fillText(label, bx + bw / 2, by + bh / 2 + 3.5);
        }
      };

      // Upload lane: CPU pack + wire
      if (m.packMs > 0.01) bar(0, m.upStart, m.upStart + m.packMs, C.amber, "pack");
      bar(0, m.upStart + m.packMs, m.upEnd, C.coral, `${fmtBytes}B wire`);

      // GPU lane: Attention + Stencil
      if (pipelined) {
        bar(1, 0, m.attnMs, C.violet, "Attn");
        bar(1, m.compStart, m.compEnd, C.cyan, "Stencil");
      } else {
        bar(1, m.compStart, m.compStart + m.attnMs, C.violet, "Attn");
        bar(1, m.compStart + m.attnMs, m.compEnd, C.cyan, "Stencil");
      }

      // Download lane
      bar(2, m.dlStart, m.dlEnd, C.emerald, "D2H");

      // Playhead
      const px = xOf(prog * m.total);
      ctx.strokeStyle = C.white;
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(px, padT - 2); ctx.lineTo(px, padT + 158); ctx.stroke();

      ctx.textAlign = "center";
      ctx.font = `600 11px ${FONT_MONO}`;
      ctx.fillStyle = C.ink;
      ctx.fillText(`3-Stream Overlap · est. ${m.total.toFixed(2)} ms`, padL + pw / 2, 19);
      ctx.textAlign = "left";

      // Update readouts
      const exposed = m.upEnd > m.attnMs;
      readout.innerHTML =
        readoutBox("Upload payload", `${(m.upBytes / 1e6).toFixed(1)} MB (${fmtBytes}B/cell)`, fmtBytes === 3 ? "emerald" : "amber") +
        readoutBox("Attention shadow", `${m.attnMs.toFixed(2)} ms`, "violet") +
        readoutBox("Upload state", !pipelined ? "Blocking" : exposed ? "Exposed on path" : "Hidden in shadow", !pipelined || exposed ? "coral" : "emerald") +
        readoutBox("Judge v155 actual", `${m.wk.judgeMs.toFixed(2)} ms`, "cyan");
      note.innerHTML = `<strong>${m.wk.name} (${m.wk.dims}):</strong> ${m.wk.shadowNote}`;
    };

    const rST = bindCanvas(stCanvas, w => Math.min(245, Math.max(200, Math.round(w * 0.56))), drawST);
    const rGantt = bindCanvas(ganttCanvas, w => Math.min(245, Math.max(200, Math.round(w * 0.56))), drawGantt);
    const redrawAll = () => { rST(); rGantt(); };

    makeSeg("pipe-workloads", ["Diffusion", "Hotspot"], 0, idx => {
      wkKey = idx === 0 ? "diffusion" : "hotspot";
      redrawAll();
    });
    makeSeg("pipe-modes", ["Time-Skewed", "Sequential"], 0, idx => {
      pipelined = idx === 0;
      redrawAll();
    });
    makeSeg("pipe-formats", ["FP64 (8B)", "FP32 (4B)", "24-bit (3B)"], 2, idx => {
      fmtBytes = [8, 4, 3][idx];
      redrawAll();
    });

    timeSlider.addEventListener("input", () => {
      prog = Number(timeSlider.value) / 100;
      timeOut.textContent = `${Math.round(prog * 100)}%`;
      redrawAll();
    });
    playBtn.addEventListener("click", () => {
      playing = !playing;
      playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play";
    });
    let last = performance.now();
    const tick = ts => {
      const dt = Math.min(0.1, (ts - last) / 1000);
      last = ts;
      if (playing) {
        prog = (prog + dt * 0.28) % 1;
        timeSlider.value = String(Math.round(prog * 100));
        timeOut.textContent = `${Math.round(prog * 100)}%`;
        redrawAll();
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  /* ================= FIG 05: COMMUNITY PR DESIGN-SPACE EXPLORER ================= */
  function initCommunity() {
    const canvas = byId("comm-canvas");
    const readout = byId("comm-readout");
    const details = byId("comm-details");
    if (!canvas) return;
    let activeIdx = 4; // PR #2 by default

    const draw = (ctx, w, h) => {
      const compact = w < 520;
      const padL = compact ? 74 : 112;
      const padR = compact ? 70 : 80;
      const padT = 30;
      const rowH = 34;
      const plotW = w - padL - padR;

      // Log scale from 1 ms to 6000 ms
      const minLog = Math.log10(1);
      const maxLog = Math.log10(6000);
      const xOf = ms => padL + ((Math.log10(Math.max(1, ms)) - minLog) / (maxLog - minLog)) * plotW;

      ctx.font = `500 10px ${FONT_MONO}`;
      ctx.textAlign = "center";
      [1, 10, 100, 1000].forEach(tick => {
        const x = xOf(tick);
        ctx.strokeStyle = C.grid;
        ctx.beginPath(); ctx.moveTo(x, padT - 4); ctx.lineTo(x, padT + COMMUNITY_PRS.length * rowH); ctx.stroke();
        ctx.fillStyle = C.muted;
        ctx.fillText(tick >= 1000 ? `${tick / 1000}s` : `${tick}ms`, x, padT - 10);
      });

      COMMUNITY_PRS.forEach((pr, i) => {
        const y = padT + i * rowH;
        const isSel = i === activeIdx;
        if (isSel) {
          roundRectPath(ctx, 6, y + 2, w - 12, rowH - 4, 6);
          ctx.fillStyle = "rgba(56,189,248,0.12)";
          ctx.fill();
          ctx.strokeStyle = "rgba(56,189,248,0.45)";
          ctx.lineWidth = 1;
          ctx.stroke();
        }
        ctx.textAlign = "right";
        ctx.font = `${isSel ? 700 : 500} ${compact ? 10.5 : 12}px ${FONT_MONO}`;
        ctx.fillStyle = isSel ? C.white : C.muted;
        ctx.fillText(pr.id === "pytorch" ? "PyTorch" : pr.id.toUpperCase().replace("PR", "PR #"), padL - 10, y + rowH / 2 + 4);

        // Total bar on log scale partitioned proportionally by Attention/Diffusion/Hotspot
        const sumParts = pr.attnMs + pr.diffMs + pr.hotMs;
        const endX = xOf(pr.totalMs);
        const totalBarW = Math.max(12, endX - padL);
        const parts = [
          { ms: pr.attnMs, col: C.violet },
          { ms: pr.diffMs, col: C.cyan },
          { ms: pr.hotMs, col: C.amber }
        ];
        let cursor = padL;
        parts.forEach((pt, pi) => {
          const pw = (pt.ms / sumParts) * totalBarW;
          ctx.fillStyle = isSel ? pt.col : pt.col + "88";
          ctx.fillRect(cursor, y + 9, Math.max(1.5, pw - (pi < 2 ? 1 : 0)), rowH - 18);
          cursor += pw;
        });

        ctx.textAlign = "left";
        ctx.font = `${isSel ? 700 : 500} ${compact ? 10.5 : 11.5}px ${FONT_MONO}`;
        ctx.fillStyle = isSel ? C.white : C.muted;
        ctx.fillText(fmtMs(pr.totalMs), endX + 7, y + rowH / 2 + 4);
      });

      // Legend
      const legY = padT + COMMUNITY_PRS.length * rowH + 18;
      ctx.font = `500 ${compact ? 10 : 11}px ${FONT_MONO}`;
      ctx.fillStyle = C.violet; ctx.fillText("■ Attention", padL, legY);
      ctx.fillStyle = C.cyan; ctx.fillText("■ Diffusion", padL + (compact ? 82 : 104), legY);
      ctx.fillStyle = C.amber; ctx.fillText("■ Hotspot", padL + (compact ? 162 : 204), legY);

      // 4-Wall Status Matrix for selected PR
      const sel = COMMUNITY_PRS[activeIdx];
      const wallDefs = [
        { k: "cpu", label: "CPU Bound" },
        { k: "hbm", label: "HBM2 Traffic" },
        { k: "fp64", label: "FP64 Ceiling" },
        { k: "pcie", label: "PCIe Wire" }
      ];
      const matY = legY + 18;
      const matGap = 8;
      const matW = (w - 28 - matGap * 3) / 4;
      wallDefs.forEach((wd, i) => {
        const st = sel.walls[wd.k];
        const col = st === "broken" ? C.emerald : st === "partial" ? C.amber : C.coral;
        const txt = st === "broken" ? "BROKEN" : st === "partial" ? "PARTIAL" : "WALL HIT";
        const x = 14 + i * (matW + matGap);
        roundRectPath(ctx, x, matY, matW, 44, 7);
        ctx.fillStyle = col + "1d";
        ctx.fill();
        ctx.strokeStyle = col + "88";
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.font = `600 ${compact ? 9 : 10.5}px ${FONT_MONO}`;
        ctx.fillStyle = C.muted;
        ctx.fillText(wd.label, x + matW / 2, matY + 17);
        ctx.font = `700 ${compact ? 9.5 : 11}px ${FONT_MONO}`;
        ctx.fillStyle = col;
        ctx.fillText(txt, x + matW / 2, matY + 34);
      });
      ctx.textAlign = "left";
    };

    const redraw = bindCanvas(canvas, () => 316, draw);

    makeSeg("comm-choices", COMMUNITY_PRS.map(p => p.short), 4, idx => {
      activeIdx = idx;
      const pr = COMMUNITY_PRS[idx];
      readout.innerHTML =
        readoutBox("Rank & Total", `${pr.rank} · ${fmtMs(pr.totalMs)}`, pr.rank === "#1" ? "emerald" : "cyan") +
        readoutBox("Attention", fmtMs(pr.attnMs), "violet") +
        readoutBox("Diffusion", fmtMs(pr.diffMs), "cyan") +
        readoutBox("Hotspot", fmtMs(pr.hotMs), "amber");
      details.innerHTML = `
        <div class="pr-card"><div class="pr-card-label cyan">Core decomposition</div><p>${pr.core}</p></div>
        <div class="pr-card"><div class="pr-card-label emerald">Standout insight</div><p>${pr.trick}</p></div>
        <div class="pr-card"><div class="pr-card-label coral">Remaining wall</div><p>${pr.remaining}</p></div>
      `;
      redraw();
    });
  }

  /* ================= FIG 06: HARDWARE & NUMERICAL TRAP LAB ================= */
  function initTraps() {
    const canvas = byId("trap-canvas");
    const subctl = byId("trap-subctl");
    const readout = byId("trap-readout");
    const note = byId("trap-note");

    let tab = 0; // 0 occupancy, 1 race, 2 illusions
    let occBad = false;
    let syncOn = false;
    let illStreaming = false;

    const draw = (ctx, w, h) => {
      const compact = w < 500;
      if (tab === 0) {
        const cfg = occBad ? TRAPS.occupancy.bad : TRAPS.occupancy.good;
        const padX = compact ? 20 : 48;
        const tankW = w - padX * 2;
        const tankY = 58, tankH = 92;

        ctx.font = `600 12px ${FONT_MONO}`;
        ctx.fillStyle = C.ink;
        ctx.fillText("Tesla V100 SM Shared Memory Tank (96 KiB max per SM)", padX, 34);

        // Tank outline
        roundRectPath(ctx, padX, tankY, tankW, tankH, 8);
        ctx.fillStyle = "rgba(15,23,42,0.75)";
        ctx.fill();
        ctx.strokeStyle = C.axis;
        ctx.lineWidth = 1.6;
        ctx.stroke();

        // 48 KiB midpoint dashed marker
        ctx.strokeStyle = "rgba(255,255,255,0.28)";
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(padX + tankW / 2, tankY - 8); ctx.lineTo(padX + tankW / 2, tankY + tankH + 14); ctx.stroke();
        ctx.setLineDash([]);
        ctx.textAlign = "center";
        ctx.font = `500 10.5px ${FONT_MONO}`;
        ctx.fillStyle = C.muted;
        ctx.fillText("48 KiB (2-block cliff)", padX + tankW / 2, tankY + tankH + 26);

        // Block 1
        const b1W = (cfg.smemKiB / 96) * tankW;
        roundRectPath(ctx, padX + 4, tankY + 6, b1W - 8, tankH - 12, 6);
        ctx.fillStyle = "rgba(56,189,248,0.28)";
        ctx.fill();
        ctx.strokeStyle = C.cyan;
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.fillStyle = C.white;
        ctx.font = `600 ${compact ? 11 : 13}px ${FONT_MONO}`;
        ctx.fillText(`Block 1 (${cfg.smemKiB} KiB)`, padX + b1W / 2, tankY + tankH / 2 + 4);

        // Block 2: fits or evicted!
        const b2X = padX + b1W + 4;
        const b2W = b1W - 8;
        if (!occBad) {
          roundRectPath(ctx, b2X, tankY + 6, b2W, tankH - 12, 6);
          ctx.fillStyle = "rgba(52,211,153,0.28)";
          ctx.fill();
          ctx.strokeStyle = C.emerald;
          ctx.lineWidth = 2;
          ctx.stroke();
          ctx.fillStyle = C.emerald;
          ctx.fillText("Block 2 (48 KiB)", b2X + b2W / 2, tankY + tankH / 2 + 4);
        } else {
          const fitW = padX + tankW - b2X - 4;
          roundRectPath(ctx, b2X, tankY + 6, fitW, tankH - 12, 6);
          ctx.fillStyle = "rgba(251,113,133,0.22)";
          ctx.fill();
          ctx.strokeStyle = C.coral;
          ctx.setLineDash([5, 4]);
          ctx.lineWidth = 2;
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = C.coral;
          ctx.font = `700 ${compact ? 10 : 12}px ${FONT_MONO}`;
          ctx.fillText("BLOCK 2 EVICTED!", b2X + fitW / 2, tankY + tankH / 2 + 4);
        }
        ctx.textAlign = "left";
        readout.innerHTML =
          readoutBox("Registers / thread", `${cfg.regs}`, occBad ? "emerald" : "amber") +
          readoutBox("Shared mem / block", `${cfg.smemKiB} KiB`, occBad ? "coral" : "cyan") +
          readoutBox("Resident blocks", `${cfg.blocksPerSM} / SM`, occBad ? "coral" : "emerald") +
          readoutBox("Kernel time", `${cfg.kernelMs.toFixed(3)} ms`, occBad ? "coral" : "emerald");
        note.innerHTML = `<strong>${cfg.label}:</strong> ${cfg.note}`;
        return;
      }

      if (tab === 1) {
        const padL = compact ? 64 : 92, padR = 24, laneH = 44;
        const pw = w - padL - padR;
        const cols = 4;
        const cw = pw / cols;
        const y0 = 62, y1 = 122;

        ctx.font = `600 12px ${FONT_MONO}`;
        ctx.fillStyle = C.ink;
        ctx.fillText("Shared slot s[0] during softmax two-pass reduction", 20, 28);

        ctx.textAlign = "right";
        ctx.fillStyle = C.muted;
        ctx.fillText("Warp 0", padL - 12, y0 + laneH / 2 + 4);
        ctx.fillText("Warp 1", padL - 12, y1 + laneH / 2 + 4);

        const drawSlot = (x, y, col, txt) => {
          roundRectPath(ctx, x + 3, y + 4, cw - 6, laneH - 8, 6);
          ctx.fillStyle = col + "33";
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.6;
          ctx.stroke();
          ctx.textAlign = "center";
          ctx.fillStyle = C.white;
          ctx.font = `600 ${compact ? 10 : 11.5}px ${FONT_MONO}`;
          ctx.fillText(txt, x + cw / 2, y + laneH / 2 + 4);
        };

        drawSlot(padL + 0 * cw, y0, C.cyan, "Read max");
        drawSlot(padL + (syncOn ? 2 : 1) * cw, y0, syncOn ? C.emerald : C.coral, "Write sum");
        drawSlot(padL + 1 * cw, y1, syncOn ? C.cyan : C.coral, "Read max");

        if (syncOn) {
          const bx = padL + 2 * cw;
          ctx.strokeStyle = C.emerald;
          ctx.lineWidth = 2.5;
          ctx.beginPath(); ctx.moveTo(bx, y0 - 8); ctx.lineTo(bx, y1 + laneH + 10); ctx.stroke();
          ctx.textAlign = "center";
          ctx.fillStyle = C.emerald;
          ctx.font = `700 11px ${FONT_MONO}`;
          ctx.fillText("__syncthreads()", bx, y1 + laneH + 26);
        } else {
          ctx.strokeStyle = C.coral;
          ctx.lineWidth = 2;
          ctx.strokeRect(padL + cw + 1, y0 + 2, cw - 2, (y1 + laneH) - y0 - 4);
          ctx.textAlign = "center";
          ctx.fillStyle = C.coral;
          ctx.font = `700 11.5px ${FONT_MONO}`;
          ctx.fillText("▲ RACE: Warp 0 overwrites max while Warp 1 reads it!", padL + 1.5 * cw, y1 + laneH + 26);
        }
        ctx.textAlign = "left";
        readout.innerHTML =
          readoutBox("Status", syncOn ? "Synchronized" : "Data race", syncOn ? "emerald" : "coral") +
          readoutBox("Caught by", "compute-sanitizer --tool racecheck", "cyan") +
          readoutBox("Symptom", "Numeric tests often still passed", "amber");
        note.innerHTML = syncOn
          ? "<strong>Safe:</strong> Adding a single <code>__syncthreads()</code> barrier guarantees both warps finish reading the shared maximum before any warp writes the partial sum."
          : "<strong>Silent hazard:</strong> Because Warp 0 and Warp 1 raced on the same reduction buffer inside our original CUDA baseline, outputs looked valid on many runs until <code>racecheck</code> flagged the overlap.";
        return;
      }

      // Tab 2: Precision vs Streaming stores
      const padL = compact ? 105 : 155, padR = 64, rowH = 54, yTop = 58;
      const pw = w - padL - padR;

      if (!illStreaming) {
        const d = TRAPS.precision.softmax;
        const maxE = 3.4;
        const xOf = v => padL + (v / maxE) * pw;
        ctx.font = `600 12px ${FONT_MONO}`;
        ctx.fillStyle = C.ink;
        ctx.fillText("Normalized error / tolerance (lower is better; > 1.0× rejected)", 20, 28);

        const bars = [
          { lbl: "FP64 refined", val: d.controlError, col: C.emerald },
          { lbl: "Pack15 FP16", val: d.errorRatio, col: C.coral }
        ];
        bars.forEach((b, i) => {
          const y = yTop + i * rowH;
          ctx.textAlign = "right";
          ctx.fillStyle = C.ink;
          ctx.font = `600 12px ${FONT_MONO}`;
          ctx.fillText(b.lbl, padL - 12, y + 22);
          ctx.fillStyle = "rgba(30,41,59,0.5)";
          roundRectPath(ctx, padL, y + 6, pw, 26, 5); ctx.fill();
          ctx.fillStyle = b.col;
          roundRectPath(ctx, padL, y + 6, Math.max(4, xOf(b.val) - padL), 26, 5); ctx.fill();
          ctx.textAlign = "left";
          ctx.fillStyle = C.white;
          ctx.fillText(`${b.val.toFixed(2)}×`, xOf(b.val) + 8, y + 23);
        });
        const tx = xOf(1.0);
        ctx.strokeStyle = C.amber; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(tx, yTop - 8); ctx.lineTo(tx, yTop + rowH * 2 - 4); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = C.amber; ctx.font = `600 10.5px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.fillText("1.0× limit", tx, yTop + rowH * 2 + 12);
        ctx.textAlign = "left";

        readout.innerHTML =
          readoutBox("Core time", "2.023 → 2.007 ms", "cyan") +
          readoutBox("Total w/ refine", "2.433 → 2.449 ms", "coral") +
          readoutBox("v151 grid error", "1.64× limit (FAIL)", "coral");
        note.innerHTML = `<strong>${d.headline}:</strong> ${d.detail}`;
      } else {
        const d = TRAPS.precision.streaming;
        const minV = 14.5, maxV = 16.0;
        const xOf = v => padL + ((v - minV) / (maxV - minV)) * pw;
        ctx.font = `600 12px ${FONT_MONO}`;
        ctx.fillStyle = C.ink;
        ctx.fillText("Full-solver median runtime (zoomed 14.5 – 16.0 ms)", 20, 28);
        const bars = [
          { lbl: "Regular stores", val: d.controlMs, col: C.emerald },
          { lbl: "Streaming stores", val: d.attemptMs, col: C.coral }
        ];
        bars.forEach((b, i) => {
          const y = yTop + i * rowH;
          ctx.textAlign = "right";
          ctx.fillStyle = C.ink;
          ctx.font = `600 12px ${FONT_MONO}`;
          ctx.fillText(b.lbl, padL - 12, y + 22);
          ctx.fillStyle = "rgba(30,41,59,0.5)";
          roundRectPath(ctx, padL, y + 6, pw, 26, 5); ctx.fill();
          ctx.fillStyle = b.col;
          roundRectPath(ctx, padL, y + 6, Math.max(4, xOf(b.val) - padL), 26, 5); ctx.fill();
          ctx.textAlign = "left";
          ctx.fillStyle = C.white;
          ctx.fillText(`${b.val.toFixed(3)} ms`, xOf(b.val) + 8, y + 23);
        });
        readout.innerHTML =
          readoutBox("Regular stores", `${d.controlMs.toFixed(3)} ms`, "emerald") +
          readoutBox("Streaming stores", `${d.attemptMs.toFixed(3)} ms`, "coral") +
          readoutBox("Regression", "+0.525 ms", "coral");
        note.innerHTML = `<strong>${d.headline}:</strong> ${d.detail}`;
      }
    };

    const redraw = bindCanvas(canvas, () => 222, draw);

    function renderSubcontrols() {
      if (tab === 0) {
        subctl.innerHTML = `<div class="seg" id="occ-seg"></div>`;
        makeSeg("occ-seg", ["48 KiB (2 blks)", "64 KiB (1 blk)"], occBad ? 1 : 0, i => { occBad = i === 1; redraw(); });
      } else if (tab === 1) {
        subctl.innerHTML = `<label class="check-pill"><input id="race-chk" type="checkbox" ${syncOn ? "checked" : ""}> Add __syncthreads()</label>`;
        byId("race-chk").addEventListener("change", e => { syncOn = e.target.checked; redraw(); });
      } else {
        subctl.innerHTML = `<div class="seg" id="ill-seg"></div>`;
        makeSeg("ill-seg", ["Pack15 Softmax", "Streaming Stores"], illStreaming ? 1 : 0, i => { illStreaming = i === 1; redraw(); });
      }
    }

    makeSeg("trap-tabs", ["1. Occupancy Cliff", "2. Silent Warp Race", "3. Precision & Cache"], 0, idx => {
      tab = idx;
      renderSubcontrols();
      redraw();
    });
  }

  /* ================= FIG 07: PERFORMANCE ARC SVG ================= */
  function initArc() {
    const host = byId("arc-plot");
    const detail = byId("arc-detail");
    const idxEl = byId("arc-idx");
    const scaleTag = byId("arc-scale-tag");
    const prevBtn = byId("arc-prev");
    const nextBtn = byId("arc-next");

    let view = 0; // 0 = Breakthroughs (log), 1 = GPU Iteration (linear V1..v155)
    let activeIdx = 0;

    function currentList() {
      if (view === 0) return MILESTONES.filter(m => m.major);
      return MILESTONES.slice(2); // CUDA -> v155
    }

    function render() {
      const list = currentList();
      activeIdx = Math.max(0, Math.min(list.length - 1, activeIdx));
      const W = 760, H = 260;
      const padL = 56, padR = 26, padT = 26, padB = 42;
      const pw = W - padL - padR, ph = H - padT - padB;

      const xOf = i => padL + (list.length === 1 ? pw / 2 : (i / (list.length - 1)) * pw);
      let yOf, ticks;
      if (view === 0) {
        const minL = Math.log10(10), maxL = Math.log10(60000);
        yOf = ms => padT + ((maxL - Math.log10(ms)) / (maxL - minL)) * ph;
        ticks = [[10, "10 ms"], [100, "100 ms"], [1000, "1 s"], [10000, "10 s"]];
        scaleTag.textContent = "Log Scale · 44.3 s → 14.68 ms";
      } else {
        const maxV = 100;
        yOf = ms => padT + ((maxV - Math.min(maxV, ms)) / maxV) * ph;
        ticks = [[0, "0"], [25, "25 ms"], [50, "50 ms"], [75, "75 ms"], [100, "100 ms"]];
        scaleTag.textContent = "Linear Scale · CUDA → v155";
      }

      const gridSvg = ticks.map(([v, lbl]) => {
        const y = yOf(v);
        return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(148,163,184,0.14)" stroke-width="1"/>
          <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#93a4be" font-family="JetBrains Mono, monospace" font-size="11">${lbl}</text>`;
      }).join("");

      const passPts = list.map((m, i) => ({ m, x: xOf(i), y: yOf(m.ms) })).filter(p => p.m.passed);
      const pathD = passPts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");

      const refY = yOf(PR10_BENCHMARK.ms);
      const refLine = `<line x1="${padL}" y1="${refY}" x2="${W - padR}" y2="${refY}" stroke="${C.emerald}" stroke-width="1.2" stroke-dasharray="5 4" opacity="0.8"/>
        <text x="${padL + 8}" y="${refY - 6}" text-anchor="start" fill="${C.emerald}" font-family="JetBrains Mono, monospace" font-size="10.5">PR #10 (#1): 13.02 ms</text>`;

      const keyLinearLabels = new Set(["CUDA", "V2", "V4", "V6", "V8", "v88", "v151", "v155"]);
      const keyLinearIndices = list.map((m, i) => keyLinearLabels.has(m.name) ? i : -1).filter(i => i >= 0);

      const marks = list.map((m, i) => {
        const x = xOf(i), y = yOf(m.ms);
        const isSel = i === activeIdx;
        const nearKey = view === 1 && !keyLinearLabels.has(m.name) && keyLinearIndices.some(ki => Math.abs(ki - i) === 1);
        const showLbl = view === 0 ? true : (keyLinearLabels.has(m.name) || (isSel && !nearKey));
        const xLbl = showLbl ? `<text x="${x}" y="${H - 14}" text-anchor="middle" fill="${isSel ? "#ffffff" : "#93a4be"}" font-family="JetBrains Mono, monospace" font-size="${isSel ? 11.5 : 10}">${m.name}</text>` : "";
        if (!m.passed) {
          const s = isSel ? 7 : 5;
          return `<g class="arc-dot" data-i="${i}" role="button" tabindex="0" aria-label="${m.name} ${fmtMs(m.ms)} failed">
            ${isSel ? `<circle cx="${x}" cy="${y}" r="12" fill="rgba(251,113,133,0.22)"/>` : ""}
            <path d="M${x - s},${y - s} L${x + s},${y + s} M${x + s},${y - s} L${x - s},${y + s}" stroke="${C.coral}" stroke-width="${isSel ? 3 : 2.2}"/>
            ${xLbl}
          </g>`;
        }
        return `<g class="arc-dot" data-i="${i}" role="button" tabindex="0" aria-label="${m.name} ${fmtMs(m.ms)} passed">
          ${isSel ? `<circle cx="${x}" cy="${y}" r="11" fill="rgba(56,189,248,0.22)"/>` : ""}
          <circle cx="${x}" cy="${y}" r="${isSel ? 5.5 : 4}" fill="${isSel ? C.cyan : "#0d1322"}" stroke="${C.cyan}" stroke-width="2"/>
          ${xLbl}
        </g>`;
      }).join("");

      host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Performance trajectory chart">
        ${gridSvg}
        ${refLine}
        <path d="${pathD}" fill="none" stroke="${C.cyan}" stroke-width="2.2" stroke-linejoin="round"/>
        ${marks}
      </svg>`;

      host.querySelectorAll(".arc-dot").forEach(el => {
        el.addEventListener("click", () => { activeIdx = Number(el.dataset.i); render(); });
        el.addEventListener("keydown", e => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); activeIdx = Number(el.dataset.i); render(); }
        });
      });

      const cur = list[activeIdx];
      idxEl.textContent = `${activeIdx + 1} / ${list.length}`;
      prevBtn.disabled = activeIdx === 0;
      nextBtn.disabled = activeIdx === list.length - 1;
      detail.innerHTML = `
        <div class="arc-detail-main">
          <div class="arc-meta">
            <span class="arc-name">${cur.name}</span>
            <span class="arc-ms">${fmtMs(cur.ms)}</span>
            <span class="arc-badge ${cur.passed ? "pass" : "fail"}">${cur.passed ? cur.wall : `Rejected · ${cur.errRatio.toFixed(2)}× tol`}</span>
          </div>
          <p class="arc-desc">${cur.note}</p>
        </div>
      `;
    }

    makeSeg("arc-views", ["Breakthroughs (Log)", "All GPU Builds (Linear)"], 0, idx => {
      view = idx;
      activeIdx = currentList().length - 1;
      render();
    });
    prevBtn.addEventListener("click", () => { if (activeIdx > 0) { activeIdx--; render(); } });
    nextBtn.addEventListener("click", () => { const n = currentList().length; if (activeIdx < n - 1) { activeIdx++; render(); } });
  }

  initProgressAndNav();
  initHardwareTiers();
  initHero();
  initWalls();
  initAttention();
  initLightCone();
  initReaction();
  initPipeline();
  initCommunity();
  initTraps();
  initArc();
})();
