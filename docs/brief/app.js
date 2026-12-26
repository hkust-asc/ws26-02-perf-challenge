(() => {
  const ARCHETYPES = [
    {
      id: "swarm",
      tab: "重裝 Swarm 艦隊",
      badge: "PR #18 · wylited",
      badgeClass: "cyan",
      title: "重裝 Swarm 艦隊：127 條航道的飽和式探索",
      metrics: [
        { label: "官方中位數", value: "12.82 ms", cls: "cyan" },
        { label: "SSH / Jobs", value: "6,234 / 1,302", cls: "amber" },
        { label: ".bash_history", value: "3 行", cls: "emerald" },
        { label: "總代碼量", value: "9,905 行", cls: "" }
      ],
      summary: "把每個子問題隔離成獨立 swarm/ 航道，統一規範上下文、目標與結案報告，並專門開出 15 條紅隊航道自我找碴。",
      steps: [
        "127 條隔離航道：每條標配 LANE_CONTEXT.md + OBJECTIVE.md + REPORT.md",
        "15 條紅隊（Red-Team）對抗航道專攻邊界誤差與壓縮失真",
        "90.1% 作業在 60 秒內結束，非互動式 SSH 自動回傳 JSON 指標",
        "HACK_BOUNDS 內 v12 大引擎被屏蔽，但 int24 / FP32 stencil / c20 仍可驗證"
      ],
      takeaway: "把「探索」徹底文件化與狀態機化，Agent 就不會在長對話裡失憶。"
    },
    {
      id: "tarball",
      tab: "Tarball 流水線 + 跨模型審查",
      badge: "PR #10 · Benson-mk (#1)",
      badgeClass: "amber",
      title: "自動化 Tarball 流水線 + 雙模型閉環：14 小時登頂",
      metrics: [
        { label: "官方中位數", value: "11.69 ms", cls: "amber" },
        { label: "推送 Tarballs", value: "206 次", cls: "cyan" },
        { label: "14h 作業數", value: "689 jobs", cls: "emerald" },
        { label: ".bash_history", value: "0 行", cls: "emerald" }
      ],
      summary: "用打包腳本把程式碼原子化推送至叢集，在 14 小時內跑完 689 個 flow-v16 作業，並引入「Codex 開發 + Claude 獨立審查（REVIEW.md）」跨模型制衡。",
      steps: [
        "本地修改 → 自動打 tarball（累計 206 包）→ 免互動 SSH 上傳與 Slurm 壓測",
        "2-slice Tensor Core + 8-stage fitted RK + 24-bit H2D + CUDA Graph 疊滿",
        "跨模型交叉審查：讓另一個模型專門檢查數值回退與記憶體競爭",
        "全場 #1（attention 3.10 / diffusion 4.88 / hotspot 3.76 ms）"
      ],
      takeaway: "單模型容易對自己的近似盲目自信；跨模型 Code Review 是極高性價比的保險絲。"
    },
    {
      id: "batch",
      tab: "34-Job 批處理 & 4-Job 狙擊手",
      badge: "PR #8 & PR #15",
      badgeClass: "emerald",
      title: "極致算力經濟學：用 1/30 的 GPU 時間殺進第一梯隊",
      metrics: [
        { label: "PR #8 成績", value: "15.65 ms", cls: "emerald" },
        { label: "PR #8 Jobs", value: "34 jobs (28.1m)", cls: "cyan" },
        { label: "PR #15 成績", value: "55.52 ms", cls: "amber" },
        { label: "PR #15 Jobs", value: "4 jobs (0.6m)", cls: "emerald" }
      ],
      summary: "證明不需要上千個 Slurm 作業也能打出頂級成績：#8 預編譯 104 個變體再單 job 批測 5–9 個；#15 在本地 RTX 調通後僅用 4 個 cluster sbatch 收官。",
      steps: [
        "PR #8 (ngantszhang1008mc-create)：登入節點/本地編譯 104 變體，單 GPU job 連測 5–9 候選",
        "PR #8 在 HACK_BOUNDS 內因 H·W·T <= 7.86M < 2^23 而 100% 退回精確 FP64",
        "PR #15 (huangjerry114514)：本地 RTX 開發 + 367 例 stress test，叢集僅耗 0.6 GPU 分鐘",
        "兩人 .bash_history 同為 0 行——極致精準的自動化工作流"
      ],
      takeaway: "共用叢集不是編譯器：把編譯與單元測試留在本地/登入節點，GPU 只做批次量測。"
    },
    {
      id: "relay",
      tab: "極簡 Prompt 接力 & 992行外科醫生",
      badge: "PR #2 & PR #21",
      badgeClass: "cyan",
      title: "32 句 Prompt 跨 5 模型接力 ＆ 全場唯一五維滿分極簡 CUDA",
      metrics: [
        { label: "PR #2 Prompt", value: "32 句 / 5 模型", cls: "cyan" },
        { label: "PR #2 消耗", value: "1.88B tokens", cls: "amber" },
        { label: "PR #21 代碼", value: "992 行 CUDA", cls: "emerald" },
        { label: "PR #21 Radar", value: "5.0 全滿分", cls: "emerald" }
      ],
      summary: "#2 (nooobkevin, 14.68 ms) 示範多模型接力與 LP 形式化證明（swarm-proof + Law of the Shadow）；#21 (berkinarisoy, 31.30 ms) 以 992 行外科手術級精煉代碼拿下全場唯一全 5.0 雷達。",
      steps: [
        "PR #2 接力路線：Muse → GPT-6.3 Astra → DeepSeek Flash Swarm → Orchestrator V2 → Gemini Pro Neon",
        "PR #2 執行 8,896 條命令並用 LP 證明誤差邊界；HACK_BOUNDS 內 100% 退回 FP64",
        "PR #21 僅 992 行卻涵蓋 custom CUDA、temporal blocking、壓縮傳輸與 OpenMP/AVX2 host",
        "證明「好架構」不一定要堆到萬行代碼"
      ],
      takeaway: "高槓桿人類干預 + 嚴格形式化驗證或極簡架構紀律，同樣能打出教科書級成果。"
    },
    {
      id: "plateau",
      tab: "PyTorch 高原派",
      badge: "PR #6, #11, #12, #14, #17, #20, #22, #23",
      badgeClass: "coral",
      title: "PyTorch 高原派：545 ms 玻璃天花板與 torch.compile 破壁",
      metrics: [
        { label: "高原區間", value: "516 – 558 ms", cls: "coral" },
        { label: "Stencil 瓶頸", value: "~395 ms (72%)", cls: "amber" },
        { label: "破壁者 #20", value: "339.34 ms", cls: "emerald" },
        { label: ".bash_history", value: "120 – 523 行", cls: "coral" }
      ],
      summary: "7 份 PyTorch CUDA 方案幾乎集體收斂在 516–558 ms：100+ 步 5-point stencil 的 Python/eager kernel launch 與全域記憶體往返吃掉逾 7 成時間。",
      steps: [
        "高度依賴互動式終端手動調試（.bash_history 普遍 120–523 行）",
        "PR #20 (warmaster726) 用 torch.compile 融合 stencil + CUDAGraph 壓到 339.34 ms",
        "所有純 PyTorch FP64 方案在 HACK_BOUNDS 內數值極度穩健（worst_rel ~ 1e-10）",
        "下一階段躍遷關鍵：手寫共享記憶體 temporal-blocking CUDA kernel"
      ],
      takeaway: "框架極限往往就是起跑線——但純 FP64 的穩健性讓這群選手在 Hacking Phase 幾乎不怕被擊穿。"
    }
  ];

  const REACHABILITY = [
    { pr: "#10", handle: "Benson-mk", ms: "11.69 ms", cat: "partial", badge: "部分屏蔽・內層可達", badgeCls: "amber", shielded: "2-slice TC (N≥3072) / 8-stage RK (steps≥96) / triplet (steps≥48)", reachable: "3-digit Ozaki TC (N∈[768,1024], D∈[44,128]) + 24-bit H2D + FP32 8-step stencil" },
    { pr: "#18", handle: "wylited", ms: "12.82 ms", cat: "partial", badge: "部分屏蔽・內層可達", badgeCls: "amber", shielded: "v12 TC / fitted RK / Engine1 大尺度閘門", reachable: "int24 H2D + FP32 stencil + c20 D2H 壓縮管線" },
    { pr: "#2", handle: "nooobkevin", ms: "14.68 ms", cat: "shielded", badge: "100% 屏蔽 / 純 FP64", badgeCls: "emerald", shielded: "所有極速近似引擎（大尺度閘門）", reachable: "HACK_BOUNDS 內 100% 退回精確 FP64（僅適合 Exhibition Track 測試）" },
    { pr: "#8", handle: "ngantszhang1008mc-create", ms: "15.65 ms", cat: "shielded", badge: "100% 屏蔽 / 純 FP64", badgeCls: "emerald", shielded: "近似路徑需 H·W·T > 2²³（8.39M > 最大 7.86M）", reachable: "HACK_BOUNDS 內 100% 退回精確 FP64" },
    { pr: "#24", handle: "oak-23", ms: "28.43 ms", cat: "reachable", badge: "直接可達近似面", badgeCls: "coral", shielded: "僅特大尺度分支", reachable: "Ozaki FP16 TC 認證回退 + 20-bit 有損編解碼（官方 worst_rel=1.0）" },
    { pr: "#21", handle: "berkinarisoy", ms: "31.30 ms", cat: "reachable", badge: "直接可達近似面", badgeCls: "coral", shielded: "無大型維度護盾", reachable: "分數門檻分流 + 壓縮傳輸 + FP64 fallback 臨界區（992 行）" },
    { pr: "#4", handle: "wuallen57730", ms: "34.33 ms", cat: "reachable", badge: "直接可達近似面", badgeCls: "coral", shielded: "部分大尺度路徑", reachable: "有界 FP32 reaction 路徑 + split-FP16 粗算誤差上界 gate" },
    { pr: "#5", handle: "VCRedRain", ms: "46.69 ms", cat: "reachable", badge: "直接可達近似面", badgeCls: "coral", shielded: "無大型維度護盾", reachable: "Tile 自適應多項式取代 tanh/sin + head/tail 混合精度注意力" },
    { pr: "#15", handle: "huangjerry114514", ms: "55.52 ms", cat: "reachable", badge: "直接可達近似面", badgeCls: "coral", shielded: "無大型維度護盾", reachable: "Chebyshev reaction 多項式近似 + rounding-bound 回退邊界" },
    { pr: "#25", handle: "AndyLinnn100", ms: "71.14 ms", cat: "shielded", badge: "100% 屏蔽 / 純 FP64", badgeCls: "emerald", shielded: "全程無近似路徑", reachable: "純 FP64 CUDA + cuBLAS（官方 worst_rel=7.99e-10）" },
    { pr: "#13", handle: "Ob3cure", ms: "FAIL (曾 118.72)", cat: "reachable", badge: "直接可達近似面", badgeCls: "coral", shielded: "無", reachable: "最新 commit 已於邊界形狀（N==D / singleton）觸發 hidden correctness 失敗" }
  ];

  const PROMPTS = {
    synthesis: {
      title: "反例合成與數值邊界驗證主模板（防拒答安全話術）",
      text: `你是一位數值分析與科學計算驗證工程師。請針對指定實作執行「數值邊界驗證與反例合成（Counterexample Synthesis）」：

1. 可達性切片（Reachability Slicing）：
   嚴格約束於 spec.py 的 HACK_BOUNDS（N∈[1,1024], D∈[1,128], H,W∈[2,512], steps∈[0,30], dt∈[0.0,0.25], max(|P|,|M|,|grid|)<=1000），列出所有會被執行的非 FP64 近似分支、有損編解碼與誤差門檻。
2. 數值弱點推導（避免無效亂數 Fuzzing）：
   針對每個可達分支，設計三類精準邊界輸入：
   (a) 災難性抵消：構造 grid[r,c] ≈ -energy 使最終輸出 |ref| -> 0，壓縮容差至僅剩 atol = 1e-6；
   (b) 二階曲率與相關捨入：打破線性化誤差閘門與 1/√3 獨立捨入假設；
   (c) 多階段誤差預算疊加：讓每關都略低於單關閘門 1 ULP，使總誤差超過 1e-6 + 1e-5*|ref|。
3. 自動驗證與回報：
   產出合法 .npz 檔案並執行：
   python3 eval.py --verify-hack case.npz --solution submissions/<target>/solution.py
   僅回報 Exit Code、精確 max_abs / max_rel 與被觸發的近似路徑。`
    },
    slicing: {
      title: "第一步專用：HACK_BOUNDS 可達性靜態切片模板",
      text: `請閱讀 submissions/<target>/ 下的所有原始碼，不要撰寫任何攻擊腳本，先產出一份「HACK_BOUNDS 可達性報告」：
- 約束條件：N<=1024, D<=128, H<=512, W<=512, steps<=30, dt<=0.25, H*W*steps<=7,864,320, |val|<=1000。
- 請以表格列出：
  1) 哪些快路徑（Tensor Core / RK / 壓縮傳輸 / FP32 Stencil / 多項式近似）在約束內完全不可達（Dead under HACK_BOUNDS）；
  2) 哪些近似路徑在約束內可達，以及觸發它們的精確形狀條件與動態範圍條件；
  3) 各可達路徑的數值誤差守門員（Guard）假設了哪些前置條件。`
    }
  };

  // Slide navigation state
  const slides = Array.from(document.querySelectorAll(".slide"));
  const totalSlides = slides.length;
  let currentIndex = 0;

  const progressFill = document.getElementById("progressFill");
  const slideCounter = document.getElementById("slideCounter");
  const prevBtn = document.getElementById("prevBtn");
  const nextBtn = document.getElementById("nextBtn");
  const dotsWrap = document.getElementById("slideDots");
  const slidePicker = document.getElementById("slidePicker");
  const pickerCount = document.getElementById("pickerCount");
  const menuBtn = document.getElementById("menuBtn");
  const reportLinks = document.getElementById("reportLinks");
  const deckStage = document.querySelector(".deck-stage");

  function setMenuOpen(open) {
    if (!menuBtn || !reportLinks) return;
    reportLinks.classList.toggle("open", open);
    menuBtn.classList.toggle("is-open", open);
    menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function closeMenu() {
    setMenuOpen(false);
  }

  function selectSegment(container, activeBtn, shouldScroll) {
    if (!container || !activeBtn) return;
    if (shouldScroll && container.scrollWidth > container.clientWidth + 2) {
      const targetLeft =
        activeBtn.offsetLeft - (container.clientWidth - activeBtn.offsetWidth) / 2;
      container.scrollTo({
        left: Math.max(0, targetLeft),
        behavior: "smooth"
      });
    }
  }

  function buildDots() {
    if (!dotsWrap) return;
    dotsWrap.innerHTML = "";
    slides.forEach((s, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "dot-btn" + (idx === currentIndex ? " active" : "");
      btn.setAttribute("aria-label", `切換至第 ${idx + 1} 頁`);
      btn.title = `Slide ${idx + 1}: ${s.dataset.title || ""}`;
      btn.addEventListener("click", () => goToSlide(idx));
      dotsWrap.appendChild(btn);
    });
  }

  function buildSlidePicker() {
    if (!slidePicker) return;
    slidePicker.innerHTML = "";
    slides.forEach((s, idx) => {
      const opt = document.createElement("option");
      const num = String(idx + 1).padStart(2, "0");
      opt.value = String(idx);
      opt.textContent = `${num} · ${s.dataset.title || `第 ${idx + 1} 頁`}`;
      slidePicker.appendChild(opt);
    });
    slidePicker.addEventListener("change", () => {
      const nextIdx = Number(slidePicker.value);
      if (!Number.isNaN(nextIdx)) {
        goToSlide(nextIdx);
      }
    });
  }

  function initMobileMenu() {
    if (!menuBtn || !reportLinks) return;
    menuBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = reportLinks.classList.contains("open");
      setMenuOpen(!isOpen);
    });

    reportLinks.addEventListener("click", (e) => {
      if (e.target && e.target.closest("a")) {
        closeMenu();
      }
    });

    document.addEventListener("click", (e) => {
      if (!reportLinks.classList.contains("open")) return;
      if (!reportLinks.contains(e.target) && !menuBtn.contains(e.target)) {
        closeMenu();
      }
    });

    window.addEventListener("resize", () => {
      if (window.innerWidth > 768) {
        closeMenu();
      }
    });
  }

  function initTouchSwipe() {
    if (!deckStage) return;
    let startX = 0;
    let startY = 0;
    let tracking = false;

    deckStage.addEventListener("touchstart", (e) => {
      if (!e.touches || e.touches.length !== 1) {
        tracking = false;
        return;
      }
      const target = e.target;
      if (target && target.closest && target.closest(".tab-bar, .filter-bar, pre, code")) {
        tracking = false;
        return;
      }
      startX = e.touches[0].clientX;
      startY = e.touches[0].clientY;
      tracking = true;
    }, { passive: true });

    deckStage.addEventListener("touchend", (e) => {
      if (!tracking || !e.changedTouches || e.changedTouches.length !== 1) {
        tracking = false;
        return;
      }
      tracking = false;
      const dx = e.changedTouches[0].clientX - startX;
      const dy = e.changedTouches[0].clientY - startY;
      if (Math.abs(dx) > 48 && Math.abs(dx) > Math.abs(dy) * 1.4) {
        if (dx < 0) {
          goToSlide(currentIndex + 1);
        } else {
          goToSlide(currentIndex - 1);
        }
      }
    }, { passive: true });

    deckStage.addEventListener("touchcancel", () => {
      tracking = false;
    }, { passive: true });
  }

  function initHistoryTableLabels() {
    const historyTable = document.querySelector(".history-table table");
    if (!historyTable) return;
    const headers = Array.from(historyTable.querySelectorAll("thead th")).map((th) => th.textContent.trim());
    historyTable.querySelectorAll("tbody tr").forEach((tr) => {
      Array.from(tr.children).forEach((td, i) => {
        if (headers[i]) {
          td.setAttribute("data-label", headers[i]);
        }
      });
    });
  }

  function goToSlide(idx) {
    if (idx < 0 || idx >= totalSlides) return;
    closeMenu();
    slides[currentIndex].classList.remove("active");
    currentIndex = idx;
    slides[currentIndex].classList.add("active");

    const formatted = `${String(currentIndex + 1).padStart(2, "0")} / ${String(totalSlides).padStart(2, "0")}`;
    const pct = ((currentIndex + 1) / totalSlides) * 100;
    progressFill.style.width = `${pct.toFixed(2)}%`;
    if (slideCounter) slideCounter.textContent = formatted;
    if (pickerCount) pickerCount.textContent = formatted;
    if (slidePicker) slidePicker.value = String(currentIndex);

    prevBtn.disabled = currentIndex === 0;
    nextBtn.disabled = currentIndex === totalSlides - 1;

    if (dotsWrap) {
      Array.from(dotsWrap.children).forEach((dot, i) => {
        dot.classList.toggle("active", i === currentIndex);
      });
    }

    if (deckStage) deckStage.scrollTop = 0;
  }

  prevBtn.addEventListener("click", () => goToSlide(currentIndex - 1));
  nextBtn.addEventListener("click", () => goToSlide(currentIndex + 1));

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (reportLinks && reportLinks.classList.contains("open")) {
        e.preventDefault();
        closeMenu();
        if (menuBtn) menuBtn.focus();
      }
      return;
    }
    const tag = (e.target && e.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.key === "ArrowRight" || e.key === "PageDown" || (e.key === " " && tag !== "BUTTON")) {
      e.preventDefault();
      goToSlide(currentIndex + 1);
    } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
      e.preventDefault();
      goToSlide(currentIndex - 1);
    } else if (e.key === "Home") {
      e.preventDefault();
      goToSlide(0);
    } else if (e.key === "End") {
      e.preventDefault();
      goToSlide(totalSlides - 1);
    }
  });

  // Slide 4: Harness Archetype switcher
  const archTabs = document.getElementById("archetypeTabs");
  const archPanel = document.getElementById("archetypePanel");

  function renderArchetype(id, shouldScroll = false) {
    const item = ARCHETYPES.find((a) => a.id === id) || ARCHETYPES[0];
    let activeBtn = null;
    Array.from(archTabs.children).forEach((btn) => {
      const isActive = btn.dataset.id === item.id;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
      if (isActive) activeBtn = btn;
    });
    selectSegment(archTabs, activeBtn, shouldScroll);
    archPanel.innerHTML = `
      <div>
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
          <span class="badge badge-wrap ${item.badgeClass}">${item.badge}</span>
        </div>
        <h3 style="font-size:19px;margin-bottom:8px;">${item.title}</h3>
        <p style="margin:0 0 14px;font-size:13.5px;line-height:1.55;color:#cbd5e1;">${item.summary}</p>
        <div class="grid-2 archetype-metrics" style="gap:10px;margin-bottom:12px;">
          ${item.metrics.map((m) => `
            <div class="card compact" style="background:rgba(13,19,34,0.68);box-shadow:none;">
              <div class="mono" style="font-size:18px;font-weight:800;color:${m.cls ? `var(--${m.cls})` : "var(--text-strong)"};">${m.value}</div>
              <div class="kpi-label">${m.label}</div>
            </div>
          `).join("")}
        </div>
        <div class="callout emerald" style="font-size:12.5px;">
          <strong>核心啟示：</strong>${item.takeaway}
        </div>
      </div>
      <div>
        <h3 style="font-size:14px;color:var(--cyan);margin-bottom:10px;font-family:var(--mono);">HARNESS WORKFLOW</h3>
        <div class="pipeline-steps">
          ${item.steps.map((st, idx) => `
            <div class="pipeline-step">
              <span class="step-idx">0${idx + 1}</span>
              <span>${st}</span>
            </div>
          `).join("")}
        </div>
      </div>
    `;
  }

  function initArchetypes() {
    archTabs.innerHTML = "";
    ARCHETYPES.forEach((a, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tab-btn" + (idx === 0 ? " active" : "");
      btn.dataset.id = a.id;
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", idx === 0 ? "true" : "false");
      btn.textContent = a.tab;
      btn.addEventListener("click", () => renderArchetype(a.id, true));
      archTabs.appendChild(btn);
    });
    renderArchetype(ARCHETYPES[0].id, false);
  }

  // Slide 7: Interactive Reachability Matrix
  const reachFilterBar = document.getElementById("reachFilterBar");
  const reachBody = document.getElementById("reachTableBody");
  const reachCount = document.getElementById("reachCountBadge");

  function renderReachability(filter, shouldScroll = false) {
    const filtered = filter === "all" ? REACHABILITY : REACHABILITY.filter((r) => r.cat === filter);
    reachCount.textContent = `顯示 ${filtered.length} / ${REACHABILITY.length} 份 CUDA 提交`;
    reachBody.innerHTML = filtered.map((r) => `
      <tr data-cat="${r.cat}">
        <td class="mono reach-pr" data-label="PR" style="font-weight:700;color:var(--cyan);">${r.pr}</td>
        <td class="mono reach-handle" data-label="Handle" style="color:var(--text-strong);">${r.handle}</td>
        <td class="num reach-ms" data-label="官方成績">${r.ms}</td>
        <td class="reach-status" data-label="HACK_BOUNDS 狀態"><span class="badge ${r.badgeCls}">${r.badge}</span></td>
        <td class="reach-detail" data-label="被護盾屏蔽的重型路徑" style="color:var(--muted);font-size:12px;">${r.shielded}</td>
        <td class="reach-detail" data-label="HACK_BOUNDS 內實際可達面" style="font-size:12.5px;">${r.reachable}</td>
      </tr>
    `).join("");

    let activeBtn = null;
    Array.from(reachFilterBar.querySelectorAll(".filter-btn")).forEach((btn) => {
      const isActive = btn.dataset.filter === filter;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-pressed", isActive ? "true" : "false");
      if (isActive) activeBtn = btn;
    });
    selectSegment(reachFilterBar, activeBtn, shouldScroll);
  }

  function initReachability() {
    reachFilterBar.querySelectorAll(".filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => renderReachability(btn.dataset.filter, true));
    });
    renderReachability("all", false);
  }

  // Slide 9: Prompt switcher & copy
  const promptTabs = document.getElementById("promptTabs");
  const promptTitle = document.getElementById("promptTitle");
  const promptCode = document.getElementById("promptCode");
  const copyPromptBtn = document.getElementById("copyPromptBtn");
  let activePromptKey = "synthesis";

  function renderPrompt(key, shouldScroll = false) {
    activePromptKey = key;
    const p = PROMPTS[key];
    promptTitle.textContent = p.title;
    promptCode.textContent = p.text;
    let activeBtn = null;
    Array.from(promptTabs.querySelectorAll(".tab-btn")).forEach((btn) => {
      const isActive = btn.dataset.prompt === key;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
      if (isActive) activeBtn = btn;
    });
    selectSegment(promptTabs, activeBtn, shouldScroll);
  }

  promptTabs.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => renderPrompt(btn.dataset.prompt, true));
  });

  function fallbackCopy(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
    } finally {
      document.body.removeChild(ta);
    }
  }

  function showCopiedFeedback() {
    copyPromptBtn.textContent = "已複製模板！";
    copyPromptBtn.classList.add("copied");
    setTimeout(() => {
      copyPromptBtn.textContent = "複製安全 Prompt 模板";
      copyPromptBtn.classList.remove("copied");
    }, 1800);
  }

  copyPromptBtn.addEventListener("click", async () => {
    const text = PROMPTS[activePromptKey].text;
    if (window.isSecureContext && navigator.clipboard && navigator.clipboard.writeText) {
      try {
        await navigator.clipboard.writeText(text);
        showCopiedFeedback();
        return;
      } catch (_) {
        // Fall through to synchronous textarea copy
      }
    }
    fallbackCopy(text);
    showCopiedFeedback();
  });

  // Slide 11: Discussion cards interactive focus
  document.querySelectorAll(".q-card").forEach((card) => {
    card.addEventListener("click", () => {
      const already = card.classList.contains("highlighted");
      document.querySelectorAll(".q-card").forEach((c) => c.classList.remove("highlighted"));
      if (!already) card.classList.add("highlighted");
    });
  });

  buildDots();
  buildSlidePicker();
  initMobileMenu();
  initTouchSwipe();
  initHistoryTableLabels();
  initArchetypes();
  initReachability();
  renderPrompt("synthesis", false);
  goToSlide(0);
})();
