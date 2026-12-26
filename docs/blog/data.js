const HARDWARE_TIERS = [
  { id: "pcie", label: "PCIe Gen3 ×16", value: "~12 GB/s", ratio: 0.013, color: "#fb7185", note: "Host-to-device wire. One 33.6 MB FP64 grid takes ~2.8 ms one way." },
  { id: "hbm", label: "HBM2 Memory", value: "900 GB/s", ratio: 0.064, color: "#f59e0b", note: "Off-chip VRAM. Fast compared to PCIe, yet 15× slower than on-chip SRAM." },
  { id: "sram", label: "Shared Mem / Regs", value: "~14+ TB/s", ratio: 1.0, color: "#38bdf8", note: "96 KiB configurable SMEM + registers per SM. Reuse here erases memory stalls." },
  { id: "fp64", label: "FP64 Cores", value: "7 TFLOPS", ratio: 0.0625, color: "#a78bfa", note: "Native IEEE-754 double precision — exact, but 16× slower than Tensor Cores." },
  { id: "tc", label: "FP16 Tensor Cores", value: "112 TFLOPS", ratio: 1.0, color: "#34d399", note: "Volta m8n8k4 matrix pipes. Huge throughput, but only 10 bits of mantissa." }
];

const NAIVE_WALLS = [
  {
    id: "attention",
    name: "Attention",
    equation: "S = (PM)Pᵀ / √D  →  softmax(S)P  →  ‖Uᵢ‖²",
    bottleneck: "HBM2 Capacity & Bandwidth",
    color: "#f59e0b",
    pipe: "hbm",
    intensity: "Low when materialized",
    traffic: "1.6 GiB intermediate (N = 10,240)",
    why: "Forming the full N × N score and weight matrices forces the GPU to write and re-read hundreds of millions of doubles from HBM2 — even though we only need a single energy scalar per particle.",
    decomp: "Online tiled softmax keeps tiles in SRAM, reuses P as both K and V, runs split-FP16 Tensor Cores for the tail, and refines only peak candidates in FP64.",
    hotspotPipe: "hbm"
  },
  {
    id: "scatter",
    name: "Scatter-Add",
    equation: "grid[rᵢ, cᵢ] += energy[i]",
    bottleneck: "Atomic Contention",
    color: "#fb7185",
    pipe: "hbm",
    intensity: "1 FLOP per random write",
    traffic: "8,192 updates → 6 hot cells",
    why: "On the Hotspot workload, thousands of particles collide on six grid cells. Uncoordinated FP64 atomicAdd operations serialize behind the same L2 memory lines while the rest of the chip sits idle.",
    decomp: "Keep the scatter inside the reverse-band upload schedule and preserve every FP64 addition without sacrificing accuracy; the heavy attention pass already overlaps the surrounding transfer window.",
    hotspotPipe: "l2"
  },
  {
    id: "diffusion",
    name: "Periodic Diffusion",
    equation: "u⁺ = u + dt · (0.2 Δ₅u − 0.1 tanh(u) + 0.05 sin(u))",
    bottleneck: "HBM2 Round-Trips & SFU",
    color: "#38bdf8",
    pipe: "sfu",
    intensity: "~5 ops / cell / step",
    traffic: "160 full grid reads & writes",
    why: "Every single time step loads the whole 2,048 × 2,048 grid, adds four neighbors, calls two slow transcendental functions (tanh and sin), and writes the entire grid back out — 160 times in a row.",
    decomp: "Temporal blocking advances 8 steps inside shared memory and warp-shuffle registers (160 passes → 20). Canceling tanh's complex poles replaces both transcendentals with a deg-4/4 rational FMA.",
    hotspotPipe: "sfu"
  },
  {
    id: "pcie",
    name: "PCIe Transfer",
    equation: "host float64  ⇄  device memory",
    bottleneck: "PCIe Gen3 ×16 Wire",
    color: "#fb7185",
    pipe: "pcie",
    intensity: "0 FLOPs (pure copy)",
    traffic: "33.6 MB in + 33.6 MB out (FP64)",
    why: "Every upload, download, and synchronization sits inside the timed call. Once GPU kernels drop to a few milliseconds, shipping raw 8-byte doubles across a ~12 GB/s PCIe wire eclipses the compute itself.",
    decomp: "Reverse-order time-skewed bands overlap H2D, compute, and D2H across three CUDA streams. Bounded grids compress to 3-byte 24-bit fixed-point (Diffusion) or 4-byte FP32 (Hotspot) on the upload wire.",
    hotspotPipe: "pcie"
  }
];

const RATIONAL_SOLVER = {
  pole: 2.46740110027,
  p0: -0.12336937445835726,
  p1: 0.011680331566007505,
  p2: -0.0068634235941243248,
  p3: 0.00037071164219637065,
  p4: -7.7371227143280728e-6,
  guard: 2.0,
  dtSample: 0.05
};

const PIPELINE_WORKLOADS = {
  diffusion: {
    name: "Diffusion",
    dims: "2,048 × 2,048 · S = 160 · N = 512",
    bands: [368, 576, 576, 528],
    H: 2048,
    S: 160,
    cells: 2048 * 2048,
    judgeMs: 6.06,
    attnRatio: 0.07,
    shadowNote: "Attention is tiny (N = 512), so the grid upload is completely exposed on the critical path. Cutting each cell from 4 bytes to 3 bytes shrinks the upload by 25% and wins outright.",
    defaultFmt: 3,
    bandLabel: "4 reverse bands [368, 576, 576, 528] + seam",
    computeScale: 1.0,
    downloadMs: 2.75,
    packOverhead: { 8: 0.0, 4: 0.22, 3: 0.31 }
  },
  hotspot: {
    name: "Hotspot",
    dims: "1,511 × 1,523 · S = 80 · N = 8,192",
    bands: [528, 528, 455],
    H: 1511,
    S: 80,
    cells: 1511 * 1523,
    judgeMs: 4.61,
    attnRatio: 0.42,
    shadowNote: "Heavy attention (N = 8,192, D = 96) casts a long compute shadow over the upload wire. The 4-byte FP32 grid finishes arriving while the GPU is still busy — packing to 3 bytes only adds CPU work.",
    defaultFmt: 4,
    bandLabel: "3 reverse bands [528, 528, 455] + seam",
    computeScale: 0.56,
    downloadMs: 1.52,
    packOverhead: { 8: 0.0, 4: 0.14, 3: 0.24 }
  }
};

const TRAPS = {
  occupancy: {
    good: {
      label: "Register layout (kept)",
      regs: 215,
      smemKiB: 48,
      blocksPerSM: 2,
      kernelMs: 2.023,
      note: "More registers per thread, yet 48 KiB of shared memory lets TWO blocks share each 96 KiB V100 SM. Dual occupancy hides memory latency."
    },
    bad: {
      label: "SMEM residual layout (discarded)",
      regs: 193,
      smemKiB: 64,
      blocksPerSM: 1,
      kernelMs: 3.692,
      note: "Saving 22 registers per thread sounded clever — until shared memory crossed 48 KiB. On a 96 KiB SM, 64 KiB evicts the second block completely, nearly doubling kernel time."
    }
  },
  precision: {
    softmax: {
      title: "Unrefined FP16 / Pack15 scores",
      headline: "Fastest run failed the gate by 1.64×",
      fastMs: 14.901,
      errorRatio: 2.9424,
      controlError: 0.1430,
      detail: "In v151, the energy vector passed — but a tiny shift in softmax weights flipped a deposit on the grid. Pack15 squeezed score storage further (2.023 → 2.007 ms core), yet pushed error 20× higher and regressed total time with refinement (2.433 → 2.449 ms)."
    },
    streaming: {
      title: "Non-temporal streaming stores",
      headline: "Bypassing CPU cache added +0.525 ms",
      controlMs: 15.148,
      attemptMs: 15.673,
      detail: "Streaming stores avoid polluting the L3 cache when writing the packed grid — great on paper, worse in practice here. Keeping regular cached stores kept the full-solver median 0.525 ms faster."
    }
  }
};

const MILESTONES = [
  { name: "NumPy", ms: 44301.50, wall: "CPU arrays", passed: true, major: true, note: "Baseline on 4 Threadripper 1950X vCPUs. Each np.roll step allocated fresh full-size arrays." },
  { name: "PyTorch", ms: 559.33, wall: "Framework + HBM", passed: true, major: true, note: "Moving operators onto V100 CUDA cut runtime 79×, but framework dispatch and unfused passes still dominated." },
  { name: "CUDA", ms: 85.31, wall: "First fused tile", passed: true, major: true, note: "Hand-written CUDA fused 4 stencil steps per tile and fixed the silent softmax shared-memory race." },
  { name: "V1", ms: 89.25, wall: "Extra VRAM write", passed: true, major: false, note: "Caching exp(s) in global memory saved recomputing exp, but writing and reading the buffer lost 1.49 ms vs. control." },
  { name: "V2", ms: 81.92, wall: "8-step halo", passed: true, major: false, note: "Doubling temporal blocking depth from 4 to 8 steps cut stencil round-trips in half." },
  { name: "V3", ms: 75.03, wall: "Host staging", passed: true, major: false, note: "Four host threads staged pinned inputs and coalesced duplicate coordinates on CPU." },
  { name: "V4", ms: 42.05, wall: "In-place & overlap", passed: true, major: true, note: "Register softmax, early grid upload, pinned output, and 4-step 64×32 tiles beat PR #4 (52.43 ms)." },
  { name: "V5", ms: 26.52, wall: "Split-FP16 TC", passed: true, major: true, note: "Two-slice FP16 Tensor Core products plus sparse FP64 peak refinement cut attention time dramatically." },
  { name: "V6", ms: 22.58, wall: "FP32 8-step", passed: true, major: false, note: "Overlapped validation with execution and pushed the large grid to 8-step FP32 temporal blocking." },
  { name: "V7", ms: 21.09, wall: "CUDA Graphs", passed: true, major: false, note: "CUDA Graph replay and a 512 MiB pinned output pool eliminated repeated launch and allocation stalls." },
  { name: "V8", ms: 19.46, wall: "Vectorized tile", passed: true, major: false, note: "Selected faster cuBLAS kernel path, vectorized stencil loads, and removed a redundant host scan." },
  { name: "V9", ms: 18.14, wall: "Exact div guard", passed: true, major: true, note: "Switched small-input path to correctly rounded division so adversarial cancellation passed the judge." },
  { name: "v88", ms: 17.8629, wall: "Internal control", passed: true, major: false, note: "Same code as V9 replayed in our internal harness to calibrate subsequent experiments." },
  { name: "v140", ms: 18.3211, wall: "Overlap regress", passed: true, major: false, note: "Extra overlap scheduling passed accuracy but added 0.46 ms of overhead against the v88 control." },
  { name: "v145", ms: 15.8001, wall: "Accuracy fail", passed: false, errRatio: 3.2303, major: false, note: "Fast, but worst grid error on Attention hit 3.23× tolerance — rejected immediately." },
  { name: "v150", ms: 15.1967, wall: "Accuracy fail", passed: false, errRatio: 1.1014, major: false, note: "Encountered CUDA error 700 in separate tests and missed grid tolerance by 10%." },
  { name: "v151", ms: 14.9011, wall: "First sub-15 ms", passed: false, errRatio: 1.6431, major: true, note: "Broke 15 ms for the first time, yet one grid cell missed tolerance by 1.64×. Discarded." },
  { name: "v154", ms: 15.0571, wall: "Volta Flash + Ext", passed: true, major: false, note: "Hand-written m8n8k4 Flash attention, reverse bands, and CPython extension passed cleanly at 15.06 ms." },
  { name: "v155", ms: 14.68, wall: "24-bit wire pack", passed: true, major: true, note: "3-byte upload for Diffusion, 4-byte FP32 for Hotspot. Official judge job 4119 scored 14.68 ms (internal 14.841 ms, 0.467× tolerance)." }
];

const PR10_BENCHMARK = { name: "PR #10 (@Benson-mk)", ms: 13.02 };

const COMMUNITY_PRS = [
  {
    id: "pr9",
    short: "PR #9 · 3.6s",
    title: "PR #9 · @xia770310-a11y",
    rank: "#9",
    totalMs: 3598.00,
    attnMs: 1809.10,
    diffMs: 35.99,
    hotMs: 1522.15,
    strategy: "GPU Stencil + CPU BLAS Attention",
    walls: { cpu: "partial", hbm: "partial", fp64: "hit", pcie: "hit" },
    core: "Moves scatter-add and the 5-point stencil onto CUDA ping-pong buffers (slashing Diffusion from ~32 s to 36 ms), while leaving Attention on CPU BLAS.",
    trick: "A textbook demonstration of Amdahl's Law — accelerating Diffusion by ~900× immediately makes untouched CPU Attention consume 98% of runtime.",
    remaining: "CPU-bound O(N²D) attention matrix multiplies and host-side softmax."
  },
  {
    id: "pytorch",
    short: "PyTorch · 516ms",
    title: "PR #12 / #5 / #6 / #11 · PyTorch CUDA Cluster",
    rank: "#5–#8",
    totalMs: 516.03,
    attnMs: 19.93,
    diffMs: 375.93,
    hotMs: 120.31,
    strategy: "Idiomatic PyTorch FP64 on V100",
    walls: { cpu: "broken", hbm: "hit", fp64: "hit", pcie: "hit" },
    core: "Ports every stage to GPU tensors in 40–75 lines of clean Python (@, softmax, scatter_add_, torch.roll). Best in cluster: @cuong123-tech at 516.03 ms.",
    trick: "Proves moving compute to the GPU is only step one — torch.roll launches separate kernels and reads/writes the entire 33.6 MB grid 160 times on Diffusion (~376–396 ms).",
    remaining: "Unfused HBM2 round-trips, Python dispatch overhead, and full N × N score materialization."
  },
  {
    id: "pr8",
    short: "PR #8 · 55ms",
    title: "PR #8 · @ngantszhang1008mc-create",
    rank: "#4",
    totalMs: 55.13,
    attnMs: 17.94,
    diffMs: 22.53,
    hotMs: 14.80,
    strategy: "Pure-FP64 Custom CUDA + Chebyshev Reaction",
    walls: { cpu: "broken", hbm: "broken", fp64: "hit", pcie: "hit" },
    core: "Never leaves double precision. Caps cuBLAS score buffers in 1 GiB slabs, uses warp-shuffle 2-step FP64 stencil strips (32×12 → 28×8), and replaces tanh/sin for |x| ≤ 1.6 with a degree-12 Chebyshev polynomial in x² (max error 2.0e-11).",
    trick: "Cancellation-aware numerical guarding (accuracy.h) estimates energy error δ(2√E + δ) against negative initial grid cells and re-evaluates near-ties in exact scalar order when needed.",
    remaining: "Hard FP64 compute ceiling (7 TFLOPS) on Attention and non-overlapped 8-byte PCIe grid transfers."
  },
  {
    id: "pr4",
    short: "PR #4 · 34ms",
    title: "PR #4 · @wuallen57730",
    rank: "#3",
    totalMs: 34.33,
    attnMs: 9.16,
    diffMs: 14.67,
    hotMs: 10.55,
    strategy: "Time-Skewed Band Parallelograms + Bounded Mixed Precision",
    walls: { cpu: "broken", hbm: "broken", fp64: "broken", pcie: "partial" },
    core: "Pioneered space-time parallelogram bands overlapping PCIe H2D, stencil, and D2H (with a wrap-around seam triangle and auto-measured PCIe x4/x16 band tuning). Added attn_tc.cu with exact-integer leading FP16 splits and FP32 + first-order Taylor tanh/sin correction checked over every float in [−64, 64].",
    trick: "Per-row analytical error upper bounds + speculative execution — starts scatter, stencil, and download before the row error check finishes, rolling back cleanly from the original grid only if a row exceeds the bound (even bounding undocumented V100 mma rounding).",
    remaining: "Keeping the full grid in FP64 still ships 8 bytes/cell across PCIe on Diffusion (down from 52.43 ms earlier)."
  },
  {
    id: "pr2",
    short: "PR #2 · 14.7ms",
    title: "PR #2 · @nooobkevin (this essay)",
    rank: "#2",
    totalMs: 14.68,
    attnMs: 4.02,
    diffMs: 6.06,
    hotMs: 4.61,
    strategy: "Volta m8n8k4 Flash + Pole-Canceled 8-Step FP32 + 24-Bit Bands",
    walls: { cpu: "broken", hbm: "broken", fp64: "broken", pcie: "broken" },
    core: "Hand-written 0-conflict XOR-swizzled FlashAttention (two-slice FP16 tail + sparse FP64 peak refinement), 8-step on-chip FP32 temporal blocking with pole-canceled deg-4/4 rational FMA + CUDA Graphs, and 24-bit fixed-point uploads on Diffusion (keeping FP32 on Hotspot).",
    trick: "Critical-path shadow awareness — compressing uploads to 3 bytes only helps when the upload is exposed (Diffusion), while keeping FP32 avoids wasted CPU packing when Attention hides the upload (Hotspot).",
    remaining: "Feature projection latency, candidate-list overhead on wide attention, and fixed download format."
  },
  {
    id: "pr10",
    short: "PR #10 · 13.0ms",
    title: "PR #10 · @Benson-mk",
    rank: "#1",
    totalMs: 13.02,
    attnMs: 3.50,
    diffMs: 5.41,
    hotMs: 4.19,
    strategy: "Streamed Feature Packing + High-Norm Key Ordering + Bitmap Refinement",
    walls: { cpu: "broken", hbm: "broken", fp64: "broken", pcie: "broken" },
    core: "Two CPU workers pack 256-row feature slices with cache prefetching so FP64 projection overlaps upload; FlashAttention visits higher-norm keys early so row maxima settle immediately; peak candidates are marked in a compact bitmap with double-buffered single-barrier SMEM; live PCIe bandwidth picks packed vs. direct FP64 downloads.",
    trick: "Direction-histogram drift guard — repeated or near-identical keys can make tiny low-weight rounding errors add coherently in one direction. Two 14-bit warp-ballot sign histograms catch clusters on the fly and retry cleanly.",
    remaining: "Approaches V100 PCIe + HBM2 + Tensor Core physical floors (~11–12 ms on synthetic broad suites)."
  }
];
