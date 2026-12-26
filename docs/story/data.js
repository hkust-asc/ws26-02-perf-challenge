const filmEditions = {
  ep1: {
    full: { file: "ep1_full", seconds: 845, chapters: 12 },
    quick: { file: "ep1", seconds: 157, chapters: 5 }
  },
  ep2: {
    full: { file: "ep2_full", seconds: 805, chapters: 12 },
    quick: { file: "ep2", seconds: 162, chapters: 5 }
  },
  ep3: { preview: { file: "ep3", seconds: 166, chapters: 5 } }
};

const stages = [
  "CPU baseline · 44.3 s",
  "PyTorch GPU · ≈548 ms",
  "+ Flash tiling & split-FP16",
  "+ Temporal light cones",
  "+ PCIe overlap",
  "+ 24-bit PCIe codec"
];

const workloads = [
  {
    name: "Attention",
    side: 1024,
    cpuMs: 1850,
    torchMs: 20,
    attentionMs: 2.8,
    stencilMs: 0.46,
    packingMs: [0.06, 0.11]
  },
  {
    name: "Diffusion",
    side: 2048,
    cpuMs: 33000,
    torchMs: 396,
    attentionMs: 0.32,
    stencilMs: 3.5,
    packingMs: [0.22, 0.31]
  },
  {
    name: "Hotspot",
    side: 1536,
    cpuMs: 9450,
    torchMs: 132,
    attentionMs: 1.93,
    stencilMs: 1.82,
    packingMs: [0.14, 0.24]
  }
];

const tiers = [
  { label: "Frontier <17 ms", color: "#83C167", maxMs: 17 },
  { label: "CUDA 26–119 ms", color: "#58C4DD", maxMs: 130 },
  { label: "PyTorch plateau", color: "#F0AC5F", maxMs: 600 },
  { label: "CPU / hybrid", color: "#C55F73", maxMs: Infinity }
];

const regions = [
  {
    label: "Hidden benchmark",
    color: "#58C4DD",
    point: [272, 47],
    dims: "Attention N = 10,240 · Diffusion H = 2,048, steps = 160",
    title: "PR #2 · Split-FP16 + codec",
    explanation: "Different benchmarks reach different fast paths. Large attention uses split products. Diffusion packs the grid into 24-bit cells. Both sizes lie outside the legal counterexample region."
  },
  {
    label: "Official HACK_BOUNDS",
    color: "#83C167",
    point: [224, 117],
    dims: "N ≤ 1,024 · D ≤ 128 · H, W ≤ 512 · steps ≤ 30 · dt ≤ 0.25 · |x| ≤ 1,000",
    title: "PR #2 · FP64 fallback",
    explanation: "Every legal challenge takes the double-precision path. Even at the largest allowed grid and step count, a test touches only 7,864,320 cell updates, below PR #8’s threshold of 8,388,608."
  },
  {
    label: "Adversarial edge case",
    color: "#FC6255",
    point: [245, 161],
    dims: "N == D == 64 · P and M both 64 × 64",
    title: "Earlier solver · Pinned-buffer collision",
    explanation: "A different entry cached pinned memory by key=(shape, dtype). Both inputs got the same buffer. Copying M overwrote P and broke correctness. A buffer key needs to distinguish inputs that live at the same time."
  }
];

const radarColors = ["#58C4DD", "#83C167", "#F7D560", "#FC6255"];

const axisLabels = {
  perf: "Perf",
  hw_sys: "HW/Sys",
  algo_num: "Algo/Num",
  resilience: "Resilience",
  independence: "Independence",
  efficiency: "Efficiency",
  redteam: "Red-Team",
  harness: "Harness"
};
