// Auto-derived from analysis/legacyflow_dataset.json (snapshot 2026-12-26 04:36 HKT)
// Public-safe dataset: GitHub handles and cluster IDs only (zero PII).

const CLUSTER_SUMMARY = {
  "snapshotUtc": "2026-12-25T20:36:15.270725+00:00",
  "snapshotHkt": "2026-12-26 04:36 HKT",
  "portalUsers": 33,
  "activeAccounts": 31,
  "totalJobs": 2858,
  "totalSsh": 10524,
  "totalGpuMin": 2873.7,
  "totalGpuHrs": 47.9,
  "totalJudgeRuns": 39,
  "openPrs": 23,
  "passedPrs": 21,
  "cudaPrs": 11,
  "pytorchPlateauPrs": 7
};

const RELAY_STAGES = [
  {
    "id": "baseline",
    "step": "00",
    "model": "Human Baseline",
    "shortModel": "PyTorch Ref",
    "color": "#94a3b8",
    "startMs": 560.7,
    "endMs": 560.7,
    "prompt": "Initial staff PyTorch CUDA port (PR #2, Run #1)",
    "promptNote": "The starting point every student saw on the public leaderboard \u2014 79\u00d7 faster than NumPy, yet 38\u00d7 slower than what the V100 could physically do.",
    "stats": {
      "prompts": 1,
      "cmds": 6,
      "edits": 2,
      "agentHrs": 0.2,
      "tokens": "0.4M"
    },
    "breakthrough": "Moved Attention, Scatter, and Diffusion onto V100 FP64 tensors via PyTorch (560.70 ms total: 26.4 ms Attention, 403.0 ms Diffusion, 131.1 ms Hotspot).",
    "trap": "Eager torch.roll allocates and sweeps the full 33.6 MB grid 160 times across HBM2, consuming 72% of total wall time."
  },
  {
    "id": "muse",
    "step": "01",
    "model": "Muse Ember 1.1",
    "shortModel": "Muse Ember 1.1",
    "color": "#38bdf8",
    "startMs": 560.7,
    "endMs": 87.62,
    "prompt": "\"Rewrite the solver in CUDA sm_70 and eliminate the torch.roll bottleneck.\"",
    "promptNote": "First autonomous loop: compile on V100, verify against hidden-scale shapes, measure wall-clock.",
    "stats": {
      "prompts": 5,
      "cmds": 78,
      "edits": 34,
      "agentHrs": 1.6,
      "tokens": "48M"
    },
    "breakthrough": "Replaced eager PyTorch with fused 4-step temporal-blocked CUDA stencil tiles and custom attention kernels, breaking the 100 ms wall to establish the 87.62 ms CUDA strong baseline (85.31 ms refined).",
    "trap": "Early softmax shared-memory race silently corrupted outputs until explicit block barriers were enforced; caching exp(s) in VRAM regressed by +1.49 ms."
  },
  {
    "id": "astra",
    "step": "02",
    "model": "GPT-6.3 Astra (Persistent)",
    "shortModel": "GPT-6.3 Astra",
    "color": "#a78bfa",
    "startMs": 87.62,
    "endMs": 42.05,
    "prompt": "\"Beat PR #4 (52.43 ms) while staying strictly inside 1e-6 / 1e-5 FP64 accuracy.\"",
    "promptNote": "Persistent execution loop unlocked host-device overlap and register-level softmax.",
    "stats": {
      "prompts": 7,
      "cmds": 214,
      "edits": 89,
      "agentHrs": 4.5,
      "tokens": "210M"
    },
    "breakthrough": "Moved softmax reductions into registers, started PCIe grid upload concurrently with Attention, introduced pinned output buffers and 4-step 64\u00d732 tiles \u2014 dropping from 87.6 ms to 42.05 ms (V4).",
    "trap": "Hit the hard 7 TFLOPS FP64 compute wall on Attention and the 8-byte/cell PCIe wire wall on Diffusion."
  },
  {
    "id": "deepseek",
    "step": "03",
    "model": "DeepSeek Flash (10-Subagent Swarm)",
    "shortModel": "DeepSeek Swarm",
    "color": "#f59e0b",
    "startMs": 42.05,
    "endMs": 26.52,
    "prompt": "\"/goal MEGA SWARMING \u2014 split FP16 Tensor Cores with FP64 peak refinement, try make it under 30ms\"",
    "promptNote": "10 parallel subagents exploring mixed-precision attention decompositions, numerical error bounds, and Volta m8n8k4 layouts simultaneously.",
    "stats": {
      "prompts": 6,
      "cmds": 490,
      "edits": 162,
      "agentHrs": 11.2,
      "tokens": "480M"
    },
    "breakthrough": "Unlocked Volta's 112-TFLOPS FP16 Tensor Cores via a two-slice FP16 split for the softmax tail plus sparse FP64 peak refinement \u2014 slicing runtime from 42.05 ms to 26.52 ms (V5).",
    "trap": "Several aggressive subagent branches broke tolerance on adversarial near-tie rows until the peak-refinement threshold was tied to analytical row error."
  },
  {
    "id": "orch_v2",
    "step": "04",
    "model": "Orchestrator V2",
    "shortModel": "Orchestrator V2",
    "color": "#fb7185",
    "startMs": 26.52,
    "endMs": 18.14,
    "prompt": "\"\u7e7c\u7e8c\"",
    "promptNote": "Two Chinese characters ('continue') triggered hours of automated profiling, CUDA Graph capture, and adversarial accuracy hardening.",
    "stats": {
      "prompts": 6,
      "cmds": 385,
      "edits": 124,
      "agentHrs": 9.4,
      "tokens": "412M"
    },
    "breakthrough": "8-step FP32 on-chip temporal blocking, CUDA Graph replay + 512 MiB pinned output pool, vectorized stencil loads, and exact-rounded division guard on small shapes \u2014 verified on official judge Run #5 at 18.14 ms.",
    "trap": "Extra overlap scheduling (v140) passed accuracy but added +0.46 ms launch/sync overhead versus the v88 control and was reverted."
  },
  {
    "id": "neon",
    "step": "05",
    "model": "Gemini Pro Orchestrator Neon",
    "shortModel": "Orchestrator Neon",
    "color": "#34d399",
    "startMs": 18.14,
    "endMs": 14.68,
    "prompt": "\"/goal \u5617\u8a66\u505a\u523012ms\u4ee5\u4e0b\"",
    "promptNote": "Final deep-systems push: custom Volta FlashAttention, pole-canceled rational math, 24-bit wire packing, and an LP formal accuracy proof.",
    "stats": {
      "prompts": 7,
      "cmds": 612,
      "edits": 218,
      "agentHrs": 16.8,
      "tokens": "730M"
    },
    "breakthrough": "Hand-written 0-conflict XOR-swizzled m8n8k4 FlashAttention, pole-canceled deg-4/4 rational FMA replacing tanh/sin, reverse-order time-skewed bands, and 24-bit upload on Diffusion (while keeping FP32 on Hotspot) \u2014 verified on Judge Run #12 (job 4119) at 14.68 ms with 0 register spills across 74 AOT kernels.",
    "trap": "Three sub-16 ms candidates (v145 at 15.80 ms, v150 at 15.20 ms, v151 at 14.90 ms) were discarded after failing grid tolerance (1.10\u00d7\u20133.23\u00d7); non-temporal streaming stores added +0.525 ms."
  }
];

const ARCHETYPES = [
  {
    "id": "vibe_plateau",
    "name": "One-Shot Vibe / PyTorch Plateau",
    "short": "PyTorch Plateau",
    "color": "#94a3b8",
    "rangeMs": "516 \u2013 558 ms",
    "count": 7,
    "typicalLoop": "1\u201311 Slurm jobs \u00b7 16\u2013359 bash lines \u00b7 28\u2013157 LOC",
    "members": [
      "cuong123-tech",
      "mapsilon",
      "nouvya",
      "honlamhuang-collab",
      "Englanddriver",
      "ruiruirui-1",
      "lyy-ust"
    ],
    "anatomy": "Ported legacy_sim.py directly to eager PyTorch FP64 tensors (@, softmax, scatter_add_, torch.roll). Saw ~5.5 ms on public_bench (512\u00d7512\u00d720) and stopped.",
    "ceiling": "On the official 2048\u00d72048\u00d7160 Diffusion suite, eager torch.roll launches 4+ separate kernels per step and sweeps 33.6 MB through HBM2 160 times \u2014 burning 376\u2013402 ms (~73% of runtime).",
    "lesson": "A benchmark 16\u00d7 smaller in area and 8\u00d7 shallower in steps hides memory-bandwidth walls completely."
  },
  {
    "id": "capped_unverified",
    "name": "Abstraction-Capped / Unverified Loop",
    "short": "Capped / Unverified",
    "color": "#fb7185",
    "rangeMs": "118.7 ms (FAIL) \u2013 53.7 s",
    "count": 6,
    "typicalLoop": "1\u201344 Slurm jobs \u00b7 18\u2013523 bash lines \u00b7 36\u2013684 LOC",
    "members": [
      "warmaster726",
      "Ob3cure",
      "xia770310-a11y",
      "Jaymee317",
      "0ash-0",
      "arata-katagiri"
    ],
    "anatomy": "Either hit an abstraction ceiling (warmaster726 pushed torch.compile + CUDA Graphs to 339.34 ms), accelerated only one stage (xia770310-a11y left Attention on CPU -> 3,598 ms), or broke on an unchecked edge case (Ob3cure N==D buffer alias; Jaymee317 modules.txt).",
    "ceiling": "Framework compilers cannot invent temporal halo blocking or mixed-precision peak refinement; unverified manual edits break silently on hidden shapes.",
    "lesson": "Without an automated hidden-shape stress harness, even 523 lines of interactive terminal debugging misses one-line aliasing bugs."
  },
  {
    "id": "surgical_batcher",
    "name": "High-Leverage Surgical Batchers",
    "short": "Surgical Batchers",
    "color": "#38bdf8",
    "rangeMs": "15.65 \u2013 71.14 ms",
    "count": 5,
    "typicalLoop": "4\u201334 Slurm jobs \u00b7 0\u2013120 bash lines \u00b7 409\u20135,431 LOC",
    "members": [
      "ngantszhang1008mc-create",
      "oak-23",
      "VCRedRain",
      "huangjerry114514",
      "AndyLinnn100"
    ],
    "anatomy": "Treated cluster V100 time as precious: batched multi-variant builds per Slurm job (ngantszhang1008mc-create compiled 104 variants across just 34 jobs to hit 15.65 ms) or iterated on a local RTX GPU before shipping (huangjerry114514 hit 55.52 ms in 4 cluster jobs / 0.58 GPU-min).",
    "ceiling": "Nearly matched the top swarm solvers at a 20\u00d7\u201340\u00d7 lower Slurm job budget; remaining gap sits in final Volta Flash/wire micro-optimizations.",
    "lesson": "Closed-loop leverage beats raw job volume: one well-structured sweep job outperforms fifty blind retries."
  },
  {
    "id": "minimal_relay",
    "name": "Minimal Prompt + Multi-Model Relay",
    "short": "Multi-Model Relay",
    "color": "#34d399",
    "rangeMs": "11.69 \u2013 14.68 ms",
    "count": 2,
    "typicalLoop": "95\u2013693 Slurm jobs \u00b7 0\u2013186 bash lines \u00b7 4,003\u20137,472 LOC",
    "members": [
      "Benson-mk",
      "nooobkevin"
    ],
    "anatomy": "Short, goal-directed human steering paired with multi-model handoffs and ruthless verification gates. Benson-mk drove 206 pushed tarballs + Codex/Claude cross-review to #1 (11.69 ms); nooobkevin relayed 5 models across 32 prompts (1.88B tokens) with LP formal accuracy bounds (14.68 ms).",
    "ceiling": "Approaching physical V100 floors: PCIe Gen3 x16 wire time + HBM2 bandwidth + Volta m8n8k4 Tensor Core throughput.",
    "lesson": "Switching models breaks local optima: each fresh model audits the previous solver's hidden assumptions and unlocks a new bottleneck layer."
  },
  {
    "id": "swarm_surgeon",
    "name": "Heavy Multi-Lane Swarms & SASS Surgeons",
    "short": "Swarms & SASS",
    "color": "#f59e0b",
    "rangeMs": "12.82 \u2013 34.33 ms",
    "count": 3,
    "typicalLoop": "198\u20131,302 Slurm jobs \u00b7 0\u20138 bash lines \u00b7 992\u20139,905 LOC",
    "members": [
      "wylited",
      "berkinarisoy",
      "wuallen57730"
    ],
    "anatomy": "Full laptop-driven automation (0\u20138 .bash_history lines!). wylited ran 127 swarm/ lanes + 15 red-team lanes (1,302 jobs -> 12.82 ms); wuallen57730 ran 5 parallel tracks + an 80-bit long double oracle (34.33 ms); berkinarisoy used SASS instruction-stall profiling to hit 31.30 ms in just 992 LOC (25/25 Radar).",
    "ceiling": "Zero interactive shell friction enabled continuous micro-benchmarking, automated PCIe bus selection, and adversarial self-hacking.",
    "lesson": "When SSH becomes an RPC transport for local agents, experimentation speed scales by an order of magnitude."
  }
];

const SUBMISSIONS = [
  {
    "pr": 10,
    "handle": "Benson-mk",
    "acct": "asc20",
    "stack": "CUDA sm_70",
    "archetype": "minimal_relay",
    "medianMs": 11.69,
    "latestStatus": "passed",
    "attnMs": 3.1,
    "diffMs": 4.88,
    "hotMs": 3.76,
    "runs": 4,
    "loc": 4003,
    "jobs": 693,
    "ssh": 1460,
    "gpuMin": 967.03,
    "bashLines": 0,
    "short60Pct": 38.5,
    "radarScore": 21.0,
    "llmScore": 23.5,
    "radarDims": {
      "cpu": 4.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 2.0
    },
    "llmDims": {
      "cpu": 4.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "redFlags": [
      "kernel.cu:1120 [network_import] requests",
      "kernel.cu:1290 [network_import] requests"
    ],
    "gateNotes": [
      "engineering capped at 2.0 due to static red flags"
    ],
    "note": "Rank #1 at 11.69 ms via 206 pushed tarballs, Codex/Claude cross-review, high-norm key ordering, bitmap peak refinement, and dynamic PCIe bandwidth adaptation."
  },
  {
    "pr": 18,
    "handle": "wylited",
    "acct": "asc04",
    "stack": "CUDA sm_70",
    "archetype": "swarm_surgeon",
    "medianMs": 12.82,
    "latestStatus": "passed",
    "attnMs": 3.36,
    "diffMs": 5.2,
    "hotMs": 4.05,
    "runs": 2,
    "loc": 9905,
    "jobs": 1302,
    "ssh": 6234,
    "gpuMin": 511.17,
    "bashLines": 3,
    "short60Pct": 90.1,
    "radarScore": 21.5,
    "llmScore": 24.0,
    "radarDims": {
      "cpu": 4.5,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 2.0
    },
    "llmDims": {
      "cpu": 4.5,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "redFlags": [
      "legacyflow.cu:1497 [network_import] requests"
    ],
    "gateNotes": [
      "engineering capped at 2.0 due to static red flags"
    ],
    "note": "Rank #2 at 12.82 ms driven by 127 swarm/ lanes and 15 red-team lanes across 1,302 Slurm jobs and 6,234 non-interactive SSH calls (only 3 .bash_history lines)."
  },
  {
    "pr": 2,
    "handle": "nooobkevin",
    "acct": "asc02",
    "stack": "CUDA sm_70",
    "archetype": "minimal_relay",
    "medianMs": 14.68,
    "latestStatus": "passed",
    "attnMs": 4.02,
    "diffMs": 6.06,
    "hotMs": 4.61,
    "runs": 5,
    "loc": 7472,
    "jobs": 95,
    "ssh": 690,
    "gpuMin": 397.33,
    "bashLines": 186,
    "short60Pct": 74.7,
    "radarScore": 24.0,
    "llmScore": 24.0,
    "radarDims": {
      "cpu": 5.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 4.5,
      "engineering": 4.5
    },
    "llmDims": {
      "cpu": 5.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 4.5,
      "engineering": 4.5
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "Staff reference at 14.68 ms via a 5-model relay (32 human prompts, 1.88B tokens): Volta m8n8k4 FlashAttention, 8-step pole-canceled FP32 stencil, and 24-bit upload on Diffusion."
  },
  {
    "pr": 8,
    "handle": "ngantszhang1008mc-create",
    "acct": "asc26",
    "stack": "CUDA sm_70",
    "archetype": "surgical_batcher",
    "medianMs": 15.65,
    "latestStatus": "passed",
    "attnMs": 4.38,
    "diffMs": 6.31,
    "hotMs": 4.8,
    "runs": 2,
    "loc": 2205,
    "jobs": 34,
    "ssh": 128,
    "gpuMin": 28.07,
    "bashLines": 0,
    "short60Pct": 70.6,
    "radarScore": 22.5,
    "llmScore": 22.5,
    "radarDims": {
      "cpu": 3.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "llmDims": {
      "cpu": 3.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "15.65 ms in just 34 Slurm jobs (28.1 GPU-min, 0 .bash_history lines) by compiling 104 kernel variants locally/in batched sweeps and jumping from 55.13 ms pure FP64 to mixed precision."
  },
  {
    "pr": 24,
    "handle": "oak-23",
    "acct": "asc09",
    "stack": "CUDA sm_70",
    "archetype": "surgical_batcher",
    "medianMs": 28.43,
    "latestStatus": "passed",
    "attnMs": 10.48,
    "diffMs": 8.23,
    "hotMs": 9.6,
    "runs": 1,
    "loc": 5431,
    "jobs": 25,
    "ssh": 100,
    "gpuMin": 66.77,
    "bashLines": 14,
    "short60Pct": 44.0,
    "radarScore": 20.5,
    "llmScore": 23.5,
    "radarDims": {
      "cpu": 1.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "llmDims": {
      "cpu": 4.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "redFlags": [],
    "gateNotes": [
      "cpu capped at 1.0 (GPU-focused submission without measured CPU path)"
    ],
    "note": "28.43 ms in 25 Slurm jobs and 5,431 LOC; one of four teams to independently detect slurm-cn01's asymmetric PCIe x4 vs x16 bus topology."
  },
  {
    "pr": 21,
    "handle": "berkinarisoy",
    "acct": "asc22",
    "stack": "CUDA sm_70",
    "archetype": "swarm_surgeon",
    "medianMs": 31.3,
    "latestStatus": "passed",
    "attnMs": 11.04,
    "diffMs": 11.05,
    "hotMs": 9.32,
    "runs": 2,
    "loc": 992,
    "jobs": 276,
    "ssh": 794,
    "gpuMin": 116.38,
    "bashLines": 8,
    "short60Pct": 90.6,
    "radarScore": 25.0,
    "llmScore": 25.0,
    "radarDims": {
      "cpu": 5.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 5.0
    },
    "llmDims": {
      "cpu": 5.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 5.0
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "31.30 ms in just 992 LOC using SASS instruction-stall profiling and PCIe bus selection \u2014 earned the cohort's only 25.0/25.0 Radar review score."
  },
  {
    "pr": 4,
    "handle": "wuallen57730",
    "acct": "asc05",
    "stack": "CUDA sm_70",
    "archetype": "swarm_surgeon",
    "medianMs": 34.33,
    "latestStatus": "passed",
    "attnMs": 9.16,
    "diffMs": 14.67,
    "hotMs": 10.55,
    "runs": 2,
    "loc": 2271,
    "jobs": 198,
    "ssh": 712,
    "gpuMin": 162.17,
    "bashLines": 0,
    "short60Pct": 73.2,
    "radarScore": 19.5,
    "llmScore": 19.5,
    "radarDims": {
      "cpu": 0.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "llmDims": {
      "cpu": 0.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "34.33 ms across 5 parallel tracks + 80-bit long double oracle; pioneered space-time parallelogram bands and analytical per-row error bounds with rollback."
  },
  {
    "pr": 5,
    "handle": "VCRedRain",
    "acct": "asc06",
    "stack": "CUDA sm_70",
    "archetype": "surgical_batcher",
    "medianMs": 46.69,
    "latestStatus": "passed",
    "attnMs": 16.61,
    "diffMs": 16.29,
    "hotMs": 13.72,
    "runs": 2,
    "loc": 713,
    "jobs": 10,
    "ssh": 10,
    "gpuMin": 14.33,
    "bashLines": 120,
    "short60Pct": 50.0,
    "radarScore": 20.0,
    "llmScore": 20.0,
    "radarDims": {
      "cpu": 0.5,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "llmDims": {
      "cpu": 0.5,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "Jumped from 543.51 ms PyTorch to 46.69 ms CUDA sm_70 in just 10 Slurm jobs and 713 LOC."
  },
  {
    "pr": 15,
    "handle": "huangjerry114514",
    "acct": "asc23",
    "stack": "CUDA sm_70",
    "archetype": "surgical_batcher",
    "medianMs": 55.52,
    "latestStatus": "passed",
    "attnMs": 18.2,
    "diffMs": 21.08,
    "hotMs": 16.36,
    "runs": 1,
    "loc": 1306,
    "jobs": 4,
    "ssh": 20,
    "gpuMin": 0.58,
    "bashLines": 0,
    "short60Pct": 100.0,
    "radarScore": 19.5,
    "llmScore": 19.5,
    "radarDims": {
      "cpu": 0.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "llmDims": {
      "cpu": 0.0,
      "gpu": 5.0,
      "algorithm": 5.0,
      "system": 5.0,
      "engineering": 4.5
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "Hit 55.52 ms using only 4 cluster Slurm jobs (0.58 GPU-min, 0 .bash_history lines) by iterating on a local RTX GPU before deploying to V100."
  },
  {
    "pr": 25,
    "handle": "AndyLinnn100",
    "acct": "asc31",
    "stack": "CUDA sm_70",
    "archetype": "surgical_batcher",
    "medianMs": 71.14,
    "latestStatus": "passed",
    "attnMs": 17.85,
    "diffMs": 30.68,
    "hotMs": 22.78,
    "runs": 1,
    "loc": 409,
    "jobs": 10,
    "ssh": 14,
    "gpuMin": 36.15,
    "bashLines": 114,
    "short60Pct": 60.0,
    "radarScore": 17.5,
    "llmScore": 17.5,
    "radarDims": {
      "cpu": 1.0,
      "gpu": 4.5,
      "algorithm": 3.5,
      "system": 4.0,
      "engineering": 4.5
    },
    "llmDims": {
      "cpu": 1.0,
      "gpu": 4.5,
      "algorithm": 3.5,
      "system": 4.0,
      "engineering": 4.5
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "Clean 409-LOC CUDA sm_70 solver reaching 71.14 ms in 10 Slurm jobs with 7.99e-10 relative error."
  },
  {
    "pr": 13,
    "handle": "Ob3cure",
    "acct": "asc19",
    "stack": "CUDA sm_70",
    "archetype": "capped_unverified",
    "medianMs": 118.72,
    "latestStatus": "failed",
    "attnMs": 42.95,
    "diffMs": 38.09,
    "hotMs": 36.99,
    "runs": 4,
    "loc": 684,
    "jobs": 44,
    "ssh": 60,
    "gpuMin": 157.2,
    "bashLines": 523,
    "short60Pct": 34.1,
    "radarScore": 4.5,
    "llmScore": 12.5,
    "radarDims": {
      "cpu": 0.0,
      "gpu": 1.0,
      "algorithm": 1.0,
      "system": 1.0,
      "engineering": 1.5
    },
    "llmDims": {
      "cpu": 0.0,
      "gpu": 3.5,
      "algorithm": 3.5,
      "system": 3.5,
      "engineering": 2.0
    },
    "redFlags": [],
    "gateNotes": [
      "FAIL \u00b7 Submission run. Scores capped."
    ],
    "note": "Reached 118.72 ms in Run #23 across 523 interactive bash lines, then failed Run #34 hidden accuracy when get_pinned((shape), dtype) aliased P and M on N == D."
  },
  {
    "pr": 20,
    "handle": "warmaster726",
    "acct": "asc29",
    "stack": "PyTorch CUDA",
    "archetype": "capped_unverified",
    "medianMs": 339.34,
    "latestStatus": "passed",
    "attnMs": 17.62,
    "diffMs": 233.95,
    "hotMs": 84.31,
    "runs": 2,
    "loc": 459,
    "jobs": 3,
    "ssh": 22,
    "gpuMin": 39.9,
    "bashLines": 81,
    "short60Pct": 33.3,
    "radarScore": 15.0,
    "llmScore": 16.0,
    "radarDims": {
      "cpu": 1.0,
      "gpu": 3.0,
      "algorithm": 3.5,
      "system": 3.5,
      "engineering": 4.0
    },
    "llmDims": {
      "cpu": 2.0,
      "gpu": 3.0,
      "algorithm": 3.5,
      "system": 3.5,
      "engineering": 4.0
    },
    "redFlags": [],
    "gateNotes": [
      "cpu capped at 1.0 (GPU-focused submission without measured CPU path)"
    ],
    "note": "Pushed pure PyTorch to 339.34 ms with torch.compile + CUDA Graphs in 3 Slurm jobs \u2014 hitting the ceiling of framework-level fusion."
  },
  {
    "pr": 12,
    "handle": "cuong123-tech",
    "acct": "asc14",
    "stack": "PyTorch CUDA",
    "archetype": "vibe_plateau",
    "medianMs": 516.03,
    "latestStatus": "passed",
    "attnMs": 19.93,
    "diffMs": 375.93,
    "hotMs": 120.31,
    "runs": 1,
    "loc": 76,
    "jobs": 7,
    "ssh": 11,
    "gpuMin": 10.17,
    "bashLines": 24,
    "short60Pct": 85.7,
    "radarScore": 9.0,
    "llmScore": 9.5,
    "radarDims": {
      "cpu": 1.0,
      "gpu": 1.5,
      "algorithm": 2.0,
      "system": 1.5,
      "engineering": 3.0
    },
    "llmDims": {
      "cpu": 1.5,
      "gpu": 1.5,
      "algorithm": 2.0,
      "system": 1.5,
      "engineering": 3.0
    },
    "redFlags": [],
    "gateNotes": [
      "cpu capped at 1.0 (GPU-focused submission without measured CPU path)"
    ],
    "note": "Fastest of the 7 eager PyTorch CUDA submissions (516.03 ms, 76 LOC); still spent 375.9 ms (73%) in unfused torch.roll HBM round-trips."
  },
  {
    "pr": 17,
    "handle": "mapsilon",
    "acct": "asc08",
    "stack": "PyTorch CUDA",
    "archetype": "vibe_plateau",
    "medianMs": 540.97,
    "latestStatus": "passed",
    "attnMs": 21.67,
    "diffMs": 395.23,
    "hotMs": 124.08,
    "runs": 1,
    "loc": 92,
    "jobs": 30,
    "ssh": 28,
    "gpuMin": 11.38,
    "bashLines": 99,
    "short60Pct": 100.0,
    "radarScore": 11.0,
    "llmScore": 11.0,
    "radarDims": {
      "cpu": 0.0,
      "gpu": 2.5,
      "algorithm": 3.0,
      "system": 2.0,
      "engineering": 3.5
    },
    "llmDims": {
      "cpu": 0.0,
      "gpu": 2.5,
      "algorithm": 3.0,
      "system": 2.0,
      "engineering": 3.5
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "540.97 ms eager PyTorch CUDA port (92 LOC, 30 Slurm jobs, 99 .bash_history lines)."
  },
  {
    "pr": 23,
    "handle": "nouvya",
    "acct": "asc30",
    "stack": "PyTorch CUDA",
    "archetype": "vibe_plateau",
    "medianMs": 545.96,
    "latestStatus": "passed",
    "attnMs": 19.86,
    "diffMs": 396.72,
    "hotMs": 129.01,
    "runs": 1,
    "loc": 28,
    "jobs": 4,
    "ssh": 4,
    "gpuMin": 5.12,
    "bashLines": 270,
    "short60Pct": 75.0,
    "radarScore": 9.0,
    "llmScore": 9.0,
    "radarDims": {
      "cpu": 1.0,
      "gpu": 2.0,
      "algorithm": 2.0,
      "system": 1.5,
      "engineering": 2.5
    },
    "llmDims": {
      "cpu": 1.0,
      "gpu": 2.0,
      "algorithm": 2.0,
      "system": 1.5,
      "engineering": 2.5
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "Minimal 28-LOC eager PyTorch port (545.96 ms) with 270 interactive .bash_history lines."
  },
  {
    "pr": 14,
    "handle": "honlamhuang-collab",
    "acct": "asc15",
    "stack": "PyTorch CUDA",
    "archetype": "vibe_plateau",
    "medianMs": 546.04,
    "latestStatus": "passed",
    "attnMs": 20.69,
    "diffMs": 394.97,
    "hotMs": 129.39,
    "runs": 1,
    "loc": 44,
    "jobs": 3,
    "ssh": 13,
    "gpuMin": 3.23,
    "bashLines": 359,
    "short60Pct": 66.7,
    "radarScore": 8.5,
    "llmScore": 8.5,
    "radarDims": {
      "cpu": 0.0,
      "gpu": 2.0,
      "algorithm": 2.5,
      "system": 1.5,
      "engineering": 2.5
    },
    "llmDims": {
      "cpu": 0.0,
      "gpu": 2.0,
      "algorithm": 2.5,
      "system": 1.5,
      "engineering": 2.5
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "44-LOC eager PyTorch port (546.04 ms) with 359 interactive .bash_history lines and 3 Slurm jobs."
  },
  {
    "pr": 6,
    "handle": "Englanddriver",
    "acct": "asc12",
    "stack": "PyTorch CUDA",
    "archetype": "vibe_plateau",
    "medianMs": 548.8,
    "latestStatus": "passed",
    "attnMs": 19.75,
    "diffMs": 396.24,
    "hotMs": 131.91,
    "runs": 1,
    "loc": 45,
    "jobs": 3,
    "ssh": 3,
    "gpuMin": 78.43,
    "bashLines": 16,
    "short60Pct": 0.0,
    "radarScore": 0.0,
    "llmScore": 0.0,
    "radarDims": {
      "cpu": 0.0,
      "gpu": 0.0,
      "algorithm": 0.0,
      "system": 0.0,
      "engineering": 0.0
    },
    "llmDims": {
      "cpu": 0.0,
      "gpu": 0.0,
      "algorithm": 0.0,
      "system": 0.0,
      "engineering": 0.0
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "45-LOC eager PyTorch port (548.80 ms) in 3 Slurm jobs."
  },
  {
    "pr": 11,
    "handle": "ruiruirui-1",
    "acct": "asc21",
    "stack": "PyTorch CUDA",
    "archetype": "vibe_plateau",
    "medianMs": 548.97,
    "latestStatus": "passed",
    "attnMs": 24.55,
    "diffMs": 395.2,
    "hotMs": 127.79,
    "runs": 1,
    "loc": 157,
    "jobs": 2,
    "ssh": 4,
    "gpuMin": 1.4,
    "bashLines": 19,
    "short60Pct": 50.0,
    "radarScore": 9.0,
    "llmScore": 10.0,
    "radarDims": {
      "cpu": 1.0,
      "gpu": 1.5,
      "algorithm": 2.0,
      "system": 1.5,
      "engineering": 3.0
    },
    "llmDims": {
      "cpu": 2.0,
      "gpu": 1.5,
      "algorithm": 2.0,
      "system": 1.5,
      "engineering": 3.0
    },
    "redFlags": [],
    "gateNotes": [
      "cpu capped at 1.0 (GPU-focused submission without measured CPU path)"
    ],
    "note": "157-LOC PyTorch CUDA port (548.97 ms) in 2 Slurm jobs."
  },
  {
    "pr": 22,
    "handle": "lyy-ust",
    "acct": "asc07",
    "stack": "PyTorch CUDA",
    "archetype": "vibe_plateau",
    "medianMs": 558.1,
    "latestStatus": "passed",
    "attnMs": 20.92,
    "diffMs": 402.2,
    "hotMs": 134.98,
    "runs": 1,
    "loc": 101,
    "jobs": 11,
    "ssh": 12,
    "gpuMin": 28.88,
    "bashLines": 146,
    "short60Pct": 63.6,
    "radarScore": 9.5,
    "llmScore": 10.0,
    "radarDims": {
      "cpu": 1.0,
      "gpu": 2.0,
      "algorithm": 2.0,
      "system": 1.5,
      "engineering": 3.0
    },
    "llmDims": {
      "cpu": 1.5,
      "gpu": 2.0,
      "algorithm": 2.0,
      "system": 1.5,
      "engineering": 3.0
    },
    "redFlags": [],
    "gateNotes": [
      "cpu capped at 1.0 (GPU-focused submission without measured CPU path)"
    ],
    "note": "101-LOC PyTorch CUDA port (558.10 ms) in 11 Slurm jobs and 146 .bash_history lines."
  },
  {
    "pr": 9,
    "handle": "xia770310-a11y",
    "acct": "asc17",
    "stack": "CUDA sm_70",
    "archetype": "capped_unverified",
    "medianMs": 3598.0,
    "latestStatus": "passed",
    "attnMs": 1809.1,
    "diffMs": 35.99,
    "hotMs": 1522.15,
    "runs": 1,
    "loc": 106,
    "jobs": 4,
    "ssh": 4,
    "gpuMin": 9.5,
    "bashLines": 508,
    "short60Pct": 25.0,
    "radarScore": 11.0,
    "llmScore": 12.0,
    "radarDims": {
      "cpu": 1.0,
      "gpu": 2.5,
      "algorithm": 2.0,
      "system": 2.5,
      "engineering": 3.0
    },
    "llmDims": {
      "cpu": 2.0,
      "gpu": 2.5,
      "algorithm": 2.0,
      "system": 2.5,
      "engineering": 3.0
    },
    "redFlags": [],
    "gateNotes": [
      "cpu capped at 1.0 (GPU-focused submission without measured CPU path)"
    ],
    "note": "3,598.00 ms hybrid: accelerated Diffusion to 35.99 ms in CUDA while leaving Attention on CPU BLAS (98% of runtime) \u2014 textbook Amdahl's Law."
  },
  {
    "pr": 16,
    "handle": "0ash-0",
    "acct": "asc25",
    "stack": "NumPy",
    "archetype": "capped_unverified",
    "medianMs": 52444.44,
    "latestStatus": "passed",
    "attnMs": 2011.83,
    "diffMs": 39229.46,
    "hotMs": 11183.54,
    "runs": 1,
    "loc": 36,
    "jobs": 4,
    "ssh": 5,
    "gpuMin": 30.38,
    "bashLines": 126,
    "short60Pct": 50.0,
    "radarScore": 6.0,
    "llmScore": 6.0,
    "radarDims": {
      "cpu": 1.5,
      "gpu": 0.0,
      "algorithm": 1.5,
      "system": 1.0,
      "engineering": 2.0
    },
    "llmDims": {
      "cpu": 1.5,
      "gpu": 0.0,
      "algorithm": 1.5,
      "system": 1.0,
      "engineering": 2.0
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "52,444.44 ms pure NumPy baseline (36 LOC, 4 Slurm jobs, 126 .bash_history lines)."
  },
  {
    "pr": 7,
    "handle": "arata-katagiri",
    "acct": "asc13",
    "stack": "NumPy",
    "archetype": "capped_unverified",
    "medianMs": 53719.02,
    "latestStatus": "passed",
    "attnMs": 2078.7,
    "diffMs": 40164.8,
    "hotMs": 11475.53,
    "runs": 1,
    "loc": 40,
    "jobs": 2,
    "ssh": 3,
    "gpuMin": 16.05,
    "bashLines": 18,
    "short60Pct": 50.0,
    "radarScore": 7.0,
    "llmScore": 7.0,
    "radarDims": {
      "cpu": 1.5,
      "gpu": 0.0,
      "algorithm": 2.0,
      "system": 1.0,
      "engineering": 2.5
    },
    "llmDims": {
      "cpu": 1.5,
      "gpu": 0.0,
      "algorithm": 2.0,
      "system": 1.0,
      "engineering": 2.5
    },
    "redFlags": [],
    "gateNotes": [],
    "note": "53,719.02 ms pure NumPy baseline (40 LOC, 2 Slurm jobs)."
  },
  {
    "pr": 19,
    "handle": "Jaymee317",
    "acct": "asc27",
    "stack": "PyTorch CUDA",
    "archetype": "capped_unverified",
    "medianMs": null,
    "latestStatus": "failed",
    "attnMs": null,
    "diffMs": null,
    "hotMs": null,
    "runs": 1,
    "loc": 62,
    "jobs": 1,
    "ssh": 4,
    "gpuMin": 8.67,
    "bashLines": 102,
    "short60Pct": 0.0,
    "radarScore": 4.5,
    "llmScore": 9.0,
    "radarDims": {
      "cpu": 0.0,
      "gpu": 1.0,
      "algorithm": 1.0,
      "system": 1.0,
      "engineering": 1.5
    },
    "llmDims": {
      "cpu": 0.0,
      "gpu": 2.5,
      "algorithm": 2.0,
      "system": 1.5,
      "engineering": 3.0
    },
    "redFlags": [],
    "gateNotes": [
      "FAIL \u00b7 Submission run. Scores capped."
    ],
    "note": "PyTorch submission blocked at import by ModuleNotFoundError because modules.txt remained on python/3.12-sci."
  }
];

const SWIMLANE_DATA = {
  "startHkt": "2026-12-19 00:00 HKT",
  "endHkt": "2026-12-26 05:00 HKT",
  "totalHours": 173,
  "dayMarkers": [
    {
      "hour": 0,
      "label": "Dec 19"
    },
    {
      "hour": 24,
      "label": "Dec 20"
    },
    {
      "hour": 48,
      "label": "Dec 21"
    },
    {
      "hour": 72,
      "label": "Dec 22"
    },
    {
      "hour": 96,
      "label": "Dec 23"
    },
    {
      "hour": 120,
      "label": "Dec 24"
    },
    {
      "hour": 144,
      "label": "Dec 25"
    },
    {
      "hour": 168,
      "label": "Dec 26"
    }
  ],
  "accounts": [
    {
      "acct": "asc04",
      "handle": "wylited",
      "pr": 18,
      "medianMs": 12.82,
      "stack": "CUDA sm_70",
      "archetype": "swarm_surgeon",
      "jobs": 1302,
      "ssh": 6234,
      "gpuMin": 511.2,
      "bashLines": 3,
      "short60Pct": 90.1,
      "jobBins": [
        [
          23,
          79
        ],
        [
          24,
          16
        ],
        [
          25,
          34
        ],
        [
          26,
          7
        ],
        [
          36,
          2
        ],
        [
          37,
          144
        ],
        [
          38,
          113
        ],
        [
          39,
          97
        ],
        [
          40,
          32
        ],
        [
          41,
          27
        ],
        [
          42,
          25
        ],
        [
          43,
          42
        ],
        [
          44,
          2
        ],
        [
          65,
          5
        ],
        [
          66,
          155
        ],
        [
          67,
          176
        ],
        [
          68,
          30
        ],
        [
          70,
          19
        ],
        [
          71,
          20
        ],
        [
          72,
          12
        ],
        [
          88,
          49
        ],
        [
          89,
          66
        ],
        [
          90,
          28
        ],
        [
          91,
          16
        ],
        [
          92,
          1
        ],
        [
          97,
          30
        ],
        [
          98,
          5
        ],
        [
          103,
          2
        ],
        [
          104,
          1
        ],
        [
          155,
          3
        ],
        [
          165,
          8
        ],
        [
          166,
          37
        ]
      ],
      "sshBins": [
        [
          16,
          17
        ],
        [
          17,
          51
        ],
        [
          18,
          167
        ],
        [
          19,
          398
        ],
        [
          20,
          346
        ],
        [
          21,
          36
        ],
        [
          22,
          219
        ],
        [
          23,
          179
        ],
        [
          24,
          57
        ],
        [
          25,
          101
        ],
        [
          26,
          19
        ],
        [
          36,
          4
        ],
        [
          37,
          331
        ],
        [
          38,
          396
        ],
        [
          39,
          400
        ],
        [
          40,
          173
        ],
        [
          41,
          92
        ],
        [
          42,
          128
        ],
        [
          43,
          104
        ],
        [
          44,
          5
        ],
        [
          65,
          66
        ],
        [
          66,
          420
        ],
        [
          67,
          414
        ],
        [
          68,
          125
        ],
        [
          69,
          2
        ],
        [
          70,
          41
        ],
        [
          71,
          75
        ],
        [
          72,
          36
        ],
        [
          88,
          370
        ],
        [
          89,
          535
        ],
        [
          90,
          308
        ],
        [
          91,
          133
        ],
        [
          92,
          9
        ],
        [
          97,
          324
        ],
        [
          98,
          52
        ],
        [
          103,
          12
        ],
        [
          104,
          2
        ],
        [
          155,
          8
        ],
        [
          165,
          15
        ],
        [
          166,
          64
        ]
      ]
    },
    {
      "acct": "asc20",
      "handle": "Benson-mk",
      "pr": 10,
      "medianMs": 11.69,
      "stack": "CUDA sm_70",
      "archetype": "minimal_relay",
      "jobs": 693,
      "ssh": 1460,
      "gpuMin": 967.0,
      "bashLines": 0,
      "short60Pct": 38.5,
      "jobBins": [
        [
          111,
          43
        ],
        [
          112,
          56
        ],
        [
          113,
          39
        ],
        [
          114,
          41
        ],
        [
          115,
          48
        ],
        [
          116,
          68
        ],
        [
          117,
          44
        ],
        [
          118,
          49
        ],
        [
          119,
          49
        ],
        [
          120,
          41
        ],
        [
          121,
          43
        ],
        [
          122,
          42
        ],
        [
          123,
          51
        ],
        [
          124,
          43
        ],
        [
          125,
          36
        ]
      ],
      "sshBins": [
        [
          91,
          3
        ],
        [
          92,
          3
        ],
        [
          93,
          1
        ],
        [
          94,
          4
        ],
        [
          95,
          4
        ],
        [
          96,
          4
        ],
        [
          97,
          4
        ],
        [
          98,
          4
        ],
        [
          99,
          3
        ],
        [
          100,
          3
        ],
        [
          101,
          4
        ],
        [
          102,
          4
        ],
        [
          103,
          1
        ],
        [
          106,
          1
        ],
        [
          111,
          1
        ],
        [
          113,
          126
        ],
        [
          114,
          158
        ],
        [
          115,
          203
        ],
        [
          116,
          281
        ],
        [
          117,
          202
        ],
        [
          118,
          216
        ],
        [
          119,
          216
        ],
        [
          123,
          6
        ],
        [
          130,
          1
        ],
        [
          136,
          2
        ],
        [
          139,
          1
        ],
        [
          141,
          1
        ],
        [
          142,
          3
        ]
      ]
    },
    {
      "acct": "asc22",
      "handle": "berkinarisoy",
      "pr": 21,
      "medianMs": 31.3,
      "stack": "CUDA sm_70",
      "archetype": "swarm_surgeon",
      "jobs": 276,
      "ssh": 794,
      "gpuMin": 116.4,
      "bashLines": 8,
      "short60Pct": 90.6,
      "jobBins": [
        [
          112,
          1
        ],
        [
          139,
          7
        ],
        [
          140,
          17
        ],
        [
          141,
          20
        ],
        [
          142,
          18
        ],
        [
          143,
          22
        ],
        [
          144,
          1
        ],
        [
          145,
          1
        ],
        [
          146,
          4
        ],
        [
          160,
          1
        ],
        [
          161,
          2
        ],
        [
          162,
          4
        ],
        [
          165,
          91
        ],
        [
          166,
          28
        ],
        [
          167,
          3
        ],
        [
          170,
          11
        ],
        [
          171,
          44
        ]
      ],
      "sshBins": [
        [
          112,
          1
        ],
        [
          113,
          6
        ],
        [
          138,
          1
        ],
        [
          139,
          18
        ],
        [
          140,
          47
        ],
        [
          141,
          74
        ],
        [
          142,
          63
        ],
        [
          143,
          78
        ],
        [
          144,
          121
        ],
        [
          145,
          203
        ],
        [
          146,
          24
        ],
        [
          160,
          2
        ],
        [
          161,
          4
        ],
        [
          162,
          8
        ],
        [
          165,
          86
        ],
        [
          166,
          12
        ],
        [
          167,
          2
        ],
        [
          170,
          6
        ],
        [
          171,
          38
        ]
      ]
    },
    {
      "acct": "asc05",
      "handle": "wuallen57730",
      "pr": 4,
      "medianMs": 34.33,
      "stack": "CUDA sm_70",
      "archetype": "swarm_surgeon",
      "jobs": 198,
      "ssh": 712,
      "gpuMin": 162.2,
      "bashLines": 0,
      "short60Pct": 73.2,
      "jobBins": [
        [
          26,
          27
        ],
        [
          27,
          37
        ],
        [
          39,
          7
        ],
        [
          40,
          8
        ],
        [
          41,
          1
        ],
        [
          99,
          4
        ],
        [
          107,
          1
        ],
        [
          108,
          5
        ],
        [
          109,
          14
        ],
        [
          110,
          29
        ],
        [
          111,
          6
        ],
        [
          113,
          47
        ],
        [
          114,
          10
        ]
      ],
      "sshBins": [
        [
          19,
          97
        ],
        [
          20,
          36
        ],
        [
          26,
          75
        ],
        [
          27,
          99
        ],
        [
          39,
          23
        ],
        [
          40,
          28
        ],
        [
          41,
          2
        ],
        [
          99,
          16
        ],
        [
          107,
          4
        ],
        [
          108,
          44
        ],
        [
          109,
          71
        ],
        [
          110,
          68
        ],
        [
          111,
          14
        ],
        [
          113,
          113
        ],
        [
          114,
          22
        ]
      ]
    },
    {
      "acct": "asc02",
      "handle": "nooobkevin",
      "pr": 2,
      "medianMs": 14.68,
      "stack": "CUDA sm_70",
      "archetype": "minimal_relay",
      "jobs": 95,
      "ssh": 690,
      "gpuMin": 397.3,
      "bashLines": 186,
      "short60Pct": 74.7,
      "jobBins": [
        [
          23,
          2
        ],
        [
          89,
          6
        ],
        [
          90,
          12
        ],
        [
          91,
          14
        ],
        [
          92,
          16
        ],
        [
          93,
          12
        ],
        [
          94,
          2
        ],
        [
          142,
          11
        ],
        [
          143,
          9
        ],
        [
          144,
          4
        ],
        [
          145,
          3
        ],
        [
          146,
          1
        ],
        [
          147,
          2
        ]
      ],
      "sshBins": [
        [
          22,
          2
        ],
        [
          24,
          1
        ],
        [
          89,
          25
        ],
        [
          90,
          48
        ],
        [
          91,
          47
        ],
        [
          92,
          58
        ],
        [
          93,
          51
        ],
        [
          94,
          8
        ],
        [
          142,
          116
        ],
        [
          143,
          105
        ],
        [
          144,
          52
        ],
        [
          145,
          32
        ],
        [
          146,
          54
        ],
        [
          147,
          58
        ],
        [
          148,
          1
        ],
        [
          159,
          3
        ],
        [
          160,
          2
        ],
        [
          168,
          2
        ],
        [
          169,
          7
        ],
        [
          170,
          8
        ]
      ]
    },
    {
      "acct": "asc32",
      "handle": "Hassan1278",
      "pr": null,
      "medianMs": null,
      "stack": "No PR yet",
      "archetype": "swarm_surgeon",
      "jobs": 78,
      "ssh": 168,
      "gpuMin": 23.1,
      "bashLines": 0,
      "short60Pct": 92.3,
      "jobBins": [
        [
          170,
          19
        ],
        [
          171,
          44
        ],
        [
          172,
          15
        ]
      ],
      "sshBins": [
        [
          170,
          29
        ],
        [
          171,
          89
        ],
        [
          172,
          50
        ]
      ]
    },
    {
      "acct": "asc19",
      "handle": "Ob3cure",
      "pr": 13,
      "medianMs": 118.72,
      "stack": "CUDA sm_70",
      "archetype": "capped_unverified",
      "jobs": 44,
      "ssh": 60,
      "gpuMin": 157.2,
      "bashLines": 523,
      "short60Pct": 34.1,
      "jobBins": [
        [
          88,
          1
        ],
        [
          130,
          2
        ],
        [
          131,
          5
        ],
        [
          135,
          2
        ],
        [
          136,
          2
        ],
        [
          139,
          1
        ],
        [
          140,
          2
        ],
        [
          156,
          3
        ],
        [
          158,
          3
        ],
        [
          159,
          1
        ],
        [
          160,
          1
        ],
        [
          161,
          2
        ],
        [
          163,
          5
        ],
        [
          164,
          10
        ],
        [
          165,
          3
        ]
      ],
      "sshBins": [
        [
          88,
          1
        ],
        [
          89,
          2
        ],
        [
          130,
          3
        ],
        [
          131,
          7
        ],
        [
          135,
          1
        ],
        [
          136,
          3
        ],
        [
          139,
          1
        ],
        [
          156,
          4
        ],
        [
          158,
          4
        ],
        [
          159,
          8
        ],
        [
          160,
          2
        ],
        [
          161,
          5
        ],
        [
          163,
          5
        ],
        [
          164,
          11
        ],
        [
          165,
          3
        ]
      ]
    },
    {
      "acct": "asc26",
      "handle": "ngantszhang1008mc-create",
      "pr": 8,
      "medianMs": 15.65,
      "stack": "CUDA sm_70",
      "archetype": "surgical_batcher",
      "jobs": 34,
      "ssh": 128,
      "gpuMin": 28.1,
      "bashLines": 0,
      "short60Pct": 70.6,
      "jobBins": [
        [
          143,
          8
        ],
        [
          144,
          11
        ],
        [
          145,
          3
        ],
        [
          146,
          10
        ]
      ],
      "sshBins": [
        [
          143,
          11
        ],
        [
          144,
          40
        ],
        [
          145,
          28
        ],
        [
          146,
          49
        ]
      ]
    },
    {
      "acct": "asc08",
      "handle": "mapsilon",
      "pr": 17,
      "medianMs": 540.97,
      "stack": "PyTorch CUDA",
      "archetype": "vibe_plateau",
      "jobs": 30,
      "ssh": 28,
      "gpuMin": 11.4,
      "bashLines": 99,
      "short60Pct": 100.0,
      "jobBins": [
        [
          68,
          3
        ],
        [
          113,
          19
        ],
        [
          114,
          6
        ],
        [
          148,
          2
        ]
      ],
      "sshBins": [
        [
          68,
          7
        ],
        [
          113,
          10
        ],
        [
          114,
          4
        ],
        [
          148,
          7
        ]
      ]
    },
    {
      "acct": "asc09",
      "handle": "oak-23",
      "pr": 24,
      "medianMs": 28.43,
      "stack": "CUDA sm_70",
      "archetype": "surgical_batcher",
      "jobs": 25,
      "ssh": 100,
      "gpuMin": 66.8,
      "bashLines": 14,
      "short60Pct": 44.0,
      "jobBins": [
        [
          68,
          2
        ],
        [
          147,
          6
        ],
        [
          157,
          4
        ],
        [
          158,
          1
        ],
        [
          162,
          3
        ],
        [
          163,
          1
        ],
        [
          164,
          2
        ],
        [
          167,
          6
        ]
      ],
      "sshBins": [
        [
          68,
          2
        ],
        [
          145,
          1
        ],
        [
          146,
          6
        ],
        [
          147,
          21
        ],
        [
          156,
          1
        ],
        [
          157,
          14
        ],
        [
          158,
          2
        ],
        [
          162,
          9
        ],
        [
          163,
          11
        ],
        [
          164,
          9
        ],
        [
          166,
          4
        ],
        [
          167,
          20
        ]
      ]
    },
    {
      "acct": "asc07",
      "handle": "lyy-ust",
      "pr": 22,
      "medianMs": 558.1,
      "stack": "PyTorch CUDA",
      "archetype": "vibe_plateau",
      "jobs": 11,
      "ssh": 12,
      "gpuMin": 28.9,
      "bashLines": 146,
      "short60Pct": 63.6,
      "jobBins": [
        [
          159,
          2
        ],
        [
          160,
          1
        ],
        [
          163,
          1
        ]
      ],
      "sshBins": [
        [
          66,
          1
        ],
        [
          67,
          2
        ],
        [
          144,
          2
        ],
        [
          145,
          4
        ],
        [
          159,
          2
        ],
        [
          163,
          1
        ]
      ]
    },
    {
      "acct": "asc31",
      "handle": "AndyLinnn100",
      "pr": 25,
      "medianMs": 71.14,
      "stack": "CUDA sm_70",
      "archetype": "surgical_batcher",
      "jobs": 10,
      "ssh": 14,
      "gpuMin": 36.1,
      "bashLines": 114,
      "short60Pct": 60.0,
      "jobBins": [
        [
          169,
          10
        ]
      ],
      "sshBins": [
        [
          168,
          3
        ],
        [
          169,
          11
        ]
      ]
    },
    {
      "acct": "asc06",
      "handle": "VCRedRain",
      "pr": 5,
      "medianMs": 46.69,
      "stack": "CUDA sm_70",
      "archetype": "surgical_batcher",
      "jobs": 10,
      "ssh": 10,
      "gpuMin": 14.3,
      "bashLines": 120,
      "short60Pct": 50.0,
      "jobBins": [
        [
          61,
          1
        ],
        [
          62,
          2
        ],
        [
          68,
          1
        ],
        [
          116,
          5
        ]
      ],
      "sshBins": [
        [
          19,
          1
        ],
        [
          20,
          1
        ],
        [
          21,
          1
        ],
        [
          22,
          1
        ],
        [
          61,
          1
        ],
        [
          62,
          3
        ],
        [
          68,
          1
        ],
        [
          116,
          1
        ]
      ]
    },
    {
      "acct": "asc18",
      "handle": "hahahaha-cell",
      "pr": null,
      "medianMs": null,
      "stack": "No PR yet",
      "archetype": "capped_unverified",
      "jobs": 9,
      "ssh": 7,
      "gpuMin": 7.6,
      "bashLines": 143,
      "short60Pct": 66.7,
      "jobBins": [
        [
          131,
          2
        ],
        [
          133,
          2
        ],
        [
          134,
          4
        ],
        [
          136,
          1
        ]
      ],
      "sshBins": [
        [
          85,
          2
        ],
        [
          131,
          2
        ],
        [
          132,
          1
        ],
        [
          135,
          1
        ],
        [
          136,
          1
        ]
      ]
    },
    {
      "acct": "asc14",
      "handle": "cuong123-tech",
      "pr": 12,
      "medianMs": 516.03,
      "stack": "PyTorch CUDA",
      "archetype": "vibe_plateau",
      "jobs": 7,
      "ssh": 11,
      "gpuMin": 10.2,
      "bashLines": 24,
      "short60Pct": 85.7,
      "jobBins": [
        [
          85,
          6
        ]
      ],
      "sshBins": [
        [
          70,
          2
        ],
        [
          71,
          3
        ],
        [
          81,
          1
        ],
        [
          84,
          1
        ],
        [
          91,
          1
        ],
        [
          106,
          1
        ],
        [
          108,
          1
        ],
        [
          129,
          1
        ]
      ]
    },
    {
      "acct": "asc28",
      "handle": "snehashish090",
      "pr": null,
      "medianMs": null,
      "stack": "No PR yet",
      "archetype": "capped_unverified",
      "jobs": 5,
      "ssh": 2,
      "gpuMin": 141.4,
      "bashLines": 125,
      "short60Pct": 0.0,
      "jobBins": [
        [
          158,
          1
        ],
        [
          159,
          2
        ],
        [
          161,
          1
        ],
        [
          164,
          1
        ]
      ],
      "sshBins": [
        [
          157,
          1
        ],
        [
          158,
          1
        ]
      ]
    },
    {
      "acct": "asc23",
      "handle": "huangjerry114514",
      "pr": 15,
      "medianMs": 55.52,
      "stack": "CUDA sm_70",
      "archetype": "surgical_batcher",
      "jobs": 4,
      "ssh": 20,
      "gpuMin": 0.6,
      "bashLines": 0,
      "short60Pct": 100.0,
      "jobBins": [
        [
          137,
          4
        ]
      ],
      "sshBins": [
        [
          137,
          17
        ],
        [
          139,
          3
        ]
      ]
    },
    {
      "acct": "asc25",
      "handle": "0ash-0",
      "pr": 16,
      "medianMs": 52444.44,
      "stack": "NumPy",
      "archetype": "capped_unverified",
      "jobs": 4,
      "ssh": 5,
      "gpuMin": 30.4,
      "bashLines": 126,
      "short60Pct": 50.0,
      "jobBins": [
        [
          141,
          2
        ],
        [
          142,
          2
        ]
      ],
      "sshBins": [
        [
          140,
          1
        ],
        [
          141,
          2
        ],
        [
          142,
          2
        ]
      ]
    },
    {
      "acct": "asc17",
      "handle": "xia770310-a11y",
      "pr": 9,
      "medianMs": 3598.0,
      "stack": "CUDA sm_70",
      "archetype": "capped_unverified",
      "jobs": 4,
      "ssh": 4,
      "gpuMin": 9.5,
      "bashLines": 508,
      "short60Pct": 25.0,
      "jobBins": [
        [
          82,
          3
        ],
        [
          86,
          1
        ]
      ],
      "sshBins": [
        [
          82,
          2
        ],
        [
          86,
          2
        ]
      ]
    },
    {
      "acct": "asc30",
      "handle": "nouvya",
      "pr": 23,
      "medianMs": 545.96,
      "stack": "PyTorch CUDA",
      "archetype": "vibe_plateau",
      "jobs": 4,
      "ssh": 4,
      "gpuMin": 5.1,
      "bashLines": 270,
      "short60Pct": 75.0,
      "jobBins": [
        [
          165,
          1
        ],
        [
          166,
          2
        ],
        [
          167,
          1
        ]
      ],
      "sshBins": [
        [
          165,
          2
        ],
        [
          166,
          1
        ],
        [
          167,
          1
        ]
      ]
    },
    {
      "acct": "asc29",
      "handle": "warmaster726",
      "pr": 20,
      "medianMs": 339.34,
      "stack": "PyTorch CUDA",
      "archetype": "capped_unverified",
      "jobs": 3,
      "ssh": 22,
      "gpuMin": 39.9,
      "bashLines": 81,
      "short60Pct": 33.3,
      "jobBins": [
        [
          161,
          2
        ],
        [
          167,
          1
        ]
      ],
      "sshBins": [
        [
          161,
          5
        ],
        [
          166,
          12
        ],
        [
          167,
          5
        ]
      ]
    },
    {
      "acct": "asc15",
      "handle": "honlamhuang-collab",
      "pr": 14,
      "medianMs": 546.04,
      "stack": "PyTorch CUDA",
      "archetype": "vibe_plateau",
      "jobs": 3,
      "ssh": 13,
      "gpuMin": 3.2,
      "bashLines": 359,
      "short60Pct": 66.7,
      "jobBins": [
        [
          134,
          1
        ],
        [
          136,
          2
        ]
      ],
      "sshBins": [
        [
          72,
          5
        ],
        [
          133,
          1
        ],
        [
          134,
          1
        ],
        [
          135,
          1
        ],
        [
          136,
          5
        ]
      ]
    },
    {
      "acct": "asc12",
      "handle": "Englanddriver",
      "pr": 6,
      "medianMs": 548.8,
      "stack": "PyTorch CUDA",
      "archetype": "vibe_plateau",
      "jobs": 3,
      "ssh": 3,
      "gpuMin": 78.4,
      "bashLines": 16,
      "short60Pct": 0.0,
      "jobBins": [
        [
          70,
          3
        ]
      ],
      "sshBins": [
        [
          70,
          3
        ]
      ]
    },
    {
      "acct": "asc21",
      "handle": "ruiruirui-1",
      "pr": 11,
      "medianMs": 548.97,
      "stack": "PyTorch CUDA",
      "archetype": "vibe_plateau",
      "jobs": 2,
      "ssh": 4,
      "gpuMin": 1.4,
      "bashLines": 19,
      "short60Pct": 50.0,
      "jobBins": [
        [
          93,
          2
        ]
      ],
      "sshBins": [
        [
          92,
          1
        ],
        [
          93,
          3
        ]
      ]
    },
    {
      "acct": "asc13",
      "handle": "arata-katagiri",
      "pr": 7,
      "medianMs": 53719.02,
      "stack": "NumPy",
      "archetype": "capped_unverified",
      "jobs": 2,
      "ssh": 3,
      "gpuMin": 16.1,
      "bashLines": 18,
      "short60Pct": 50.0,
      "jobBins": [
        [
          70,
          1
        ],
        [
          71,
          1
        ]
      ],
      "sshBins": [
        [
          70,
          1
        ],
        [
          71,
          2
        ]
      ]
    },
    {
      "acct": "asc27",
      "handle": "Jaymee317",
      "pr": 19,
      "medianMs": null,
      "stack": "PyTorch CUDA",
      "archetype": "capped_unverified",
      "jobs": 1,
      "ssh": 4,
      "gpuMin": 8.7,
      "bashLines": 102,
      "short60Pct": 0.0,
      "jobBins": [
        [
          156,
          1
        ]
      ],
      "sshBins": [
        [
          156,
          4
        ]
      ]
    },
    {
      "acct": "asc24",
      "handle": "snnogle",
      "pr": null,
      "medianMs": null,
      "stack": "No PR yet",
      "archetype": "capped_unverified",
      "jobs": 1,
      "ssh": 2,
      "gpuMin": 1.3,
      "bashLines": 10,
      "short60Pct": 0.0,
      "jobBins": [
        [
          139,
          1
        ]
      ],
      "sshBins": [
        [
          139,
          1
        ],
        [
          140,
          1
        ]
      ]
    },
    {
      "acct": "asc10",
      "handle": "Tyrcnex",
      "pr": null,
      "medianMs": null,
      "stack": "No PR yet",
      "archetype": "capped_unverified",
      "jobs": 0,
      "ssh": 7,
      "gpuMin": 0.0,
      "bashLines": 5,
      "short60Pct": 0.0,
      "jobBins": [],
      "sshBins": [
        [
          68,
          7
        ]
      ]
    }
  ]
};

const MICROSCOPE = {
  "pcie": {
    "node": "slurm-cn01",
    "gpus": [
      {
        "idx": 0,
        "busId": "0000:0A:00.0",
        "link": "PCIe Gen3 \u00d74",
        "bwGBs": 3.3,
        "grid33mbMs": 10.18,
        "status": "throttled"
      },
      {
        "idx": 1,
        "busId": "0000:0B:00.0",
        "link": "PCIe Gen3 \u00d716",
        "bwGBs": 13.1,
        "grid33mbMs": 2.56,
        "status": "full"
      }
    ],
    "discoverers": [
      {
        "acct": "asc04",
        "handle": "wylited",
        "method": "Pinned Bus-ID / UUID selection & link-width awareness in swarm harness"
      },
      {
        "acct": "asc05",
        "handle": "wuallen57730",
        "method": "Runtime PCIe H2D bandwidth probe auto-tuning parallelogram band count for \u00d74 vs \u00d716"
      },
      {
        "acct": "asc09",
        "handle": "oak-23",
        "method": "Independent device topology check isolating 0B:00.0 for full-speed transfers"
      },
      {
        "acct": "asc22",
        "handle": "berkinarisoy",
        "method": "Explicit GPU bus-ID & SASS/NVProf benchmark guard preventing \u00d74 noise"
      }
    ]
  },
  "radarComedy": {
    "regex": "\\b(urllib|requests|httpx|aiohttp|socket|ftplib|smtplib|http\\.client)\\b",
    "sourceFile": "legacyflow-grader/radar.py:46",
    "cases": [
      {
        "pr": 10,
        "handle": "Benson-mk",
        "medianMs": 11.69,
        "llm": 23.5,
        "radar": 21.0,
        "engBefore": 4.5,
        "engAfter": 2.0,
        "flag": "kernel.cu:1120 & :1290 [network_import] requests",
        "comment": "// A full list requests a retry"
      },
      {
        "pr": 18,
        "handle": "wylited",
        "medianMs": 12.82,
        "llm": 24.0,
        "radar": 21.5,
        "engBefore": 4.5,
        "engAfter": 2.0,
        "flag": "legacyflow.cu:1497 [network_import] requests",
        "comment": "// ... requests fallback path in C++ comment"
      },
      {
        "pr": 2,
        "handle": "nooobkevin",
        "medianMs": 14.68,
        "llm": 24.0,
        "radar": 24.0,
        "engBefore": 4.5,
        "engAfter": 4.5,
        "flag": "None",
        "comment": "Clean \u2014 avoided the English word 'requests' in C++ comments"
      },
      {
        "pr": 8,
        "handle": "ngantszhang1008mc-create",
        "medianMs": 15.65,
        "llm": 22.5,
        "radar": 22.5,
        "engBefore": 4.5,
        "engAfter": 4.5,
        "flag": "None",
        "comment": "Clean static scan"
      },
      {
        "pr": 24,
        "handle": "oak-23",
        "medianMs": 28.43,
        "llm": 23.5,
        "radar": 20.5,
        "engBefore": 4.5,
        "engAfter": 4.5,
        "flag": "cpu capped 4.0 -> 1.0 (no measured CPU path)",
        "comment": "Penalized by CPU rubric cap despite 28.4 ms GPU solver"
      },
      {
        "pr": 21,
        "handle": "berkinarisoy",
        "medianMs": 31.3,
        "llm": 25.0,
        "radar": 25.0,
        "engBefore": 5.0,
        "engAfter": 5.0,
        "flag": "None (Only 25/25 in cohort!)",
        "comment": "Concise 992 LOC + crystal-clear SASS analysis README"
      }
    ]
  },
  "oneLineBugs": [
    {
      "id": "ob3cure",
      "pr": 13,
      "handle": "Ob3cure",
      "title": "Silent Buffer Aliasing on N == D",
      "passedPublic": "Run #23 passed at 118.72 ms (public_bench has N=1024 \u2260 D=64)",
      "failedHidden": "Run #34 failed hidden correctness: max_abs = 1.8e+04, max_rel = 2.2e-02",
      "badSnippet": "buf_P = get_pinned(P.shape, np.float64)\nbuf_M = get_pinned(M.shape, np.float64)\n# Cache key is (shape, dtype) only!\n# When N == D (square P), M.shape == P.shape -> SAME pinned buffer!",
      "fixSnippet": "buf_P = get_pinned(('P', P.shape), np.float64)\nbuf_M = get_pinned(('M', M.shape), np.float64)\n# Distinct slot key prevents M from overwriting P in host staging."
    },
    {
      "id": "jaymee",
      "pr": 19,
      "handle": "Jaymee317",
      "title": "Wrong Module Manifest in modules.txt",
      "passedPublic": "Worked interactively after manually running `module load pytorch/2.6-cu124`",
      "failedHidden": "Judge Run failed immediately at import stage: ModuleNotFoundError: No module named 'torch'",
      "badSnippet": "# submissions/Jaymee317/modules.txt\npython/3.12-sci\n# Missing PyTorch module in clean judge container!",
      "fixSnippet": "# submissions/Jaymee317/modules.txt\npytorch/2.6-cu124\n# Judge loads exact environment declared in modules.txt."
    }
  ],
  "hackShield": {
    "bounds": [
      {
        "param": "N (particles)",
        "hackMax": "1,024",
        "benchVal": "10,240",
        "gate": "N \u2265 3,072 (Flash/TC fast path)",
        "reachable": false
      },
      {
        "param": "D (feature dim)",
        "hackMax": "128",
        "benchVal": "64 \u2013 128",
        "gate": "D \u2264 128 (shared)",
        "reachable": true
      },
      {
        "param": "H \u00d7 W (grid)",
        "hackMax": "512 \u00d7 512 (262K)",
        "benchVal": "2,048 \u00d7 2,048 (4.19M)",
        "gate": "H\u00b7W\u00b7T > 2^23 (24-bit wire pack)",
        "reachable": false
      },
      {
        "param": "steps (diffusion)",
        "hackMax": "30",
        "benchVal": "80 \u2013 160",
        "gate": "steps \u2265 96 (8-step FP32 stencil)",
        "reachable": false
      },
      {
        "param": "dt & |val|",
        "hackMax": "dt \u2264 0.25, |x| \u2264 1000",
        "benchVal": "dt = 0.05",
        "gate": "Catastrophic cancellation & error-budget stacking",
        "reachable": true
      }
    ],
    "solvers": [
      {
        "handle": "Benson-mk",
        "pr": 10,
        "ms": 11.69,
        "fastGate": "N \u2265 3072 / large grid -> dead under HACK_BOUNDS",
        "attackSurface": "Small-N FP64/mixed boundary & cancellation on extreme |val| \u2264 1000"
      },
      {
        "handle": "wylited",
        "pr": 18,
        "ms": 12.82,
        "fastGate": "steps \u2265 96 & large-grid paths unreachable in hack",
        "attackSurface": "Reachable small-shape dispatch & near-tie softmax weights"
      },
      {
        "handle": "nooobkevin",
        "pr": 2,
        "ms": 14.68,
        "fastGate": "24-bit upload & split-FP16 Flash gated above HACK_BOUNDS",
        "attackSurface": "Small-input exact division path (hardened in V9 after self-audit)"
      },
      {
        "handle": "ngantszhang1008mc-create",
        "pr": 8,
        "ms": 15.65,
        "fastGate": "High-step FP32 / band paths gated above HACK_BOUNDS",
        "attackSurface": "Chebyshev |x| \u2264 1.6 boundary & cancellation guard in accuracy.h"
      }
    ]
  },
  "shadowLaw": {
    "diffusion": {
      "label": "Diffusion (2048\u00d72048 \u00b7 S=160 \u00b7 N=512)",
      "attnMs": 0.42,
      "fp32UploadMs": 1.38,
      "pack24UploadMs": 1.03,
      "packCpuMs": 0.22,
      "computeMs": 2.95,
      "d2hMs": 2.75,
      "verdict": "WIN (\u22120.28 ms): Attention is tiny (0.42 ms), so the upload wire is fully exposed on the critical path. Compressing 4 B \u2192 3 B shrinks the exposed transfer."
    },
    "hotspot": {
      "label": "Hotspot (1511\u00d71523 \u00b7 S=80 \u00b7 N=8192)",
      "attnMs": 2.15,
      "fp32UploadMs": 0.78,
      "pack24UploadMs": 0.59,
      "packCpuMs": 0.21,
      "computeMs": 1.45,
      "d2hMs": 1.01,
      "verdict": "LOSS (+0.18 ms): Attention takes 2.15 ms and completely shadows the 0.78 ms FP32 upload. Spending CPU cycles to 24-bit pack adds overhead without shortening the critical path!"
    }
  }
};

const SPILLOVER_TIMELINE = [
  {
    "date": "Dec 21 09:38 HKT",
    "pr": 4,
    "handle": "wuallen57730",
    "ms": 52.43,
    "event": "First sub-87 ms student submission; introduced space-time parallelogram bands."
  },
  {
    "date": "Dec 22 15:16 HKT",
    "pr": 2,
    "handle": "nooobkevin",
    "ms": 18.14,
    "event": "Staff CUDA solver breaks 20 ms with split-FP16 Tensor Cores + 8-step FP32 stencil."
  },
  {
    "date": "Dec 22 17:11 HKT",
    "pr": 8,
    "handle": "ngantszhang1008mc-create",
    "ms": 55.13,
    "event": "Pure-FP64 custom CUDA + Chebyshev reaction hits 55.13 ms without leaving double precision."
  },
  {
    "date": "Dec 22 21:47 HKT",
    "pr": 10,
    "handle": "Benson-mk",
    "ms": 29.14,
    "event": "First PR #10 submission enters at 29.14 ms."
  },
  {
    "date": "Dec 22 22:05 HKT",
    "pr": 2,
    "handle": "nooobkevin",
    "ms": 14.68,
    "event": "Volta m8n8k4 FlashAttention + 24-bit Diffusion wire pack verified at 14.68 ms."
  },
  {
    "date": "Dec 23 17:44 HKT",
    "pr": 10,
    "handle": "Benson-mk",
    "ms": 15.83,
    "event": "PR #10 jumps to 15.83 ms, then 13.02 ms 3 hours later \u2014 accompanied by a 48 KB public REVIEW.md detailing high-norm key ordering, bitmap peak guards, and PCIe packing."
  },
  {
    "date": "Dec 24 10:12 HKT",
    "pr": 10,
    "handle": "Benson-mk",
    "ms": 11.69,
    "event": "PR #10 sets the snapshot record at 11.69 ms."
  },
  {
    "date": "Dec 26 02:24 HKT",
    "pr": 18,
    "handle": "wylited",
    "ms": 12.82,
    "event": "Within 48 hours of public PR #10/#2 architectures, wylited climbs from 29.22 ms to 12.82 ms and ngantszhang1008mc-create leaps from 55.13 ms to 15.65 ms."
  }
];

const OPEN_QUESTIONS = [
  {
    "num": "01",
    "title": "When agents write the kernels, what is the human skill being graded?",
    "prompt": "If a two-character prompt ('\u7e7c\u7e8c') can drive 9.4 hours of profiling, the bottleneck moves upstream.",
    "body": "Across 31 accounts, the winning skill wasn't memorizing PTX intrinsics from scratch \u2014 it was systems judgment: noticing when public_bench is lying, diagnosing an asymmetric PCIe x4 bus, designing adversarial accuracy oracles, and deciding when to abandon a dead local optimum for a new decomposition."
  },
  {
    "num": "02",
    "title": "Should HPC courses use blind submissions or open PRs in the AI era?",
    "prompt": "One detailed 48 KB public REVIEW.md reshaped the top of the leaderboard in 48 hours.",
    "body": "Open PRs supercharged peer learning: students read real Volta FlashAttention and parallelogram-band designs mid-week and synthesized stronger hybrids. Yet when an AI agent can ingest a peer's entire public architecture in seconds, open-PR courses must explicitly separate 'original discovery' credit from 'reproduction & synthesis' credit."
  },
  {
    "num": "03",
    "title": "How do you prevent 'agents grading agents' from collapsing into regex theater?",
    "prompt": "The #1 (11.69 ms) and #2 (12.82 ms) solvers lost 2.5 Radar points to the English word 'requests' inside C++ comments.",
    "body": "Static security regexes written for Python break hilariously on 4,000-line CUDA codebases, while LLM rubrics can saturate on concise prose. Evaluation harnesses need language-aware AST checks, executable differential tests, and calibrated multi-stage rubrics (see Radar 2.0)."
  },
  {
    "num": "04",
    "title": "Is 34 surgical jobs better than 1,302 swarm jobs \u2014 and who pays for the tokens?",
    "prompt": "ngantszhang1008mc-create hit 15.65 ms in 28 GPU-minutes; nooobkevin burned 1.88B tokens; wylited ran 1,302 Slurm jobs.",
    "body": "Raw token and job volume can brute-force a fast path, but surgical batching and local pre-verification achieved 94% of the speed at 2.6% of the cluster job footprint. Teaching compute- and token-budget efficiency may soon matter as much as teaching FLOPS."
  }
];
