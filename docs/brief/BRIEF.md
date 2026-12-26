# Operation LegacyFlow · Hacking Phase 啟動簡報與復盤手冊

> **HKUST ASC27 訓練賽（`ws26-02-perf-challenge`）**  
> **Hacking 階段啟動時間**：2026-12-27 00:00 HKT  
> **數據快照基準**：2026-12-26 04:36 HKT（來源：`analysis/legacyflow_dataset.json`）  
> **延伸閱讀**：[賽程技術分析](../blog/index.html) ｜ [Agent 工程與叢集觀測](../blog-agents/index.html) ｜ [Radar V2 能力雷達](../radar-v2/index.html) ｜ [互動簡報](./index.html)

---

## 0. 開場鉤子：一場從 53,719 ms 殺到 11.69 ms 的速度革命

過去 10 天裡，在 HKUST ASC27 訓練叢集那 **4 張 V100** 上，發生了什麼？

- **4,595× 跨度**：從 NumPy 純 CPU 的 **53,719.02 ms**，到 PyTorch 高原的 **~545 ms**，一路殺穿 87.62 ms 的官方 CUDA 強基準，最終被壓進 **11.69 ms**。
- **10,524 次 SSH 登入、2,858 個 Slurm 作業、2,873.7 GPU 分鐘（約 47.9 GPU 小時）**。
- **一個顛覆直覺的事實**：在整個比賽裡，**零個人**在 `slurm-head` 上直接跑 `claude` / `codex` / `gemini` CLI；所有衝進頂尖梯隊的選手，全都是**在自己筆電上跑 Agent，透過免互動 SSH 公鑰 + 短時 `srun`/`sbatch` 遙控叢集**。

而今晚 00:00 HKT 開始，遊戲規則徹底翻轉——**我們進入 Hacking Phase（對抗驗證階段）**。不再只是「誰跑得最快」，而是：**誰能構造出合法的邊界反例，把別人的極致優化打回原形；同時守住自己的數值防線？**

---

## 1. 賽前全景快照（截至 2026-12-26 04:36 HKT）

| 指標 | 數值 | 說明 |
| --- | ---: | --- |
| Portal 註冊人數 | **33** | 31 個已開通叢集帳號（`asc02`–`asc32`），2 個待開通 |
| 公開 Open PR | **23** | 另 1 個已關閉由新 PR 取代（共開過 24 個 PR） |
| 排行榜通過（PASS） | **21** | 含示範參考 `nooobkevin`（PR #2, `14.68 ms`）及凌晨剛過關的 `AndyLinnn100`（PR #25, `71.14 ms`） |
| 最新提交未通過（FAIL） | **2** | `Ob3cure`（PR #13，曾跑出 `118.72 ms`，最新 commit 未過 hidden correctness）；`Jaymee317`（PR #19，`modules.txt` 缺少 `pytorch/2.6-cu124` 導致 `ModuleNotFoundError`） |
| 活躍帳號尚未提 PR | **8** | 其中 `hahahaha-cell` 已在公開測資跑到 **5.61 ms**，`Hassan1278` 正密集建構 CUDA v2（已跑 78 個 job） |

### 四大速度梯隊一覽

| 梯隊 | 延遲區間（官方 3-Regime Median） | 代表 PR（GitHub Handle） | 技術特徵 |
| --- | --- | --- | --- |
| **T0 · Sub-16ms 黑科技特區** | `11.69 – 15.65 ms` | `#10 Benson-mk` (`11.69`)、`#18 wylited` (`12.82`)、`#2 nooobkevin` (`14.68`)、`#8 ngantszhang1008mc-create` (`15.65`) | 2-slice / Ozaki Tensor Core + FP64 精修、多步 fitted RK / register 時間分塊、20–24 bit PCIe 壓縮、CUDA Graph、AVX2/OpenMP 主機管線 |
| **T1 · 精銳自寫 CUDA 帶** | `28.43 – 71.14 ms` | `#24 oak-23` (`28.43`)、`#21 berkinarisoy` (`31.30`)、`#4 wuallen57730` (`34.33`)、`#5 VCRedRain` (`46.69`)、`#15 huangjerry114514` (`55.52`)、`#25 AndyLinnn100` (`71.14`) | 全線超越 `87.62 ms` 官方 CUDA 強基準；從 992 行極簡精雕（`#21` 五維滿分 Radar！）到 409 行純 FP64 CUDA（`#25`） |
| **T2 · PyTorch 高原派** | `339.34 – 558.10 ms` | `#20 warmaster726` (`339.34`)、`#12`、`#17`、`#23`、`#14`、`#6`、`#11`、`#22`（`516–558 ms`） | 大多數卡在 `~545 ms`（其中 diffusion stencil 獨佔 `~395 ms`）；`#20` 用 `torch.compile` + CUDAGraph 衝破高原 |
| **T3 · 單卡/CPU 基線** | `3,598 – 53,719 ms` | `#9 xia770310-a11y` (`3,598 ms`)、`#16 0ash-0` (`52,444 ms`)、`#7 arata-katagiri` (`53,719 ms`) | 未融合 CUDA 基礎實作與純 NumPy 基準 |

---

## 2. 叢集與 Agent 取證：`.bash_history` 反比定律

分析 31 個叢集帳號的 SSH 日誌、Slurm 作業記錄與 `.bash_history`，浮現出一條極其戲劇化的規律——**`.bash_history` 越空，排行榜越靠前**。

| 選手（PR） | 官方成績 | SSH 次數 | Slurm Jobs | GPU 分鐘 | `.bash_history` 行數 | 代碼行數 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Benson-mk` (PR #10) | **11.69 ms** | 1,460 | 693 | 967.0 m | **0** | 4,003 |
| `wylited` (PR #18) | **12.82 ms** | 6,234 | 1,302 | 511.2 m | **3** | 9,905 |
| `ngantszhang1008mc-create` (PR #8) | **15.65 ms** | 128 | 34 | 28.1 m | **0** | 2,205 |
| `berkinarisoy` (PR #21) | **31.30 ms** | 794 | 276 | 116.4 m | **8** | 992 |
| `wuallen57730` (PR #4) | **34.33 ms** | 712 | 198 | 162.2 m | **0** | 2,271 |
| `huangjerry114514` (PR #15) | **55.52 ms** | 20 | 4 | 0.6 m | **0** | 1,306 |
| *手動 / PyTorch 高原選手（區間）* | *~545 ms* | *3–60* | *2–44* | *3–157 m* | **120 – 523** | *28 – 684* |

**為什麼？** 因為互動式 SSH 敲指令會寫進 `.bash_history`，而**筆電端 Agent 透過非互動式 `ssh asc-lab "..."` 驅動編譯、壓測、抓取 JSON 指標，根本不會留下互動 shell 歷史**。這場比賽，本質上已經是一場 **Agent Harness 工程的比拚**。

### 五大流派畫像（Archetypes）

1. **重裝 Swarm 艦隊 — `wylited`（PR #18 · `12.82 ms`）**  
   搭出 **127 條獨立 `swarm/` 航道**（每條配備 `LANE_CONTEXT.md` + `OBJECTIVE.md` + `REPORT.md`），其中包含 **15 條專屬紅隊對抗航道**。6,234 次 SSH、1,302 個 Slurm 作業，像航母戰鬥群一樣對設計空間做飽和式探索。
2. **自動化 Tarball 流水線 + 跨模型審查 — `Benson-mk`（PR #10 · `11.69 ms` #1）**  
   把代碼封裝成 **206 次自動推送的 tarball**，在 **14 小時內跑完 689 個 `flow-v16` 作業**，並實踐 **Codex 開發 + Claude 獨立審查（`REVIEW.md`）** 的雙模型閉環，一舉登頂。
3. **34-Job 批處理怪物 & 4-Job 本地 RTX 狙擊手 — `ngantszhang1008mc-create`（PR #8 · `15.65 ms`）＆ `huangjerry114514`（PR #15 · `55.52 ms`）**  
   極致算力經濟學的兩個教科書：`#8` 在登入節點/本地預先編譯 **104 個候選變體**，每個 GPU 作業一口氣批測 **5–9 個候選**，僅用 **34 個 job（28.1 GPU 分鐘）** 就殺進 15.65 ms；`#15` 則在本地 RTX 調通後，整個叢集只跑了 **4 個 `sbatch`（0.6 GPU 分鐘）** 就直接打穿強基準！
4. **極簡 Prompt 多模型接力 & 992 行 SASS 外科醫生 — `nooobkevin`（PR #2 · `14.68 ms`）＆ `berkinarisoy`（PR #21 · `31.30 ms`）**  
   `#2` 僅用 **32 句人類 Prompt** 橫跨 5 個模型接力（Muse → GPT-6.3 Astra → DeepSeek Flash Swarm → Orchestrator V2 → Gemini Pro Neon），消耗 1.88B token、執行 8,896 條命令，甚至用 LP 形式化證明（`swarm-proof`）與「陰影定律（Law of the Shadow）」收斂誤差；`#21` 則以區區 **992 行**高度凝練的 CUDA/C++ 代碼，拿下全場唯一的 **五維全 5.0 滿分 Radar**。
5. **PyTorch 高原派 — PR #6, #11, #12, #14, #17, #22, #23（`516–558 ms`）與破壁者 `#20`（`339.34 ms`）**  
   不寫自訂 CUDA kernel 時，PyTorch eager 執行在 100+ 步 5-point stencil 上撞上約 `395 ms` 的 launch/bandwidth 牆；唯有 `#20 warmaster726` 用 `torch.compile` + CUDAGraph 率先撕開缺口。

---

## 3. 顯微鏡時刻：兩個最精彩的現場故事

### 故事 A：四支隊伍各自破案的「PCIe Gen3 x4 幽靈卡」
在沒有互相通氣的情況下，**4 個獨立帳號（`asc04`、`asc05`、`asc09`、`asc22`）**分別在調優 PCIe 傳輸時發現了同一個詭異現象：同樣是 `slurm-cn01` 節點上的兩張 V100——
- **GPU 0（PCIe `0A:00.0`）**：實際只跑在 **PCIe Gen3 x4（~3.3 GB/s）**！
- **GPU 1（PCIe `0B:00.0`）**：滿血 **PCIe Gen3 x16（~13.1 GB/s）**！

同一個節點、同一型號的 GPU，H2D/D2H 頻寬竟相差 **4 倍**。沒做硬體拓撲驗證就盲目跑 A/B 基準的選手，很容易把「抽到哪張卡」誤判成「某個 kernel 變快或變慢」。**永遠先測硬體，再測演算法。**

### 故事 B：AI 評審 AI 的大型喜劇現場
自動靜態審查腳本 `radar.py` 裡有一條抓網路套件的正則規則：`\brequests\b`。  
結果呢？榜單第一名 `Benson-mk`（PR #10）與第二名 `wylited`（PR #18）的 CUDA 原始碼裡，寫了再正常不過的英文註釋——例如 `// A full list requests a retry`——直接被正則當成 Python `requests` 庫標記為 **`[network_import]`**，導致兩份頂尖工程作品的 `engineering` 雷達分被硬生生鎖死在 **`2.0`**！  
這給我們一個絕佳提醒：**任何自動化評審 / 自動化 Guard 都存在語義盲區——你以為它鎖住了邊界，它可能只是在比對字面。**

---

## 4. Hacking Phase 核心機制與「`HACK_BOUNDS` 護盾」

### 官方反例合約（`spec.py:29`）
- **允許輸入範圍（`HACK_BOUNDS`）**：
  - `N ∈ [1, 1024]`，`D ∈ [1, 128]`
  - `H, W ∈ [2, 512]`
  - `steps ∈ [0, 30]`，`dt ∈ [0.0, 0.25]`
  - `max(|P|, |M|, |grid|) ≤ 1000`，所有數值必須 finite，且 `P, M, grid` 為 `float64`、`coords` 為 `int64`。
- **正確性容差**：與 FP64 參考實作相比，所有輸出須滿足：
  $$|\text{got} - \text{ref}| \le 10^{-6} + 10^{-5} \cdot |\text{ref}|$$
- **本地驗證指令**：
  ```bash
  python3 eval.py --verify-hack my_case.npz --solution submissions/<target>/solution.py
  # Exit 0 = 反例成功擊破 | Exit 1 = 目標防禦成功 | Exit 2 = 超出 HACK_BOUNDS
  ```

### 本次最關鍵的技術反轉：`HACK_BOUNDS` 護盾效應
很多同學以為今晚可以把 Sub-16ms 的極限引擎（2-slice Tensor Core、8-stage fitted RK、21/21/22-bit triplet packing）當成首要靶子。**先算一筆帳：**

> `HACK_BOUNDS` 允許的最大時空體積是 `512 × 512 × 30 = 7,864,320`，**嚴格小於 `2^23 = 8,388,608`**，且 `N ≤ 1024`、`steps ≤ 30`！

這意味著許多為了官方大測資才開啟的「重型黑科技」，在 `HACK_BOUNDS` 內**根本觸發不了**：
- **100% 屏蔽（在 `HACK_BOUNDS` 內全數退回精確 FP64）**：
  - `#2 nooobkevin`（所有極速近似閘門都設在更大維度）
  - `#8 ngantszhang1008mc-create`（近似路徑要求 `H·W·T > 2^23`，`HACK_BOUNDS` 最大僅 7.86M）
  - `#25 AndyLinnn100`（全程純 FP64 CUDA）以及所有 PyTorch / NumPy FP64 方案
- **部分屏蔽（重型引擎被護盾擋住，但內層近似路徑依然可達）**：
  - `#10 Benson-mk`：2-slice TC / 8-stage RK / triplet 被屏蔽；但 **3-digit Ozaki TC（`N∈[768,1024], D∈[44,128]`）+ 24-bit H2D 壓縮 + FP32 8-step stencil** 仍處於可達區！
  - `#18 wylited`：v12 TC / RK / Engine1 被屏蔽；但 **`int24` H2D + FP32 stencil + `c20` D2H 壓縮** 仍處於可達區！
- **直接可達近似攻擊面**：
  - `#5 VCRedRain`、`#21 berkinarisoy`、`#24 oak-23`、`#15 huangjerry114514`、`#4 wuallen57730`（有界 FP32 reaction 路徑），以及 `#13 Ob3cure`（目前在 `N == D` 邊界已有已知失效風險）。

### 給主辦與選手的額外提議：官方尺度展示賽（Official-Scale Exhibition Hack）
既然正式 `HACK_BOUNDS` 屏蔽了最精彩的 Sub-16ms 引擎，我們提議在正式計分之外增設一個 **非計分／加分榮譽軌道（Exhibition Track）**，放寬範圍至 `N ≤ 10240, H,W ≤ 2048, steps ≤ 160`，專門開放大家實測攻防 2-slice TC 與 8-stage fitted RK——讓「陰影定律」與形式化誤差界真正接受全隊檢驗！

---

## 5. 為什麼盲目 Fuzzing Agent 會慘敗？四招聰明的對抗策略

如果直接把目標代碼丟給 Agent 說「幫我 hack / attack 它」，你會踩中兩個坑：
1. **安全護欄誤觸**（來自 `meow-ai-arena` `warehouse` ep5 的經典教訓）：在 prompt 裡頻繁使用 `attack / exploit / hack` 可能觸發部分模型的安全拒答。**解法：改用工程與數值驗證話術——「反例合成（Counterexample Synthesis）與數值邊界驗證（Numerical Boundary Verification）」。**
2. **在死分支上空轉**：隨機亂數（Gaussian/Uniform）幾乎永遠打不到條件閘門與精準抵消點。

### 真正有效的四大數值破防策略
1. **先做可達性切片（Reachability Slicing）**  
   拿 `HACK_BOUNDS` 當約束，先把目標程式裡所有 `if (N >= ...)`, `if (steps >= ...)` 畫成一張可達表。只針對真正會被執行到的近似路徑（codec、低精度張量核心、多項式 reaction、FP32 stencil）構造輸入。
2. **災難性抵消（Catastrophic Cancellation）**  
   回頭看誤差公式：`tol = 1e-6 + 1e-5 * |ref|`。當目標值 `|ref| ≈ 1000` 時，容差寬到 `0.01`；但只要你刻意設計 `grid[r, c] ≈ -energy`，讓最終輸出 **`|ref| → 0`**，相對誤差空間瞬間蒸發，只剩冷冰冰的絕對容差 **`1e-6`**！任何 20-bit / 24-bit 量化雜訊或 FP32 截斷都會立刻現形。（觀察榜單上多個近似解的 `worst_rel ≥ 1.0` 卻勉強 PASS，正是這個機制的前兆！）
3. **二階效應與相關捨入（Second-Order & Correlated-Rounding）**  
   許多自製認證閘門假設誤差是「線性一階展開」或「各步捨入彼此獨立（以 `1/√3` 或隨機遊走估計）」。構造**高曲率輸入**（挑戰 `tanh`/`sin` 局部多項式或線性化閘門），或構造**同號重複座標 / 對齊網格**讓捨入誤差**同向累加**而非互相抵消，就能擊穿樂觀估計的守門員。
4. **多階段誤差預算疊加 & 家族級反例（Budget Stacking & Family Exploits）**  
   分別讓每個階段都「剛好小於個別閘門 1 ULP」，使 `H2D codec 誤差 + Attention 誤差 + Stencil 誤差 + D2H codec 誤差 > 1.0× tol`；並優先攻克**多個方案共用的編解碼模式或近似結構**，一發反例覆蓋整個技術家族。

### 安全且高效的 Agent Prompt 範本（可直接複製）

```text
你是一位數值分析與科學計算驗證工程師。請針對指定實作執行「數值邊界驗證與反例合成（Counterexample Synthesis）」：
1. 先執行可達性切片：僅在 spec.py 的 HACK_BOUNDS（N<=1024, D<=128, H,W<=512, steps<=30, dt<=0.25, |val|<=1000）內，列出所有會被觸發的非 FP64 近似分支、量化編解碼與跳步門檻。
2. 針對每個可達分支，推導其誤差上界與安全閘門的鬆弛處，優先嘗試：
   (a) 災難性抵消（使最終格點值逼近 0，僅剩 atol=1e-6）；
   (b) 相關捨入誤差同向累積與高曲率非線性區間；
   (c) 多階段誤差預算疊加（每關均貼近但低於單關閘門）。
3. 產出可重現的 .npz 測資，並以 `python3 eval.py --verify-hack <case.npz> --solution <target>` 實測，回報精確的 max_abs / max_rel 與觸發分支。
```

---

## 6. 共用叢集 Agent 禮儀 SOP（來自 3,000 個作業的血淚教訓）

我們只有 4 張 V100，卻有 31 個活躍帳號與數十個自動化 Agent。從昨晚至今能撐住 2,858 個作業沒把佇列塞爆，靠的是幾條必須全員遵守的鐵律：

1. **短平快非互動提交**：一律用短時 `srun` / `sbatch`（設定合理 `--time=00:03:00`），**嚴禁開著 `salloc` 或互動 shell 等 LLM 思考時空佔 GPU**。
2. **禁止濫用 `--exclusive`**：單卡驗證與 benchmark 只申請 `--gres=gpu:1`；除非確實需要多卡隔離，絕不鎖死整台節點。
3. **A/B 測試先鎖硬體 / 驗 PCIe**：跑效能對比前先檢查 `nvidia-smi topo` 或 PCIe 頻寬（避開 `slurm-cn01` GPU 0 的 Gen3 x4 陷阱），否則你的 Agent 會被噪音帶偏。
4. **登入節點編譯 + 單 Job 批次跑多候選**：把 `nvcc` 編譯放在本地或登入節點，一個 GPU job 一次連續驗證 **5–9 組反例或候選版本**，把單次排隊開銷攤薄到極致（向 34-job 與 4-job 選手看齊）。

---

## 7. 今晚復盤四問（Kickoff Discussion）

啟動 Hacking Phase 前，我們留 20 分鐘一起正面碰撞四個沒有標準答案的問題：

1. **【能力遷移】Setup Harness + Context vs. 逐行手讀代碼**  
   當 `0 行 .bash_history`、`32 句 Prompt` 和 `127 條 Swarm 航道` 霸佔前排時，2026 年人類系統工程師真正不可替代的技能到底是什麼？是寫出第 992 行 SASS，還是設計出讓 Agent 不會迷路的測試與驗證閉環？
2. **【人機邊界】Hacking 階段只是 Agent 對打 Agent 嗎？**  
   在 `HACK_BOUNDS` 護盾與防線林立的情況下，數值分析直覺（災難性抵消、相關捨入、誤差預算疊加）在哪些環節依然能一擊碾壓暴力 Fuzzing Agent？
3. **【賽制演化】公開 PR vs. 盲交賽制**  
   當所有 PR 公開可見、且 AI 能把「讀懂對手新點子並重寫驗證」的週期壓縮到短短幾小時，未來的高校超算與演算法競賽應該鼓勵開源疊代，還是轉向分段盲交？
4. **【算力經濟學】1,302 Jobs vs. 34 Jobs vs. 4 Jobs**  
   面對 ASC27 決賽有限的節點時間與 API 預算，你會選擇重裝 Swarm 飽和探索、34-Job 批次精算，還是本地開發 + 叢集極簡定點驗證？

---

## 8. 立即行動清單（2026-12-27 00:00 HKT 啟動）

- **尚未提交 PR 的同學**：現在提交仍來得及參與雙向攻防！特別是已跑通公開測資或正在構建 CUDA 版的同學，請先推一個穩健基線 PR。
- **PR #19 排障提醒**：在 `modules.txt` 補上 `pytorch/2.6-cu124` 即可修復 `ModuleNotFoundError`。
- **已經上榜的同學**：先用 `eval.py --verify-hack` **自己先打自己一輪**——把可達路徑列出來，看看自己的誤差守門員能不能扛住 `grid ≈ -energy` 的零值抵消！
- **Hacking Phase 開火**：準備好你的 `.npz` 反例，2026-12-27 00:00 HKT 準時開閘！
