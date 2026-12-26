# Operation LegacyFlow（中文參考版）

[英文主文件](README.md) · [排行榜](https://hkust-asc.github.io/ws26-02-perf-challenge/)

請改寫 `solution.py` 的 `solve`，在兩個輸出均符合誤差要求下，盡量縮短 `legacy_sim.py` 的執行時間。這是 HKUST ASC27 的個人挑戰。想參賽的同學，包括已組隊者，都要在 **2026 年 12 月 27 日星期日香港時間 00:00 前**提交 PR。鼓勵使用 AI 和現成函式庫，但你需要能解釋自己的修改。

## 從這裡開始

1. **第一次使用集群？** 按照[集群指南](CLUSTER_GUIDE.zh.md)第 1、2 節申請帳號，設定 `ssh asc-lab`。
2. **已經登入？** 跟著[集群快速開始](#集群快速開始)跑第一個 Slurm 作業。看到兩行 `PASS` 後，再修改 `solution.py`。
3. 先看[規則與評測環境](#規則與評測環境)，再按[繳交方式](#繳交方式pull-request)提交作品。

## 物理背景

想像每顆粒子都是薄板上的熱源。粒子先比較彼此的特徵，決定各自注入多少能量。同一格的能量會累加。接著，每格與上下左右四格交換能量，也會根據自身數值產生反應。薄板的對邊相連。這是教學用的合成工作負載，並非物理熱傳模型。

延伸閱讀：[GROMACS 的 Particle Mesh Ewald](https://manual.gromacs.org/current/reference-manual/functions/long-range-electrostatics.html) 使用 FFT 處理長程靜電作用。本題不用 FFT。

## 函式介面與 `float64` 數學規格

請維持 [solution.py](solution.py) 中 `solve` 的簽章與回傳型別不變。

```python
def solve(P, M, grid, coords, steps, dt) -> tuple[np.ndarray, np.ndarray]:
    ...
    return final_grid, energy
```

### 輸入與輸出

共有 N 顆粒子，每顆有 D 個特徵，以及一組在 H 行、W 列網格上的座標。兩個輸出都要回傳 NumPy 陣列。

```text
輸入         形狀      型別      用途
P            (N, D)    float64   粒子特徵
M            (D, D)    float64   交互作用矩陣
grid         (H, W)    float64   初始場
coords       (N, 2)    int64     每顆粒子的座標（行、列）
steps        scalar    int       更新次數，steps >= 0
dt           scalar    float     每次更新的時間間隔

輸出         形狀      型別      用途
final_grid   (H, W)    float64   完成所有更新後的場
energy       (N,)      float64   每顆粒子注入的能量
```

以下虛擬碼說明 [legacy_sim.py](legacy_sim.py) 的 FP64 參考計算。

### 1. 計算粒子能量

每顆粒子都會跟所有粒子比較特徵，包括自己。對分數矩陣的每一行分別計算 softmax。

```text
S[i, j]   = sum_{a,b}(P[i, a] * M[a, b] * P[j, b]) / sqrt(D)
A[i, :]   = softmax(S[i, :])
U[i, d]   = sum_j(A[i, j] * P[j, d])
energy[i] = sum_d(U[i, d]^2)
```

### 2. 將能量累加到網格

座標範圍為 `0 <= r < H`、`0 <= c < W`。多顆粒子落在同一格時，必須累加**每一顆**的能量。

```text
current = copy(grid)
for each particle i:
    r, c = coords[i]
    current[r, c] += energy[i]
```

### 3. 以週期性五點差分更新網格

共更新 `steps` 輪。每輪都從上一輪的網格讀取所有數值，超出邊界時繞到對邊。若更新次數為零，直接回傳第 2 步的網格。

```text
repeat steps times:
    next_grid = new array of shape (H, W)
    for each cell (r, c):
        center = current[r, c]
        up     = current[(r - 1) % H, c]
        down   = current[(r + 1) % H, c]
        left   = current[r, (c - 1) % W]
        right  = current[r, (c + 1) % W]

        lap = up + down + left + right - 4.0 * center
        rhs = 0.2 * lap - 0.1 * tanh(center) + 0.05 * sin(center)
        next_grid[r, c] = center + dt * rhs

    current = next_grid
final_grid = current
```

### 誤差檢查

兩個輸出的每個元素都必須是有限值，並符合以下條件。

```text
abs(got - ref) <= 1e-6 + 1e-5 * abs(ref)
```

參考值為零時，允許誤差是 `1e-6`。評測報告中的最大絕對誤差和最大相對誤差只供診斷。

## 集群快速開始

在自己的電腦執行 `ssh asc-lab` 登入 `slurm-head`。登入節點只用來編輯和提交作業。Slurm 負責排隊和分配資源，`srun` 在計算節點 `slurm-cn01` 或 `slurm-cn02` 開啟互動終端。只在計算節點編譯和測試。三台機器共用 `/home/$USER`（共享空間有限，只放輕量程式碼）與 `$SCRATCH`（`/scratch/$USER`，3.6 TB——大型輸出、自建虛擬環境與 profiling 報告請放這裡，詳見 [CLUSTER_GUIDE.zh.md](CLUSTER_GUIDE.zh.md)）。

1. 首次複製共享起始檔案（若家目錄尚未有 `~/ws26-02-perf-challenge`）：

```bash
cp -R /shared/ws26-02-perf-challenge "$HOME/"
cd ~/ws26-02-perf-challenge
```

2. 開啟互動式 GPU 計算終端、載入模組並執行基準 demo：

```bash
srun --partition=gpu --gpus-per-node=1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
module load python/3.12-sci
python3 eval.py --suite demo
exit
```

3. 確認看到兩個 `PASS`，以 `nano solution.py` 修改。原版跑完整測試太慢，先優化再從登入節點提交背景作業：

```bash
job=$(sbatch --parsable run_slurm.sh)
squeue -j "$job"
cat "slurm-$job.out"
```

`PD` 是排隊中，`R` 是執行中。作業離開佇列後再讀取輸出檔。用 `scancel "$job"` 取消作業。互動終端則用 `python3 eval.py --suite public --trials 5`。用 `module avail` 查看軟件，`module load` 選擇當前環境。`run_slurm.sh` 另讀根目錄的 `modules.txt`，每行一個模組：`python/3.12-sci`（預設）或 `pytorch/2.6-cu124`，選填 `gcc/13` 及／或 `cuda/12.4`。申請一張 GPU 用 `--gpus-per-node=1`，每個任務一張用 `--ntasks=1 --gpus-per-task=1`。

## 規則與評測環境

- 可用 NumPy、SciPy、Numba、PyTorch、BLAS、C/C++、OpenMP 或針對 Tesla V100 `sm_70` 的 CUDA。請確認程式使用指定模組就能執行，無需下載。
- **選填編譯腳本：** 若需編譯原生程式碼，請將編譯指令寫在 `build.sh`；`eval.py` 會在匯入 `solution.py` 前自動執行它。
- **誠信規範：** 嚴禁修改 `legacy_sim.py`、`spec.py` 或 `eval.py`，亦不得寫死輸入維度、快取輸出結果或存取評測私有路徑。
- 正式評測使用一張 Tesla V100 PCIe 32 GB、4 vCPU 和 8 GB RAM，限時 15 分鐘。`solve` 計時包含資料傳輸和同步，不含編譯及匯入。
- **計分方式。** 各組工作負載預熱後，用新輸入跑三輪。每輪將三組工作負載的實際耗時相加，涵蓋注意力計算、擴散和重複寫入同一網格。取三輪總耗時的中位數排名，越低越好。所有輸出都須通過驗證，包括預熱。
- **參考成績。** 在正式評測中，Optimized CUDA（混合精度）為 **87.62 ms**，PyTorch CUDA 為 **559.33 ms**，NumPy 為 **44,301.50 ms**。[排行榜](https://hkust-asc.github.io/ws26-02-perf-challenge/) 以 `REF` 標示這些成績，不佔名次。公開測試規模較小，時間無法直接比較。

## 反例檢查（`--verify-hack`）

在計算節點先測自己的程式。範例會將所有粒子放在同一格。可修改 `make_hack_example.py` 來構造反例。`spec.py` 的 `HACK_BOUNDS` 只限制反例：

```bash
python3 make_hack_example.py
python3 eval.py --verify-hack example_hack.npz --solution solution.py
```

結束代碼：`0` 代表反例成功擊破目標、`1` 代表目標通過測試（`[HACK DEFENDED] Target PASSED`）、`2` 代表 `.npz` 輸入超出 `HACK_BOUNDS`。

## 繳交方式（Pull Request）

你的 PR 只能新增 `submissions/<github-handle>/` 這個單層資料夾，不可修改倉庫根目錄的任何檔案：

```text
ws26-02-perf-challenge/            # PR 中不可改動根目錄檔案
├── eval.py, legacy_sim.py, ...
└── submissions/
    └── <github-handle>/           # 須與 GitHub 帳號大小寫一致；不可建子資料夾
        ├── README.md              # 必填：簡述優化方法與公開測試結果
        ├── modules.txt            # 必填：每行一個模組
        ├── solution.py            # 必填：定義 solve(...)
        ├── build.sh               # 選填：編譯原生程式碼的腳本
        └── kernel.cu              # 選填：C/C++/CUDA/Fortran 等原始碼
```

**1. [Fork 比賽倉庫](https://github.com/hkust-asc/ws26-02-perf-challenge/fork)，再 clone 自己的 fork。** 從 `/shared` 複製的起始目錄沒有 Git 歷史。繼續在原目錄測試，另開一份 clone 專門提交 PR。

在自己的電腦或 `slurm-head` 開啟 Bash。如果平時已能在自己的電腦 push 到 GitHub，建議沿用。將 `YourGitHubLogin` 換成你的 GitHub 帳號，大小寫須完全相同。以下設定只需做一次。

```bash
handle=YourGitHubLogin
git clone "https://github.com/$handle/ws26-02-perf-challenge.git" ~/asc-pr
cd ~/asc-pr
git switch -c submit
dest="submissions/$handle"
mkdir -p "$dest"
```

**2. 用 `rsync` 同步測試過的檔案。** 留在同一個終端，按所在位置**二選一**執行。可先用 `-avn` 預覽，再用 `-av` 實際同步。

```bash
# 在自己的電腦，使用 asc-lab SSH 別名
rsync -av asc-lab:ws26-02-perf-challenge/{solution.py,modules.txt} "$dest/"
```

```bash
# 在 slurm-head
rsync -av ~/ws26-02-perf-challenge/{solution.py,modules.txt} "$dest/"
```

在自己的提交目錄**新寫一份** `README.md`，簡述你改了甚麼，並列出公開測試結果。如需編譯，將用到的檔案加入同步清單，例如 `{solution.py,modules.txt,build.sh,kernel.cu}`。只同步指定檔案，便可保留自己寫的報告。

`submissions/<github-handle>/README.md` 內容範例：

```markdown
# <github-handle> — LegacyFlow

- **使用環境：** `pytorch/2.6-cu124`（或 `python/3.12-sci` + `cuda/12.4`）
- **優化方法：** 簡述發現的瓶頸，以及各階段做了哪些改動。
- **公開測試結果（`v100_pcie` 或 `v100_sxm2`，`eval.py --suite public --trials 5`）：**
  - `smoke`、`public_small`、`public_medium`、`public_bench`：全數 PASS（最大絕對／相對誤差：...）
  - `public_bench` 中位數耗時：X.XX ms
- **備註／AI 工具：** 如有使用 AI 工具可簡述用途，以及檢查過的邊界情況（例如 `steps=0`、重複座標）。
```

```bash
nano "$dest/README.md"
git add -- "$dest"
git diff --cached --name-only
```

**3. 核對檔案清單後 push。** 所有檔案都必須直接放在你的提交目錄內。例如 `AdaHPC` 的純 Python 方案應只列出以下三個檔案。

```text
submissions/AdaHPC/README.md
submissions/AdaHPC/modules.txt
submissions/AdaHPC/solution.py
```

`modules.txt` 每行一個模組。`python/3.12-sci` 和 `pytorch/2.6-cu124` 二選一，可另加 `gcc/13`、`cuda/12.4` 或兩者。最多 64 個 UTF-8 文字檔，每檔不超過 1 MiB。請勿加入二進位檔、日誌、本名、學校電郵或集群帳號。Commit 前先確認 [Git 身分與登入方式](CLUSTER_GUIDE.zh.md#7-透過-github-繳交)。

```bash
git commit -m "Submit LegacyFlow solution"
git push -u origin submit
```

**4. 建立 PR。** 從自己 fork 的 `submit` 分支向 `hkust-asc/ws26-02-perf-challenge` 的 `main` 分支開 PR。核對變更後，按 **Create pull request** 才算完成繳交。

### 自動檢查通過之後

**請保持 PR 開啟，勿自行關閉或合併。** 從目錄檢查、主辦方審核、V100 評測到排行榜公布成績，**LegacyFlow Judge** 都會在你的 PR 上更新同一則留言。

**先審核，再評測。** GitHub 只檢查檔案結構、`modules.txt` 語法和 Python 的 `solve` 定義。主辦方審核並批准你的 commit 後，評測系統會自動執行隱藏的正確性測試和正式 V100 效能測試，在同一則留言更新結果，並將有效成績列入排行榜。主辦方可使用 AI 協助內部審核，不影響排行榜上的計時成績。

**沿用同一個 PR。** 截止前如有改進，請[重新同步檔案，將新 commit 推送到 `submit` 分支](CLUSTER_GUIDE.zh.md#7-透過-github-繳交)。每個新 commit 都須重新審核才會評測。即使後續版本未通過，排行榜仍會保留你最快的有效成績。

為保留優化紀錄，有效的 PR 在挑戰期間會保持開啟，結束後由主辦方統一存檔。

## 賽程時程（HKT）與組隊

- **12 月 19 日：** 準備日（帳號與 SSH 金鑰註冊、集群設定、執行基準測試）
- **12 月 20 至 26 日：** 12 月 27 日 00:00 HKT 前開 PR 即可，審核可以稍後完成。
- **12 月 27 至 28 日：** 將合法 `.npz` 反例、目標 PR 和說明私下寄至 `hkustascteam@gmail.com`。反例另行表揚，不改變計時成績。受影響作者可於 29 日 00:00 前修補。
- **2026 年 12 月 29 日至 2027 年 1 月 3 日：** 想配對的同學請私下通知主辦方。每輪依排名先後各邀請一人，雙方同意才配對。原有隊伍可保留。所有認真提交者均可參與，包括沒有排名者。主辦方會協助餘下同學組隊，每隊五位本科生及一位指導老師。
- **1 月 8 日：** 內部確認
- **1 月 10 日：** [ASC27 官方報名截止](https://www.asc-events.net/StudentChallenge/ASC27/Register.php)
