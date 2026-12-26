# HKUST ASC 集群與 Slurm 指南（繁體中文）

[挑戰賽 README](README.zh.md) · [English](CLUSTER_GUIDE.md)

本指南說明如何註冊 SSH 金鑰、登入 `asc-hpc` 集群、使用 Slurm 提交作業，以及上傳最終作品。

## 1. 申請集群帳號（`ascXX`）

請使用 SSH 公鑰申請帳號。切勿將私鑰或密碼傳給任何人，也不要在 GitHub 上公開真實姓名、學校電郵或其他個人資料。

### 步驟 1：準備一把 Ed25519 公鑰

你需要提供**一行** OpenSSH Ed25519 `.pub` 公鑰內容（開頭為 `ssh-ed25519 `）。

- 若本機仍有對應私鑰，可以沿用現有 Ed25519 公鑰，例如 `~/.ssh/id_ed25519.pub`。另建一把方便比賽後單獨停用，切勿覆蓋舊檔。
- 若要建立一組新金鑰，請在本機終端機執行：

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_asc_lab
```

印出 `.pub` 檔的內容（檔名必須以 `.pub` 結尾，**不要**複製沒有 `.pub` 的私鑰）：

```bash
# macOS / Linux（若沿用舊金鑰如 id_ed25519.pub，請替換檔名）
cat ~/.ssh/id_asc_lab.pub

# Windows (PowerShell)
Get-Content "$env:USERPROFILE\.ssh\id_asc_lab.pub"
```

### 步驟 2：登入並驗證身份

開啟[集群註冊網站](https://asc.nooobkevin.fyi/)，使用稍後提交 PR 的 GitHub 帳號登入。若 GitHub 已驗證你的 `@connect.ust.hk` 或 `@ust.hk` 電郵，可直接跳到步驟 3。

否則，請填寫 HKUST 電郵，並在 10 分鐘內回到註冊網站輸入六位數驗證碼。收不到信時，到 **Junk Email** 或 **Spam** 搜尋 `[HKUST ASC]`。你也可以選用 ASC WhatsApp 群內的邀請碼。請勿公開任何驗證碼或邀請碼。

### 步驟 3：登記公鑰

確認全名，貼上步驟 1 的 `ssh-ed25519` 公鑰，按 **Create my cluster account**。頁面顯示 **Active** 後，請將下文的 `ascXX` 換成獲分配的帳號。若開帳失敗，請把頁面上的參考編號交給主辦同學。

## 2. 設定 SSH 別名（`asc-lab`）並登入

集群登入主機為 `slurm.nooobkevin.fyi`，連接埠為 `2222`。

若在步驟 1 建立了 `id_asc_lab`，可在自己的電腦執行以下指令。記得替換帳號，若沿用已有的金鑰，也請換成對應的私鑰路徑。

```bash
ssh -i ~/.ssh/id_asc_lab -p 2222 ascXX@slurm.nooobkevin.fyi
```

OpenSSH 會嘗試標準檔名和 SSH agent 裡的金鑰，不會遍查自訂檔名。可用 `-i` 指定，或依照下方設定 `IdentityFile`。`asc-lab` 別名不影響 Git 連接 `github.com`。

請在本機的 SSH 設定檔加入 `asc-lab` 別名：

- **macOS / Linux：** `~/.ssh/config`
- **Windows：** `%USERPROFILE%\.ssh\config`（在 PowerShell 可用 `notepad "$env:USERPROFILE\.ssh\config"` 開啟）

```sshconfig
Host asc-lab
    HostName slurm.nooobkevin.fyi
    Port 2222
    User ascXX
    IdentityFile ~/.ssh/id_asc_lab
    IdentitiesOnly yes
```

將 `ascXX` 換成你的帳號，並將 `~/.ssh/id_asc_lab` 換成對應的**私鑰**路徑（Windows OpenSSH 支援 `~/.ssh/...`，或可寫為 `C:/Users/<使用者名稱>/.ssh/id_asc_lab`）。之後即可直接連線：

```bash
ssh asc-lab
```

首次連線請核對 ED25519 主機指紋 `SHA256:e55RGMlf+agiQ8UtfynB1kL9OVhsWQ5oxx33xaMV1OQ`。若不符請停止連線並聯絡主辦方。

**已登入 `slurm-head`？** 回到 [README 的集群快速開始](README.zh.md#集群快速開始)，複製起始檔案並執行示範。需要查閱個別指令或排解問題時，可繼續往下看。

## 3. 集群架構與使用規範

| 節點 | 規格 | 用途 |
| --- | --- | --- |
| `slurm-head` | 4 vCPU，無 GPU | SSH 登入、編輯檔案（`vim`、`nano`）、`git`/`tmux`、執行 Slurm 指令（`sinfo`、`squeue`、`srun`、`sbatch`、`scancel`） |
| `slurm-cn01` | 12 vCPU、24 GB RAM、2× Tesla V100-PCIE-32GB | 計算節點，用於互動式與批次 GPU 作業 |
| `slurm-cn02` | 12 vCPU、24 GB RAM、2× Tesla V100-SXM2-32GB | 計算節點，用於互動式與批次 GPU 作業 |

- **共享儲存（大型檔案請優先使用 `$SCRATCH`）：** `/home/ascXX`、`/shared` 與 `/scratch`（3.6 TB ZFS mirror）在三台節點之間共享；在 `slurm-head` 修改的檔案會立即同步出現在 `slurm-cn01` 與 `slurm-cn02`。
  - **`/home/ascXX`** 與 `/shared` 及全體學生共用較小的磁碟空間，請只放輕量的程式碼、腳本與 Git 倉庫。
  - **`$SCRATCH`（`/scratch/ascXX`）** 是系統自動建立的個人私人目錄（`0700`，`/scratch` 本身為 root 管理 `0755`），位於 3.6 TB ZFS mirror。大型資料集、checkpoint、自建虛擬環境（`venv`）、大型編譯產物、Nsight profiling 報告（`.nsys-rep`、`.ncu-rep`）與大型作業輸出請一律放在 `$SCRATCH`。
  - 登入 shell 會自動匯出 `$SCRATCH`，並將常見快取（`uv`、`pip`、PyTorch、Triton、Numba、Hugging Face、CUDA）重導至 `$SCRATCH/.cache`，避免 `/home` 被默默塞滿。隨時可用 `du -sh ~ "$SCRATCH"` 檢查用量。
  - 每台節點的 `/tmp` 各自獨立，需要跨節點保留的檔案請放在 `/home/ascXX` 或 `$SCRATCH`。
- **GPU 功耗與量測：** 兩款 V100 皆設有 150 W 功耗上限。PCIe 與 SXM2 記憶體頻寬不同，比較效能時請固定在同一款 GPU 型號（`v100_pcie:1` 或 `v100_sxm2:1`）。
- **規範：**
  1. 嚴禁在 `slurm-head` 執行 `eval.py`、基準測試或大型編譯，一律透過 `srun` 或 `sbatch` 送往計算節點。
  2. Slurm 單次作業時間上限最長為 **48 小時**，但一般測試請只申請 **15 分鐘（`--time=00:15:00`）**，方便排程快速分配並讓大家共用 GPU。
  3. 互動式 `srun` 測試結束後，請立即輸入 `exit` 歸還 GPU。
  4. 保持 `/home` 精簡：大型資料集、模型權重、虛擬環境（`venv`）、profiling 報告與大量輸出請放在 `$SCRATCH`（`/scratch/ascXX`），也不可查看他人目錄。

## 4. 複製起始檔案（僅需一次）與編輯方式

若你的家目錄尚未有 `~/ws26-02-perf-challenge`，請執行一次複製指令：

```bash
cp -R /shared/ws26-02-perf-challenge "$HOME/"
cd ~/ws26-02-perf-challenge
```

之後請勿重複執行 `cp -R`，以免覆蓋自己的修改。

在 `slurm-head` 可用 `nano solution.py` 直接編輯。如想使用自己的編輯器，請在**自己的電腦**進入工作目錄，再執行 `rsync`。前面是來源，最後是目的地。可先用 `-avn` 預覽，再用 `-av` 實際傳送。

```bash
# 從集群下載
rsync -av asc-lab:ws26-02-perf-challenge/solution.py .
```

```bash
# 在本機改好後上傳
rsync -av solution.py asc-lab:ws26-02-perf-challenge/
```

`asc-lab:` 後面的路徑從集群家目錄開始。第 2 節設定的 SSH 別名已包含帳號、連接埠和金鑰。Windows 使用者可在 WSL 安裝 `rsync` 並在 WSL 內設定別名，或直接採用 README 的 `slurm-head` 做法。

## 5. 軟體模組與 `modules.txt`

`module` 指令在 SSH 登入終端與 `srun` 互動終端皆會自動載入。

| 模組名稱 | 內容 |
| --- | --- |
| `python/3.12-sci` | Python 3.12 含 `numpy`、`scipy`、`numba` |
| `pytorch/2.6-cu124` | Python 3.12 含 PyTorch 2.6.0（CUDA 12.4）、`numpy`、`scipy` |
| `gcc/13` | GCC 13.4、G++、OpenMP、OpenBLAS、`make`、`cmake` |
| `cuda/12.4` | 支援 V100 `sm_70` 的 CUDA 12.4 `nvcc`、`cudart`、`cuBLAS`（會自動載入 `gcc/13`） |
| `uv/0.13.16` | `uv` Python 環境管理工具 |

`python/3.12-sci` 與 `pytorch/2.6-cu124` 屬於同一個 Python 模組家族，載入其中一個會自動取代另一個。

常用指令列、監控與建置工具（`git`、`gh`、`tmux`、`vim`、`nano`、`tree`、`htop`、`glances`、`btop`、`nvtop`、`make`、`cmake`、`ninja`、`gdb`、`strace`、`numactl`、`lstopo`、`rg`、`jq`、`rsync`、`curl`）已預裝在所有節點；編譯器與 Python 科學計算堆疊則維持由 `module` 管理，確保版本明確。

```bash
module avail
module load python/3.12-sci
module list
module purge
```

使用批次腳本 `run_slurm.sh` 時，請在 `~/ws26-02-perf-challenge/modules.txt` 列出需要的模組，**每行一個**：

- 必選其一：`python/3.12-sci` **或** `pytorch/2.6-cu124`
- 選填：`gcc/13` 及／或 `cuda/12.4`

`modules.txt` 範例：

```text
pytorch/2.6-cu124
cuda/12.4
```

## 6. 使用 Slurm 執行作業

申請 GPU 請使用 `--gpus-per-node` 或 `--gpus-per-task`，取代 `--gres`。

```bash
# 查看節點狀態與排隊中的作業
sinfo -o "%N %t %c %m %G"
squeue

# 開啟 15 分鐘、1 張 GPU 的互動式終端
srun --partition=gpu --gpus-per-node=1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
nvidia-smi
module load python/3.12-sci
python3 eval.py --suite demo
exit

# 指定特定 V100 型號，或依任務綁定 1 張 GPU
srun --partition=gpu --gpus-per-node=v100_pcie:1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
srun --partition=gpu --gpus-per-node=v100_sxm2:1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
srun --partition=gpu --ntasks=1 --gpus-per-task=1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
```

若要提交批次作業到背景執行：

```bash
job=$(sbatch --parsable run_slurm.sh)
squeue -j "$job"
cat "slurm-$job.out"
```

`run_slurm.sh` **不接受任何命令列參數**；它會自動讀取專案根目錄的 `modules.txt`，若未指定則預設載入 `python/3.12-sci`。

## 7. 透過 GitHub 繳交

首次繳交請跟著 [README 的繳交步驟](README.zh.md#繳交方式pull-request)操作。兩個目錄各有用途。

- 集群上的 `~/ws26-02-perf-challenge` 用來透過 Slurm 測試程式。
- 自己電腦或 `slurm-head` 上的 `~/asc-pr` 是 Git clone。PR 只應包含 `submissions/<github-handle>/` 內的檔案。

**首次 commit 前**，在 `~/asc-pr` 執行 `git var GIT_AUTHOR_IDENT`。顯示的姓名與電郵會公開。若想保留私隱，可用 `git config --local user.name "$handle"` 設定署名，再用 `git config --local user.email "YOUR_NOREPLY_ADDRESS"` 設定電郵。請將 `YOUR_NOREPLY_ADDRESS` 換成 GitHub 電郵設定頁顯示的 no-reply 地址。

集群 SSH 金鑰用來登入 `asc-lab`。Push 到 GitHub 需另外登入。若集群上尚未設定 GitHub 登入，建議用 README 的本機 `rsync` 指令下載檔案，再從自己的電腦 push。也可透過 GitHub 網頁，將同步好的個人資料夾上傳至自己 fork 的 `submissions/`。請勿將私人金鑰或 token 存放在集群上。

**想更新已提交的 PR？** 如果重新開了終端，請先將 `YourGitHubLogin` 換成自己的 GitHub 帳號，設定目錄並確認目前分支是 `submit`。

```bash
cd ~/asc-pr
handle=YourGitHubLogin
dest="submissions/$handle"
git branch --show-current
```

重複 README 的第 2、3 步。`rsync` 會保留清單以外的檔案。請在 `git add` 前用 `ls "$dest"` 核對目錄，移除已不再需要的舊檔。Push 到同一分支後，GitHub 會更新原本的 PR。

## 8. 常見問題排解

- **`ssh` 顯示 `Permission denied (publickey)`：**
  - 確認 `User` 為分配到的 `ascXX` 帳號，且 `Port` 為 `2222`。
  - 確認 `IdentityFile` 指向的是與註冊網站上登記的公鑰相符的**私鑰**（沒有 `.pub` 副檔名），並已設定 `IdentitiesOnly yes`。
  - 在 macOS／Linux 若出現金鑰權限過鬆的警告，請執行 `chmod 600 ~/.ssh/<your_key>`。
  - 可用 `ssh -v asc-lab` 檢查 SSH 實際送出了哪一把金鑰。
- **`ssh` 要求輸入密碼：** 代表 SSH 未成功比對到你的私鑰，請檢查 `User`、`IdentityFile` 與 `IdentitiesOnly yes`。
- **`rsync` 無法連線：** 在同一個終端執行 `ssh asc-lab`。若連線失敗，請檢查第 2 節的 SSH 別名。若自己的電腦沒有 `rsync`，可採用 README 的 `slurm-head` 做法。
- **作業在 `squeue` 一直顯示 `PD`（排隊中）：** 可能是 GPU 正被佔用，或申請的時間／記憶體過大。一般測試請維持 `--time=00:15:00` 與 `--mem=8G`，並提醒同學用完互動終端後記得 `exit`。
- **出現 `ModuleNotFoundError` 或 `nvcc: command not found`：** 請在 `srun` 互動終端先執行 `module load ...`，或於 `sbatch run_slurm.sh` 前將模組寫入 `modules.txt`。
- **`/home` 空間不足或出現 `No space left on device`：** 用 `du -sh ~/* ~/.[!.]* 2>/dev/null | sort -h` 檢查占用空間的目錄，將大型檔案、虛擬環境或 `.nsys-rep`／`.ncu-rep` 報告移至 `$SCRATCH`（`/scratch/$USER`），並清理過期輸出。
