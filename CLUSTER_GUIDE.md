# HKUST ASC Cluster & Slurm Guide

[Challenge README](README.md) · [繁體中文](CLUSTER_GUIDE.zh.md)

A quick guide to registering your SSH key, logging in to `asc-hpc`, running jobs with Slurm, and uploading your solution.

## 1. Get your cluster account (`ascXX`)

Register a public key for this challenge. Never share a private key or password. Keep your name and student email off GitHub.

### Step 1: Pick or create one Ed25519 public key

You need **one** OpenSSH Ed25519 `.pub` line (it starts with `ssh-ed25519 `).

- You can reuse your local `~/.ssh/id_ed25519.pub` if you still have the matching private key. A separate key makes it easier to retire access after the challenge. Never overwrite an existing key.
- To create a new key instead, run on your laptop:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_asc_lab
```

Print the `.pub` line (the file ending in `.pub`, **not** the private key without `.pub`):

```bash
# macOS / Linux (replace id_asc_lab.pub if reusing an existing key like id_ed25519.pub)
cat ~/.ssh/id_asc_lab.pub

# Windows (PowerShell)
Get-Content "$env:USERPROFILE\.ssh\id_asc_lab.pub"
```

### Step 2. Sign in and verify your identity

Open the [Cluster Access portal](https://asc.nooobkevin.fyi/) and sign in with the GitHub account you’ll use for your pull request. If GitHub has already verified your `@connect.ust.hk` or `@ust.hk` address, skip to step 3.

Otherwise, enter your HKUST email and type the six-digit code into the portal within 10 minutes. Check **Junk Email** or **Spam** for `[HKUST ASC]`. You can also use the invite code from the ASC WhatsApp group. Keep both codes private.

### Step 3. Register your public key

Check your full name, paste the `ssh-ed25519` line from step 1 and select **Create my cluster account**. When the portal shows **Active**, use the assigned username wherever this guide says `ascXX`. If setup fails, send the reference number to an organizer.

## 2. Configure SSH (`asc-lab`) and log in

The cluster login host is `slurm.nooobkevin.fyi` on port `2222`.

If you created `id_asc_lab` in step 1, try this on your laptop. Substitute your username and the matching private key path if you reused a key.

```bash
ssh -i ~/.ssh/id_asc_lab -p 2222 ascXX@slurm.nooobkevin.fyi
```

OpenSSH tries standard filenames such as `id_ed25519` and can use keys in your SSH agent. It does not scan for custom filenames. Use `-i` or configure `IdentityFile` below. This alias does not change Git over SSH to `github.com`.

Add an `asc-lab` alias to your laptop's SSH config file:

- **macOS / Linux:** `~/.ssh/config`
- **Windows:** `%USERPROFILE%\.ssh\config` (in PowerShell: `notepad "$env:USERPROFILE\.ssh\config"`)

```sshconfig
Host asc-lab
    HostName slurm.nooobkevin.fyi
    Port 2222
    User ascXX
    IdentityFile ~/.ssh/id_asc_lab
    IdentitiesOnly yes
```

Replace `ascXX` with your assigned username and `~/.ssh/id_asc_lab` with your private key path (on Windows, `~/.ssh/id_asc_lab` works in OpenSSH, or use `C:/Users/<YourName>/.ssh/id_asc_lab`). Then connect with:

```bash
ssh asc-lab
```

On first connection, check the ED25519 host fingerprint before accepting: `SHA256:e55RGMlf+agiQ8UtfynB1kL9OVhsWQ5oxx33xaMV1OQ`. Stop and ask the organizer if it differs.

**Logged in to `slurm-head`?** Return to [Your first Slurm job in the README](README.md#your-first-slurm-job) to copy the starter and run the demo. The rest of this guide covers individual commands and troubleshooting.

## 3. Cluster layout and rules

| Node | Hardware | Role |
| --- | --- | --- |
| `slurm-head` | 4 vCPU, no GPU | SSH login, editing (`vim`, `nano`), `git`/`tmux`, Slurm commands (`sinfo`, `squeue`, `srun`, `sbatch`, `scancel`) |
| `slurm-cn01` | 12 vCPU, 24 GB RAM, 2× Tesla V100-PCIE-32GB | Compute node for interactive and batch GPU jobs |
| `slurm-cn02` | 12 vCPU, 24 GB RAM, 2× Tesla V100-SXM2-32GB | Compute node for interactive and batch GPU jobs |

- **Shared storage (use `$SCRATCH` for large files):** `/home/ascXX`, `/shared`, and `/scratch` (3.6 TB ZFS mirror) are shared across all three nodes, so edits saved on `slurm-head` appear immediately on `slurm-cn01` and `slurm-cn02`.
  - **`/home/ascXX`** shares a small volume with `/shared` and all other students. Keep only lightweight source code, scripts, and Git repos here.
  - **`$SCRATCH` (`/scratch/ascXX`)** is your private (`0700`) directory on the 3.6 TB ZFS mirror (`/scratch` itself is root-managed `0755`). Put large datasets, checkpoints, custom virtual environments (`venv`), heavy build artifacts, Nsight profiling reports (`.nsys-rep`, `.ncu-rep`), and large job outputs in `$SCRATCH`.
  - Login shells export `$SCRATCH` automatically and redirect common caches (`uv`, `pip`, PyTorch, Triton, Numba, Hugging Face, CUDA) to `$SCRATCH/.cache` so `/home` does not fill up silently. Check your usage anytime with `du -sh ~ "$SCRATCH"`.
  - `/tmp` is local to each node, so keep files you need across nodes in `/home/ascXX` or `$SCRATCH`.
- **GPU power and timing:** Both V100 models have a 150 W power cap. PCIe and SXM2 have different memory bandwidth, so compare timings on the same GPU model (`v100_pcie:1` or `v100_sxm2:1`).
- **Rules:**
  1. Never run `eval.py`, benchmarks, or heavy builds on `slurm-head`. Always use `srun` or `sbatch`.
  2. Maximum Slurm wall time is **48 hours**, but request **15 minutes (`--time=00:15:00`)** for normal runs so jobs start quickly and GPUs stay free for others.
  3. Type `exit` to close an interactive `srun` shell as soon as you finish testing.
  4. Keep `/home` lean: store datasets, weights, virtual environments, profiling reports, and large outputs in `$SCRATCH` (`/scratch/ascXX`), and do not inspect other users' directories.

## 4. Copy the starter files (once) and edit

If you do not already have `~/ws26-02-perf-challenge` in your home directory, copy the shared starter folder **once**:

```bash
cp -R /shared/ws26-02-perf-challenge "$HOME/"
cd ~/ws26-02-perf-challenge
```

Do not run `cp -R` again later, or it can overwrite your edits.

Edit `solution.py` on `slurm-head` with `nano solution.py`. If you prefer your own editor, run `rsync` **on your laptop** from the folder where you want to work. The source comes first. The destination comes last. Use `-avn` to preview the transfer before replacing files with `-av`.

```bash
# Download from the cluster
rsync -av asc-lab:ws26-02-perf-challenge/solution.py .
```

```bash
# Upload after editing locally
rsync -av solution.py asc-lab:ws26-02-perf-challenge/
```

`asc-lab:` starts at your cluster home directory. The SSH alias in section 2 supplies your username, port and key. On Windows, use WSL with `rsync` and configure the alias inside WSL, or run the `slurm-head` instructions in the README.

## 5. Software modules and `modules.txt`

The `module` command loads automatically in SSH login shells and interactive `srun` shells.

| Module | Contents |
| --- | --- |
| `python/3.12-sci` | Python 3.12 with `numpy`, `scipy`, `numba` |
| `pytorch/2.6-cu124` | Python 3.12 with PyTorch 2.6.0 (CUDA 12.4), `numpy`, `scipy` |
| `gcc/13` | GCC 13.4, G++, OpenMP, OpenBLAS, `make`, `cmake` |
| `cuda/12.4` | CUDA 12.4 `nvcc`, `cudart`, `cuBLAS` for V100 `sm_70` (auto-loads `gcc/13`) |
| `uv/0.13.16` | `uv` Python environment manager |

`python/3.12-sci` and `pytorch/2.6-cu124` belong to the same Python module family, so loading one replaces the other.

Common CLI, monitoring, and build utilities (`git`, `gh`, `tmux`, `vim`, `nano`, `tree`, `htop`, `glances`, `btop`, `nvtop`, `make`, `cmake`, `ninja`, `gdb`, `strace`, `numactl`, `lstopo`, `rg`, `jq`, `rsync`, `curl`) are installed system-wide on all nodes; compilers and Python stacks stay in `module` so versions remain explicit.

```bash
module avail
module load python/3.12-sci
module list
module purge
```

For batch jobs (`run_slurm.sh`), create a `modules.txt` file at `~/ws26-02-perf-challenge/modules.txt` listing **one module per line**:

- Choose `python/3.12-sci` **or** `pytorch/2.6-cu124`
- Optionally add `gcc/13` and/or `cuda/12.4`

Example `modules.txt`:

```text
pytorch/2.6-cu124
cuda/12.4
```

## 6. Running jobs with Slurm

Use `--gpus-per-node` or `--gpus-per-task` instead of `--gres`.

```bash
# Check node status and queued jobs
sinfo -o "%N %t %c %m %G"
squeue

# Open a 15-minute interactive shell with 1 GPU
srun --partition=gpu --gpus-per-node=1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
nvidia-smi
module load python/3.12-sci
python3 eval.py --suite demo
exit

# Request a specific V100 model or bind 1 GPU per task
srun --partition=gpu --gpus-per-node=v100_pcie:1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
srun --partition=gpu --gpus-per-node=v100_sxm2:1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
srun --partition=gpu --ntasks=1 --gpus-per-task=1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
```

To run the evaluator in the background as a batch job:

```bash
job=$(sbatch --parsable run_slurm.sh)
squeue -j "$job"
cat "slurm-$job.out"
```

`run_slurm.sh` takes **no arguments**. It reads `modules.txt` at the project root and defaults to `python/3.12-sci`.

## 7. Submit on GitHub

Follow [Submit a pull request](README.md#submit-a-pull-request) for the first submission. The two directories have different jobs.

- `~/ws26-02-perf-challenge` on the cluster holds the code you run with Slurm.
- `~/asc-pr` on your laptop or `slurm-head` is the Git clone. Only files under `submissions/<github-handle>/` belong in your PR.

**Before your first commit**, run `git var GIT_AUTHOR_IDENT` in `~/asc-pr`. The name and email become public. To keep personal details private, set `git config --local user.name "$handle"` and use `git config --local user.email "YOUR_NOREPLY_ADDRESS"` with the actual no-reply address from your GitHub email settings.

Your cluster SSH key signs you in to `asc-lab`. Pushing to GitHub requires separate authentication. If you haven't set that up on the cluster, use the laptop `rsync` command in the README and push from there. You can also upload the synced folder to `submissions/` in your fork through GitHub's web interface. Keep personal private keys and tokens off the cluster.

**Updating an open PR?** In a new shell, replace `YourGitHubLogin` with your username and check that the current branch is `submit`.

```bash
cd ~/asc-pr
handle=YourGitHubLogin
dest="submissions/$handle"
git branch --show-current
```

Repeat steps 2 and 3 in the README. `rsync` leaves other files in place, so check `ls "$dest"` for obsolete files before staging. GitHub updates the open PR when you push.

## 8. Troubleshooting

- **`Permission denied (publickey)` when running `ssh`:**
  - Check that `User` matches your assigned `ascXX` account and `Port` is `2222`.
  - Make sure `IdentityFile` points to the **private** key (no `.pub` extension) matching the public key you registered in the portal, and that `IdentitiesOnly yes` is set.
  - On macOS/Linux, fix permissions if SSH warns about an unprotected key: `chmod 600 ~/.ssh/<your_key>`.
  - Run `ssh -v asc-lab` to see which key file SSH actually offered.
- If SSH asks for an account password, stop and check `User` and `IdentityFile`. A prompt for your local key passphrase is normal.
- **`rsync` cannot connect:** Run `ssh asc-lab` from the same terminal. If it fails, check the SSH alias in section 2. If `rsync` is missing on your laptop, use the `slurm-head` option in the README.
- **Job stuck in `PD` (Pending) in `squeue`:** All GPUs may be busy, or you requested too much time/memory. Keep `--time=00:15:00` and `--mem=8G`, and ask classmates to `exit` unused `srun` sessions.
- **`ModuleNotFoundError` or `nvcc: command not found`:** Load the needed module in your interactive `srun` shell, or list it in `modules.txt` for `sbatch run_slurm.sh`.
- **Running low on space or `No space left on device` in `/home`:** Inspect usage with `du -sh ~/* ~/.[!.]* 2>/dev/null | sort -h`, move large files, virtual environments, or `.nsys-rep`/`.ncu-rep` profiles into `$SCRATCH` (`/scratch/$USER`), and delete obsolete outputs.
