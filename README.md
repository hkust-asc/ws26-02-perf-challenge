# Operation LegacyFlow

[Leaderboard](https://hkust-asc.github.io/ws26-02-perf-challenge/) · [繁體中文](README.zh.md)

Speed up the particle simulation in `legacy_sim.py`. Replace `solve` in `solution.py`, check both outputs, then [open a pull request](#submit-a-pull-request) **before 00:00 HKT on Sunday, 27 December 2026**. We encourage AI tools and existing libraries. You must be able to explain your changes.

This is an individual take-home for HKUST ASC27 training. Everyone seeking a place on a team must submit, including students who already have teammates. You do not need a winning time to join.

## Start here

1. **First time on the cluster?** Follow sections 1 and 2 of the [Cluster Guide](CLUSTER_GUIDE.md) to get your account and set up `ssh asc-lab`.
2. **Already logged in?** [Run your first Slurm job](#your-first-slurm-job). Look for two `PASS` lines before editing `solution.py`.
3. Check the [rules and scoring](#rules-and-evaluation), then [submit your solution](#submit-a-pull-request).

## Background

Imagine a sheet with a heat source at each particle. First, each particle compares its features with every other particle to decide how much energy to deposit. Next, those deposits add up on the sheet. Finally, each cell exchanges energy with its four neighbours and reacts to its own value. The edges wrap around. This is a synthetic workload, not a physical heat model.

For a real particle-to-mesh application, see [Particle Mesh Ewald in GROMACS](https://manual.gromacs.org/current/reference-manual/functions/long-range-electrostatics.html). PME uses FFTs for long-range electrostatics. No FFT is required here.

## Entrypoint and `float64` specification

Keep the `solve` signature and return types in [solution.py](solution.py).

```python
def solve(P, M, grid, coords, steps, dt) -> tuple[np.ndarray, np.ndarray]:
    ...
    return final_grid, energy
```

### Inputs and outputs

Each of the N particles has D features and a position on a grid with H rows and W columns. Return both outputs as NumPy arrays.

```text
Input        Shape     Type      Meaning
P            (N, D)    float64   Particle features
M            (D, D)    float64   Interaction matrix
grid         (H, W)    float64   Initial field
coords       (N, 2)    int64     (row, column) for each particle
steps        scalar    int       Number of updates, steps >= 0
dt           scalar    float     Time per update

Output       Shape     Type      Meaning
final_grid   (H, W)    float64   Field after all updates
energy       (N,)      float64   Energy deposited by each particle
```

The following pseudocode describes the FP64 reference in [legacy_sim.py](legacy_sim.py).

### 1. Compute particle energy

Each particle compares its features with every particle, including itself. Apply softmax across each row of scores.

```text
S[i, j]   = sum_{a,b}(P[i, a] * M[a, b] * P[j, b]) / sqrt(D)
A[i, :]   = softmax(S[i, :])
U[i, d]   = sum_j(A[i, j] * P[j, d])
energy[i] = sum_d(U[i, d]^2)
```

### 2. Add energy to the grid

Coordinates satisfy `0 <= r < H` and `0 <= c < W`. When particles share a cell, add **every** contribution.

```text
current = copy(grid)
for each particle i:
    r, c = coords[i]
    current[r, c] += energy[i]
```

### 3. Apply the periodic five-point stencil

Repeat the update for `steps` rounds. Read all cells from the previous round and wrap around each edge. With zero steps, return the grid from stage 2.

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

### Accuracy check

Every element in both outputs must be finite and satisfy this single tolerance test.

```text
abs(got - ref) <= 1e-6 + 1e-5 * abs(ref)
```

When the reference is zero, the allowed error is `1e-6`. The reported maximum absolute and relative errors are diagnostics.

## Your first Slurm job

Run `ssh asc-lab` on your laptop to log in to `slurm-head`. Edit files there. Slurm queues requests for shared hardware. `srun` opens a shell on a compute node, `slurm-cn01` or `slurm-cn02`. Only build and benchmark there. All three nodes share `/home/$USER` (limited shared space—keep source code small here) and `$SCRATCH` (`/scratch/$USER`, 3.6 TB—put large outputs, custom virtual environments, and profiling files here; see [CLUSTER_GUIDE.md](CLUSTER_GUIDE.md)).

1. Copy the shared starter once (if you do not already have `~/ws26-02-perf-challenge`):

```bash
cp -R /shared/ws26-02-perf-challenge "$HOME/"
cd ~/ws26-02-perf-challenge
```

2. Open an interactive GPU shell, load a module, and run the baseline demo:

```bash
srun --partition=gpu --gpus-per-node=1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
module load python/3.12-sci
python3 eval.py --suite demo
exit
```

3. Check for two `PASS` lines. Edit `solution.py` with `nano solution.py`. The full suite is too slow for the unchanged starter. Once you have a faster version, use `sbatch` on the login node to run all four public tests and five timing trials in the background:

```bash
job=$(sbatch --parsable run_slurm.sh)
squeue -j "$job"
cat "slurm-$job.out"
```

`PD` means waiting, `R` means running. Check the output file again after the job leaves the queue. Cancel with `scancel "$job"`. For an interactive run, repeat step 2 with `python3 eval.py --suite public --trials 5` instead of the demo.

`module avail` lists software. `module load` selects a stack for your current shell. `run_slurm.sh` reads `modules.txt` separately. Choose `python/3.12-sci` (default) or `pytorch/2.6-cu124`. Add `gcc/13` or `cuda/12.4` if needed, one module per line. Request one GPU with `--gpus-per-node=1`, or one per task with `--ntasks=1 --gpus-per-task=1`.

## Rules and evaluation

- Use libraries such as NumPy, SciPy, Numba, PyTorch or BLAS, or write C, C++, OpenMP or CUDA for V100 `sm_70`. Check that your code runs with the listed modules and no downloads.
- **Optional build hook:** If your solution compiles native code, place the build commands in `build.sh`; `eval.py` runs `build.sh` before importing `solution.py`.
- **Integrity:** Do not modify `legacy_sim.py`, `spec.py`, or `eval.py`, hardcode input shapes, cache outputs across calls, or access private grading paths.
- We run reviewed submissions on one Tesla V100 PCIe 32 GB, 4 vCPUs and 8 GB of RAM for up to 15 minutes. We time `solve` including transfers and synchronization. Build and import time do not count.
- **Scoring.** After warming up each workload, we run three trials with fresh inputs. Each trial adds the wall times for three workloads covering attention, diffusion and repeated grid writes. The median of those three totals sets your score. Lower wins. Every output must pass, including warmups.
- **Reference runs.** Optimized CUDA (mixed precision) took **87.62 ms**, PyTorch CUDA took **559.33 ms** and NumPy took **44,301.50 ms** on the official suite. The [leaderboard](https://hkust-asc.github.io/ws26-02-perf-challenge/) marks these runs `REF`. They hold no rank. The smaller public tests measure a different workload.

## Counterexample check (`--verify-hack`)

On a compute node, try a legal input against your own code first. This example places all particles in one cell. Change `make_hack_example.py` to test your own idea within `HACK_BOUNDS` in `spec.py`. Those bounds apply only to counterexamples.

```bash
python3 make_hack_example.py
python3 eval.py --verify-hack example_hack.npz --solution solution.py
```

Exit codes: `0` means the counterexample broke the target, `1` means the target passed (`[HACK DEFENDED] Target PASSED`), and `2` means the `.npz` input violates `HACK_BOUNDS`.

## Submit a pull request

Your PR must add **only** one flat folder under `submissions/<github-handle>/` and leave the root files untouched:

```text
ws26-02-perf-challenge/            # Leave root files unchanged in your PR
├── eval.py, legacy_sim.py, ...
└── submissions/
    └── <github-handle>/           # Match your GitHub username case; no subfolders
        ├── README.md              # Required: brief summary and public results
        ├── modules.txt            # Required: one module per line
        ├── solution.py            # Required: defines solve(...)
        ├── build.sh               # Optional: native build commands
        └── kernel.cu              # Optional: C/C++/CUDA/Fortran source files
```

**1. [Fork this repository](https://github.com/hkust-asc/ws26-02-perf-challenge/fork) and clone your fork.** The starter you copied from `/shared` has no Git history. Keep testing there and use a separate clone for your PR.

Use Bash on your laptop or `slurm-head`. If you already push to GitHub from your laptop, use it here too. Replace `YourGitHubLogin` with your exact GitHub username, including capitalization. Run this setup once.

```bash
handle=YourGitHubLogin
git clone "https://github.com/$handle/ws26-02-perf-challenge.git" ~/asc-pr
cd ~/asc-pr
git switch -c submit
dest="submissions/$handle"
mkdir -p "$dest"
```

**2. Sync your tested files with `rsync`.** In the same shell, run **one** of these commands. Use `-avn` to preview changes before running with `-av`.

```bash
# On your laptop, using the asc-lab SSH alias
rsync -av asc-lab:ws26-02-perf-challenge/{solution.py,modules.txt} "$dest/"
```

```bash
# On slurm-head
rsync -av ~/ws26-02-perf-challenge/{solution.py,modules.txt} "$dest/"
```

Write a **new** `README.md` in your folder. Describe what you changed and report your public test results. If you compile native code, add the files you need to the list, e.g. `{solution.py,modules.txt,build.sh,kernel.cu}`. Syncing only named files keeps your write-up intact.

Example `submissions/<github-handle>/README.md`:

```markdown
# <github-handle> — LegacyFlow

- **Stack:** `pytorch/2.6-cu124` (or `python/3.12-sci` + `cuda/12.4`)
- **Approach:** Briefly describe the bottlenecks you found and what you changed in each stage.
- **Public results (`v100_pcie` or `v100_sxm2`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs/rel error: ...)
  - `public_bench` median wall time: X.XX ms
- **Notes / AI usage:** Tools used (if any) and edge cases checked (e.g. `steps=0`, duplicate coordinates).
```

```bash
nano "$dest/README.md"
git add -- "$dest"
git diff --cached --name-only
```

**3. Check the file list and push.** Every path must be directly inside your folder. For example, a Python-only submission by `AdaHPC` should show exactly these files.

```text
submissions/AdaHPC/README.md
submissions/AdaHPC/modules.txt
submissions/AdaHPC/solution.py
```

In `modules.txt`, list one Python stack (`python/3.12-sci` or `pytorch/2.6-cu124`) and optionally `gcc/13` or `cuda/12.4` or both, one per line. Use at most 64 UTF-8 text files, each at most 1 MiB. Leave out binaries, logs, your name, HKUST email and cluster username. Check your [Git identity and sign-in options](CLUSTER_GUIDE.md#7-submit-on-github) before committing.

```bash
git commit -m "Submit LegacyFlow solution"
git push -u origin submit
```

**4. Open the PR** from your fork’s `submit` branch into `hkust-asc/ws26-02-perf-challenge` → `main`. Review the diff, then click **Create pull request**. Pushing alone does not enter the challenge.

### What happens after the check turns green

**Keep your PR open.** Do not close or merge it yourself. The **LegacyFlow Judge** updates one comment on your PR as it moves through the layout check, organizer review, V100 grading and leaderboard publication.

**Review comes before grading.** GitHub checks only the file layout, `modules.txt` syntax and the Python `solve` definition. Once an organizer reviews and approves your commit, the judge automatically runs the hidden correctness tests and official V100 benchmark, posts the results in the same comment and publishes valid scores. Organizers may use AI to assist their private review. This does not affect your public benchmark time.

**Update the same PR.** Before the deadline, [sync your changes and push new commits to `submit`](CLUSTER_GUIDE.md#7-submit-on-github). Each new commit needs review before grading. The leaderboard keeps your best valid time even if a later commit fails.

Valid PRs stay open throughout the challenge to preserve your optimization history. Organizers handle archiving afterwards.

## Schedule and team matching

All times are Hong Kong time. December dates are in 2026 and January dates are in 2027.

| When | What to do |
| --- | --- |
| By Dec 19 | Get access and run the demo. |
| Dec 20 to 26 | Open your initial PR before Dec 27 at 00:00. Review can happen later. |
| Dec 27 to 28 | Email a valid `.npz`, target PR and explanation to `hkustascteam@gmail.com`. Authors can patch confirmed failures before Dec 29 at 00:00. We credit finders separately, without changing their times. |
| Dec 29 to Jan 3 | Tell the organizers privately if you need teammates. |
| Jan 8 | Confirm team members and advisor with the organizers. |
| Jan 10 | [ASC27 registration deadline](https://www.asc-events.net/StudentChallenge/ASC27/Register.php). |

Every genuine submission qualifies for matching, even without a ranked time. Existing teams can stay together. In each round, students looking for teammates can invite one person each, in leaderboard order. An invitation needs both students' consent. The organizers help anyone still unmatched form teams of five undergraduates with a faculty advisor.
