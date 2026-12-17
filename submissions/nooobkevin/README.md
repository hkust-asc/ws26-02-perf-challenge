# <github-handle> — LegacyFlow

- **Stack:** `pytorch/2.6-cu124` 
- **Approach:** test submission 
- **Public benchmark (`v100_pcie`, `eval.py --suite public --trials 5`):**
```bash
asc02@slurm-head:~/ws26-02-perf-challenge$ cat slurm-178.out

Lmod is automatically replacing "python/3.12-sci" with "pytorch/2.6-cu124".


Currently Loaded Modules:
  1) pytorch/2.6-cu124



=== Host, Slurm Allocation & GPU Info ===
Host: slurm-cn01 | CPU: AMD Ryzen Threadripper 1950X 16-Core Processor
Slurm alloc: CPUs=4 | Mem=8192 MiB | GPUs=1 (CUDA_VISIBLE_DEVICES=0)
Node cpuset: 12 logical CPUs (0-5,16-21) | OMP/BLAS threads=4
NUMA: policy: default | cpubind: 0 | membind: 0 1
name, memory.total [MiB], power.limit [W]
Tesla V100-PCIE-32GB, 32768 MiB, 150.00 W
=== Running Public Evaluator ===
[build] Running /home/asc02/ws26-02-perf-challenge/build.sh ...
=== Operation LegacyFlow Evaluator | solution=solution.py | suite=public ===
Case            Shape (N,D,H,W,T)        Status     Time (ms)     MaxAbs     MaxRel
--------------------------------------------------------------------------------------
smoke           (16,8,16,16,3)           PASS          284.33   1.42e-14   1.96e-15
public_small    (128,24,96,96,6)         PASS            4.01   3.55e-14   1.86e-14
public_medium   (256,32,128,128,10)      PASS            2.86   1.71e-13   7.92e-15
public_bench    (1024,64,512,512,20)     PASS           13.11   9.95e-14   1.24e-12

=== Steady-State Benchmark on `public_bench` (1 separate warmup + 5 distinct seeded runs) ===
  Trial 1: 6.80 ms
  Trial 2: 6.71 ms
  Trial 3: 6.61 ms
  Trial 4: 5.94 ms
  Trial 5: 6.13 ms

[PUBLIC SCORE] Median wall time on `public_bench`: 6.61 ms
```
- **Notes / AI usage:** Deepseek v4.1 flash 1214 

