# Olivia-pi — LegacyFlow

I used PyTorch 2.6 with CUDA 12.4 and FP64 throughout. Computing P @ M once
avoids repeating the feature transform for every particle pair. Row-wise
softmax and a second matrix product give the weighted features. Indexed
accumulation handles particles sharing a cell. Four periodic shifts read
the same grid before each update, and zero steps leave the injected field intact.

## Public benchmark

On a V100 PCIe 32 GB at 150 W with four CPU threads, all four public cases
passed, including the hotspot cases. Maximum reported absolute and relative
errors were 1.14e-13 and 1.24e-12. The five public_bench times were 6.24,
6.30, 6.01, 5.59 and 5.80 ms. The median was **6.01 ms**, compared with
256.34 ms for my NumPy version. These are public measurements only.

ChatGPT and Codex helped develop the implementation, interpret the benchmark
logs and prepare the submission.
