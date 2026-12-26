# ruiruirui-1 — LegacyFlow

- **使用环境：** `pytorch/2.6-cu124`，Tesla V100（`slurm-cn02`，SXM2）。
- **实现：** 保持 `solve` 接口及两个输出的 `float64` 类型不变。有 PyTorch CUDA 时三个阶段都在 GPU 上计算；NumPy 向量化实现作为兼容回退。
- **优化方法：**
  1. 用两个矩阵乘法计算 `S = (P M) Pᵀ / sqrt(D)`，代替逐元素的四重循环；逐行减去最大值后用原地运算完成稳定的 softmax，再计算 `U = A P` 和逐行平方和。
  2. 把粒子坐标展平，用 `index_add_` 将能量累加到网格；同一格的多颗粒子全部累加，不修改调用方传入的数组。
  3. 用沿两个轴的周期卷积／向量化运算取得上下左右邻居，所有格点从同一份旧网格同步更新；`steps=0` 时跳过高斯迭代。
  4. 除 GPU 主路径外，NumPy 回退路径复用预分配的 halo 和工作缓冲区，降低逐轮内存分配开销。
- **公开测试（`python3 eval.py --suite public --trials 5`）：**
  - `smoke`：PASS，280.48 ms，MaxAbs `1.42e-14`，MaxRel `1.96e-15`（包含首次 CUDA 初始化开销）。
  - `public_small`：PASS，3.85 ms，MaxAbs `3.55e-14`，MaxRel `1.86e-14`。
  - `public_medium`：PASS，2.35 ms，MaxAbs `1.71e-13`，MaxRel `1.01e-13`。
  - `public_bench`：PASS，11.27 ms，MaxAbs `9.95e-14`，MaxRel `1.24e-12`。
  - `public_bench` 稳态计时：5.53、5.56、5.21、4.81、4.84 ms；中位数 **5.21 ms**。
- **边界检查：** 另外用参考实现对照测试了 `steps=0`、重复坐标、`dt=0`、单粒子、小尺寸及非方形网格，全部满足精度要求，且不修改输入数组。
- **AI 工具说明：** 使用 Codex 辅助重写实现并生成测试；提交者已阅读代码，并在集群 V100 上实际运行公开评测。
