# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.EmbeddingTritonKernel.RoundedFP

- **结论：证明。** `specification equivalence`，直接针对公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个 program `pid`（64 个 token、完整的 64 次迭代）；IO 与 RealCorrect 相同；admissible 保留 RealCorrect 的输出布局与有符号 id 条件。旧陈述只比较单个 kernel 的整块内存，这里落到公开 IO 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份源码在整块内存上等价，不假设任何浮点改写。
- **证明路线：** 复用 Legacy 的 `Rewrite.execution_eq` 及地址/64 次循环结构。旧 `Execution.backend` 把 FP32 load 固定为 id、literal 固定为零；新证明不沿用这个替代后端，而是在当前任意真实 Structural 后端显式保留 `fp32Load` 和 FP32 masked-other literal，证明逐迭代成功、安全与 frame；用公开 metadata/weight mask 和 InBounds 推出 AccessContract，最后由 `of_one_program` 连接两侧。
- **范围：** 保留公开选定 pid、64 token 窗口、layout、signed-int32 元数据、数据依赖的权重选择和输出掩码。无新增数值条件；`legal_inputs` 为整表准入且标准界内的非空输入见证。公开结论和见证均通过 `#axiomsClean`。未提供 GPU 加速计时。
