# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ReluStridedBuffer.RoundedFP

- **结论：仍 OPEN（公开 IO/序列化条件缺失，已有形式化条件证明与实际顺序差异）。** 不注册无条件 `specification equivalence`，也不注册强 `refutation inequivalence`。原 [公开题面](../FPEquiv.lean) 没有改变。
- **原范围：** 完整 capped grid 的全部 program，两侧独立任取允许的序列化并设置 num_programs；长度 n 的带符号步长 FP32 输入与输出视图，包含空范围及 one-tile / grid-stride 两个分支。公开 admissible=True，也允许重叠的输出地址以及输入输出 footprint 重叠。候选保留原未使用整数 tile count 的常量折叠；未提供 GPU 加速计时。
- **实际迁移结果：** [RoundedConditional.lean](RoundedConditional.lean) 中 `equivalence_of_separate` 是整个原公开 Pair 的条件定理（正长度、合法 signed output view、非零 output stride 以及输入输出 footprint 分离）。它复用 [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 的 `kernel_execution`、`folded_execution`、`programs_execution`、`tiles_success`、`ReluIO.schedule_safe`，将实际 typed 源码的 casts、strict comparison 和边界 mask 接到当前 rounded backend，并为任意两侧序列化证明完整执行、安全、cell 和 exterior frame。没有添加舍入规则；没有将条件并入公开 admissible。
- **具体缺口不是舍入误差：** [RoundedOrderGap.lean](RoundedOrderGap.lean) 的 `serialization_disagrees` 证明 n=513、block=512、两 CTA、独立 X/Y 区域、X stride=1、Y stride=0，前 512 个 FP32 输入为 0，最后一个为 1。输入满足公开 admissible、StandardInputs（2^15）、InBounds 和 InputCells；使用整表 `nearestExactSingle_admitsTable`（含 MMA-ADD-ZERO），原版 [0,1] 和候选 [1,0] 的实际允许 schedule 均安全、成功，但同一观察格分别为 1 和 0。`not_order_independent` 因此证明此合法参数实例不满足 `Pair.Equivalent`。没有使用简化的替代程序或假定 GPU 实测。
- **为什么不能记成强反证：** [RoundedConditional.lean](RoundedConditional.lean) 中 `no_strong_refutation` 对全部 x/y/n 证明 `¬ Pair.Inequivalent`：旧的任意代数 `folded_execution` 使候选可以选择与原版相同的 program 顺序，精确重现其完整运行结果。不同顺序的重叠写入不满足库的“所有候选顺序皆不同”要求。原题必须保留 OPEN，除非用户另行批准修正公开域或 comparator 定义。
- **公理：** 条件定理、实际顺序差异、非独立顺序判定和无强反证定理均附 `#axiomsClean`，仅允许标准基底。
