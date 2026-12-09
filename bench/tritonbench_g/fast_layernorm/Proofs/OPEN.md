# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FastLayernorm.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：每个 stage 携带 pid，两侧只启动该 pid 的一个 program（与旧 IO 一致）；IO 为该 stage 的掩码行窗口；无额外 admissible 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意归约下证明三个 stage 的单 program 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
