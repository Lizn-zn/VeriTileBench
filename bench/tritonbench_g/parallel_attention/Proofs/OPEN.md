# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ParallelAttentionKernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。前向：完整 grid 的所有 program 作为一次 launch，以任意顺序执行。反向：沿用旧模型的阶段划分，每个 program 先执行 query 阶段再执行 key/value 阶段，各阶段作为按顺序执行的 launch（阶段源码已固定该 program 的 tile 下标）。IO 为所选方向的输入张量与输出；无额外 admissible 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生编译器各阶段代数下证明前向、反向两对程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
