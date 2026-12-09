# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedRecurrentHgrn.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧先以任意顺序启动完整正向 grid，再启动完整反向 grid；IO 与 RealCorrect 相同；admissible 保留旧定理的块大小为正条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意加乘运算证明两份两阶段完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
