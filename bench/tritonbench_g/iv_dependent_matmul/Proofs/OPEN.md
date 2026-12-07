# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program，kernel 都是带 live carry 的版本，只是指针阶段调度不同（原调度 vs 任一其他调度）；IO 与 RealCorrect 相同；admissible 保留旧定理的布局与 64 位启动条件。旧定理里的原生剖面属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 剖面下证明同一 live-carry kernel 的两种指针调度等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
