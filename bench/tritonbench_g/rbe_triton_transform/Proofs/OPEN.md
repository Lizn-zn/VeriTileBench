# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整两轴 grid 上以任意顺序启动所有 program（清空寄存器）；IO 为连续 FP32 输入与输出张量（与 rotationIO 相同）；admissible 保留旧定理的 X≠Y 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意标量运算与载体解释下，对任意合法完整调度证明两份 FP32 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
