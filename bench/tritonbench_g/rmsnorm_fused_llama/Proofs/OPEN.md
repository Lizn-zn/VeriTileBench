# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsnormFusedLlama.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 `rows` 个行 program（沿用旧 native IO 的 program id、numPids、清空寄存器与运行时 `eps` 参数）；IO 为旧 native IO 的输入、权重与输出窗口；admissible 为旧定理的列数范围与区域分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意归约拓扑与 epsilon 字，在列数范围与区域分离条件下证明完整行调度的 native 执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
