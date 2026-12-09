# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整调度：前向为一次行 grid launch（带 `eps`）；反向在行数为 0 时不启动，否则依次为权重梯度 grid 与输入梯度行 grid（沿用旧 native IO 的 program id、numPids 与清空寄存器）；IO 为旧 native IO 的五个输入与前向/反向输出窗口；admissible 为旧定理的 native 域（反向且无行时 dw 输入为 0）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意归约拓扑 R 与 epsilon 项，在 native 域上证明完整前向/反向调度的执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
