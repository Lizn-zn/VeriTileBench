# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsnormFusedLlama.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 `rows` 个行 program（沿用旧 native IO 的 program id、numPids、清空寄存器与运行时 `eps` 参数）；IO 为旧 native IO 的输入、权重与输出窗口；admissible 为旧定理的列数范围与区域分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意归约拓扑与 epsilon 字，在列数范围与区域分离条件下证明完整行调度的 native 执行等价。
- **证明路线：** 复用 RuntimeRow.complete、RuntimeGrid.block_read/frame 和实际 RuntimeCandidate.typed，在给定原范围 0<N≤16384 内直接证明任意独立行排列的输出与完整 frame；保留真实 FP16 输出往返 cast 和 runtime epsilon。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs`；无 GPU 加速计时。
