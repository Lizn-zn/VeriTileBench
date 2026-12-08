# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.BmmChunkBwd.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 program（沿用公开 IO 的 program id、numPids 与清空寄存器）；IO 为现有 Algorithm IO 的三个输入与输出窗口（经 `ofAlgorithmAt` 转换，窗口已覆盖整个 grid），Dout/A 按 FP32、residual 与输出按调用 dtype 存储；无输入条件。公开 IO 的 zeroUndef 约定在 rounded-real launch 语义中没有对应项。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下对任意调用与九种 tuning 证明两份完整源码 program 对任意浮点代数等价（含执行失败）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
