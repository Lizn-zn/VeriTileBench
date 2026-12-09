# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整调度：输出非空时先启动完整主 grid，因果调用再启动上三角清理 grid（两次 launch 按序；沿用旧 native IO 的 program id、numPids 与清空寄存器）；IO 为旧 native IO 的四个输入与 FP32 输出及其读写掩码；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意非 matmul 代数 `rest`、参数与配置证明完整调度（含清理 launch）的 native 执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
