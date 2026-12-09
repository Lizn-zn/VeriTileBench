# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.BlockSparseAttn.KernelOnly.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整三轴 grid 上以任意顺序启动所有 program，并传入运行时 softmax_scale；IO 为 CSR 行/列表、其选中的 Q/K/V 块与输出块；admissible 保留旧定理的启动几何与 CSR 元数据条件。原版是 Kernels.lean 中的源码本身，不再使用旧证明里的原生表达式降级版本。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生副本代数下，对表达式降级后的源码与候选证明完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
