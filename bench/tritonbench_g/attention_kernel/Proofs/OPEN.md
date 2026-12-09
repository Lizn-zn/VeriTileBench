# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionKernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program；IO 为完整的 Q、K、V、bias 与输出张量；admissible 保留旧定理的 Domain、正 query 块与区域分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与 dot 引擎上、空规则集下证明两份完整 grid 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
