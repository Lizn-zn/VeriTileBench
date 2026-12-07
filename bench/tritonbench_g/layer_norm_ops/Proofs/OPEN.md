# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LayerNormOps.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。正反向两对各自启动同一个 program `pid`；IO 与 RealCorrect 相同；admissible 保留旧定理的正向/反向可接受条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两对单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
