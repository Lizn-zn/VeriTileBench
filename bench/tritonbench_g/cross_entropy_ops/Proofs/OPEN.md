# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.CrossEntropyOps.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。正反向两对各自启动同一个 program `(row, block)`，带运行时 smoothing、lse_square_scale、logit_scale 与 total_classes 标量；IO 与 RealCorrect 相同；admissible 保留旧正向定理的块大小与输出分离条件，反向无额外条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两对单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
