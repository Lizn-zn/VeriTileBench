# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.IsfiniteKernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个 program `pid`；IO 与 RealCorrect 相同：输入块与布尔分类输出块；admissible 无额外条件，与旧定理一致。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意分类函数证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
