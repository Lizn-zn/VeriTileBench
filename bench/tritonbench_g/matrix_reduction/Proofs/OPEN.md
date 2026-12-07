# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.TritonBenchG.MatrixReduction.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧各启动唯一的 program（pid 0）；IO 为输入矩阵与行最大值输出（源码选定的 FP16/FP32 存储）；admissible 保留旧定理的 N>0 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与任一存储类型下证明两份单 program 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
