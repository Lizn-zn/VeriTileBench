# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MeanReduction.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program（旧的 tiles 置换由 launch 语义吸收）；IO 为压缩输入矩阵与每行均值；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意逐 program FP32 原语族与空规则集下，对完整 grid 的任意置换证明两份程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
