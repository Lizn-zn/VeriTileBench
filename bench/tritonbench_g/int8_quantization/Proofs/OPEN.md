# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.Int8Quantization.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧按宿主的启动分块依次启动全部 program（每块的 kernel 按该块参数特化）；IO 与 RealCorrect 相同：FP32 输入行，输出 INT8 行与 FP32 块缩放；admissible 保留旧定理的宽度与块行数为正条件。旧定理里的软件乘法模型属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在 FP32 软件乘法模型下证明两份完整调度程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
