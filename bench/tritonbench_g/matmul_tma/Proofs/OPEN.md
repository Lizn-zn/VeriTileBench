# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.TritonBenchG.MatmulTma.StaticCheckedV2.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧各启动唯一的 program（pid 0）；IO 为 FP16 的 A、B 块与按选定精度输出的 C 块；无额外 admissible 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生指令集、任意剩余代数与任一 profile 下证明两份单 program 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
