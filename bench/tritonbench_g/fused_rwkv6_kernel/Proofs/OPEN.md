# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program 并传入运行时 scale（源码不启动时两侧都为空）；IO 与 RealCorrect 相同；admissible 保留旧定理的尺寸为正条件。旧定理里的原生归约计划与 Python 标量绑定属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生归约计划与标量绑定下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
