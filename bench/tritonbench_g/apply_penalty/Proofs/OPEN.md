# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ApplyPenalty.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。每个 program id 单独成题（pid 任意），IO 为该 program 的 gather/scatter 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在 Rewrite.Program 模型上、给定 DIV-MUL-RCP 规则下证明两份源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。候选把除法改为乘倒数，需要规则表中的 DIV-MUL-RCP 及其操作数守卫。
