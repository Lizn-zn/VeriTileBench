# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LogSoftmax.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。direction 选择前向或反向；两侧在完整 (行块, K) grid 上以任意顺序启动所有 program；IO 与 IO.grid 相同；admissible 保留旧前向定理的 0<C 条件（反向无条件）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下分别证明前向与反向的单 program 源码与其索引交换版本等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
