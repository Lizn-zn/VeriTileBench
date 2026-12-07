# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.NestedLoopsProcessing.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。单个完整程序（不设 program id）；IO 为 int32 输入与输出分配及输出；admissible 保留旧定理的 rows*cols>0 与构造器初始数据条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与空规则集下证明两份完整整数程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
