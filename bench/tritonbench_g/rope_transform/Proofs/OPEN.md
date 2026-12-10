# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RopeTransform.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧对每一行启动一个 program，以任意顺序（清空寄存器并设置 num_programs）；IO 与 PublicIO.sourceIO 相同（Q/K 原地更新）；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在所选前向 FMA 原生代数与空规则集下证明两份完整 grid FP32 程序等价。
- **证明路线：** 实际后端下复用原型 T.execution、单行 readback/frame 和 IndexCSE 精确执行/安全关系，证明任意两侧独立且无重复的完整 grid 排列都产生同一初始 Q/K 行的结果；保持 Q/K 原地修改、C/S 不变以及所有已声明 padding。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs`；没有 GPU 加速计时。
