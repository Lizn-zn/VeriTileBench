# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.NestedLoopsProcessing.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 中 `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。单个完整程序（不设 program id）；IO 为 int32 输入与输出分配及输出；admissible 保留旧定理的 rows*cols>0 与构造器初始数据条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与空规则集下证明两份完整整数程序等价。
- **证明路线：** of_one_program 保留 setPids=false 和原非空整型初始化约束；直接复用 IOProof.equivalent 的安全、完整输出和 frame。仅原单程序完整循环。

- **验证范围：** `#axiomsClean equivalence` 和 `legal_inputs` 采用标准公理子集；没有新增数值规则或公开假设。没有 GPU 加速计时。
