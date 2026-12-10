# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MatrixTranspose.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 中的 `specification equivalence` 直接证明该命名空间的原公开题面。
- **证明路线：** 复用 KernelFP.parameters、FPBits.execute 与 frame 证明，补齐由原 InputContract 和公开扁平 IO 推出的两个 source TraceSafe，并将矩阵坐标的输出界限接到公开扁平框。无额外数值假设。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。新定理 `equivalence`、合法输入见证 `legal_inputs` 使用标准公理子集；不增加公理或规则。

**Candidate：** 是：整数行地址乘法交换。未提供 GPU 加速计时，不视为 GPU 实测优化。
