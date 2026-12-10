# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SinComputation.Contiguous.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 中的 `specification equivalence` 直接证明该命名空间的原公开题面。
- **证明路线：** 仅交换 Nat 地址乘积；相同的实际 sine 运算和 FP32 load、store。以实际运行、安全和完整 masked memory/frame 证明接入 of_strict。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。新定理 `equivalence`、合法输入见证 `legal_inputs` 使用标准公理子集；不增加公理或规则。

**Candidate：** 是：整数 block product 交换。未提供 GPU 加速计时，不视为 GPU 实测优化。
