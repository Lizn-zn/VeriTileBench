# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.DropoutTriton.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 中的 `specification equivalence` 直接证明该命名空间的原公开题面。
- **证明路线：** 相同的除法、where、掩码及实际 int keep 读取：仅交换 Nat block product。直接证明两个完整执行、访存安全与逐格内存相等，of_strict 不需额外数值假设。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。新定理 `equivalence`、合法输入见证 `legal_inputs` 使用标准公理子集；不增加公理或规则。

**Candidate：** 是：整数 block product 交换。未提供 GPU 加速计时，不视为 GPU 实测优化。
