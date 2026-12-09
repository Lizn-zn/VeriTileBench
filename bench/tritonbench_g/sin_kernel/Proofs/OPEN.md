# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SinKernel.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 的 `specification equivalence` 直接证明原公开 `original ≡[R] candidate`。
- **证明路线：** 两个实际源码仅对整数地址乘法交换因子；直接展开原始和候选 Structural 执行与 TraceSafe，证明每个 active lane 的访存界限、完整 memory 相等和 masked frame。of_strict 适用于任意后端，不需新增数值规则。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。新定理 `equivalence` 和非空真见证 `legal_inputs` 均使用标准公理子集；不增加公理或规则。

**Candidate：** 是：整数 block product 交换。未提供 GPU 加速计时，不视为 GPU 实测优化。
