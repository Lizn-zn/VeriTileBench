# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TritonMul2.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 中的 `specification equivalence` 直接证明该命名空间的原公开题面。
- **证明路线：** 原地和非原地两种实际源码独立证明。乘积的扩展实数精确结果（包括无穷与 NaN）对调操作数相同，保留同一个实际舍入 tag；在任意别名情形下，两个完整 masked scatter 的输出、访存安全和 frame 相同。of_strict_on 不需额外规则。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。新定理 `equivalence`、合法输入见证 `legal_inputs` 使用标准公理子集；不增加公理或规则。

## VeriTile.Bench.Repairs.TritonMul2.RoundedFP.Inplace

- **结论：等价。** `Proofs/FPEquiv.lean` 中的 `specification equivalence` 直接证明该命名空间的原公开题面。
- **证明路线：** 原地和非原地两种实际源码独立证明。乘积的扩展实数精确结果（包括无穷与 NaN）对调操作数相同，保留同一个实际舍入 tag；在任意别名情形下，两个完整 masked scatter 的输出、访存安全和 frame 相同。of_strict_on 不需额外规则。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。新定理 `equivalence`、合法输入见证 `legal_inputs` 使用标准公理子集；不增加公理或规则。

**Candidate：** 是：交换乘法操作数。未提供 GPU 加速计时，不视为 GPU 实测优化。
