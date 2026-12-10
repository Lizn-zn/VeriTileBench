# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ReluTritonKernel.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 中的 `specification equivalence` 直接证明该命名空间的原公开题面。
- **证明路线：** 复用 Structural.source_run/fused_run 及 outputState_frame；补齐原 IO 的 active-lane TraceSafe。rounded backend 的 compareLe 由定义存在，不需假定新的比较或数值规则；of_strict_on 迁移。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。新定理 `equivalence`、合法输入见证 `legal_inputs` 使用标准公理子集；不增加公理或规则。

**Candidate：** 是：将 result 内联到 store。未提供 GPU 加速计时，不视为 GPU 实测优化。
