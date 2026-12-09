# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Examples.FusedSwiglu.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 需证明中间 BF16 scratch store/load/cast 与 fused 中 BF16→FP32 的同值关系，以及 active lane 的安全和 frame。旧 Execution.equivalent 不是新公开 IO 下的证明。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

