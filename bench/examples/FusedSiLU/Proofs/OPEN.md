# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Examples.FusedSiLU.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 旧结构证明需连接共享 scratch IO 的 TraceSafe 和 frame，并核对 FP64 scratch 的 load/store round-trip 与 fused 的寄存器值一致；不能把擦除后的 Real 证明直接搬过来。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

