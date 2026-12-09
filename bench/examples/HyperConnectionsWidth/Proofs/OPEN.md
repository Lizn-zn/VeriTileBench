# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 缺少从 StandardInputs 和模型规则推出实际 logit 除法的有限/非零 guard（tau）、Sinkhorn 每轮规约/除法的 guards 及 kernel 安全；旧局部证明仅在 site domain 下成立。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

## VeriTile.Bench.Examples.HyperConnectionsWidth.RoundedFP.Matrix

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 缺少从 StandardInputs 和模型规则推出实际 logit 除法的有限/非零 guard（tau）、Sinkhorn 每轮规约/除法的 guards 及 kernel 安全；旧局部证明仅在 site domain 下成立。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

