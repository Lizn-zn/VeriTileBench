# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Examples.SoftmaxReciprocal.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 表中有 guarded DIV-MUL-RCP，但缺少证明分母 sum(exp(x-max(x))) 和所有实际分子满足 finite/nonzero guard（包含 libdevice.exp 舍入与 reduction tree），以及写回/安全连接。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

