# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Examples.LogExp.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 旧 FP.LogExp.Rules 中的 exp/log 消去规则及其 prefix guard 不在当前 RoundedKernelPair 全表中；须证明现有表能推出该关系，或提供一个满足整表、在界内的异值见证。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

