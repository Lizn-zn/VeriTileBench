# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Examples.FloatDTypeSoftmax.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 实际除法和倒数乘法是 FP64；现有表只有 FP32 DIV-MUL-RCP。缺少 FP64 对应关系及实际分母 guard；若不增加规则，需要整表舍入的反例。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

