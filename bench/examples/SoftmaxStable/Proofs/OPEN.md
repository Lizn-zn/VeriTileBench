# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Examples.SoftmaxStable.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 缺少 exp 平移关系 exp(x-m)=exp(x)/exp(m) 的舍入版，以及分母 finite/nonzero 和规约 guard；表内 FP32 算术规则不直接包含 exp 平移。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

