# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Examples.StableLogSumExp.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 旧 FP.LogSumExp.Rules 的对数/指数变换与分支 guard 不在当前表中。Proofs/Unconditional 中的旧模型未证明 AdmitsTable，不能直接 refutes；需要整表见证或相应数值引理。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

