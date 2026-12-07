# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ReluTritonKernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 旧 FPObservations.io_equiv 的比较支持及执行观察需要转换到 RoundedExt 比较、StandardInputs 与 masked ProgramIO 的 TraceSafe/frame；没有额外算术变换。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

**Candidate：** 是：将 result 内联到 store。未提供 GPU 加速计时，不视为 GPU 实测优化。
