# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AddValue.Contiguous.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 旧的局部 ADD-COMMUTE 定理只在实际加法位置满足 finite guard 时给出执行一致性；尚需把该 guard 由 StandardInputs 和输入加载推出，并证明本公开 IO 的 TraceSafe、完整写回及 frame。 常量 10 的实际舍入也需证明满足 guard。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

**Candidate：** 是：交换加法操作数。未提供 GPU 加速计时，不视为 GPU 实测优化。
