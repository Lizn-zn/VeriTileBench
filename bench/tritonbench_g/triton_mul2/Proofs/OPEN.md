# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TritonMul2.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 旧 MUL-COMMUTE 限制实际 fp32 乘法操作数有限。需要从 StandardInputs 推出加载值及常量 2 的 guard，连接 TraceSafe、masked output/frame；别名和原地模式保留。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

## VeriTile.Bench.Repairs.TritonMul2.RoundedFP.Inplace

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 旧 MUL-COMMUTE 限制实际 fp32 乘法操作数有限。需要从 StandardInputs 推出加载值及常量 2 的 guard，连接 TraceSafe、masked output/frame；别名和原地模式保留。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

**Candidate：** 是：交换乘法操作数。未提供 GPU 加速计时，不视为 GPU 实测优化。
