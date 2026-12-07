# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.DropoutTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 现有证明是旧 source/执行模型下的索引改写。新 Pair 所用 backend/TraceSafe、active IO 输出及 frame 尚未连接；预期不需额外数值规则。 还需核对 signed-int32 keep 输入在 Structural 中的布尔转换；保留旧公开规格的 FP32/int32 选择。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

**Candidate：** 是：整数 block product 交换。未提供 GPU 加速计时，不视为 GPU 实测优化。
