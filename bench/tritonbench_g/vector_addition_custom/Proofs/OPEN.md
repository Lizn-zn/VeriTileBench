# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 的 `specification equivalence` 直接证明原公开 `original ≡[R] candidate`。
- **证明路线：** 实际 FP32 加法的两侧先求同一扩展实数结果（含无穷、NaN），再调用相同的舍入 slot；无需另加 finite guard，也未假设 IEEE 位级相等。共享或本地严格执行证明覆盖 mask、成功、整个输出和 frame，使用 of_strict_on。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。新定理 `equivalence` 和非空真见证 `legal_inputs` 均使用标准公理子集；不增加公理或规则。

**Candidate：** 是：交换加法操作数。未提供 GPU 加速计时，不视为 GPU 实测优化。
