# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AddValue.Contiguous.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 两个实际 AST 的常量舍入 slot 不同：原版的 10 是 `M.literal (some .fp32) .real 10`，候选局部变量 y 是 `M.literal none .real 10`。旧 `ProfiledRewrite.engine` 会统一默认精度；RoundedExt 的 `format` 虽然相同，`Rounding` 的不同 tag 仍是独立函数参数，整表未提供该 slot 等式。直接展开实际源码后，已证明 `conditional_equivalence`：在 `AdmitsTable r ∧ r.round none (some .fp32) .real 10 = r.round none none .real 10` 下原 Pair 的安全执行、完整输出及 frame 一致。该条件为充分条件，不宣称必要；尚未构造合法整表反例，也不能登记无条件等价。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。有上述条件定理，未引入任何新假设到公开题面或新增公理。

**Candidate：** 是：交换加法操作数。未提供 GPU 加速计时，不视为 GPU 实测优化。
