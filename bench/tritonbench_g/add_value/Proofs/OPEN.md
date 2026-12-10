# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AddValue.Contiguous.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 旧的局部 ADD-COMMUTE 定理只在实际加法位置满足 finite guard 时给出执行一致性；尚需把该 guard 由 StandardInputs 和输入加载推出，并证明本公开 IO 的 TraceSafe、完整写回及 frame。 常量 10 的实际舍入也需证明满足 guard。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

**Candidate：** 是：交换加法操作数。未提供 GPU 加速计时，不视为 GPU 实测优化。

## 本轮实际数值条件的复核

- [Proofs/FPEquiv.lean](FPEquiv.lean) 新增 `equivalence_of_literal_grid`：若常量 10 在两个实际 rounding slot 的网格中均可表示，使用 `Rounding.exactOn` 消除原先唯一缺少的 slot 等式，随后直接复用 `conditional_equivalence` 完成原 Pair 的全部安全执行、输出和完整 frame。
- `nearest_literal_grid` 通过真正的 round-to-nearest、ties-to-even 网格的整数乘二幂可表示性证明该条件；`equivalence_nearestExactSingle` 在现有满足整表的该解释上给出完整实际 Pair 等价，不是新设计的粗糙舍入。三条定理均有 `#axiomsClean`。
- 公开量词仍覆盖任意整表 rounding；尚未证明其 `none` 和 `some .fp32` 两个 grid 都必含 10，而现有已证明的真实整表解释不提供反例。故仍 OPEN，不扩大 pid=0 单次 launch 的范围或修改公开条件。未提供 GPU 加速计时。
