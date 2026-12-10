# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SoftmaxOptimize.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 现有证明是旧 source/执行模型下的索引改写。新 Pair 所用 backend/TraceSafe、active IO 输出及 frame 尚未连接；预期不需额外数值规则。 需要对四个循环的 row-address 相等、边界和 masked tail 进行同一 rounded backend 证明。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

**Candidate：** 是：四个循环里交换整数行地址乘法。未提供 GPU 加速计时，不视为 GPU 实测优化。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.single (softmax_kernel_online_v2_repairedKernel Y X M N (Config.tile N))]`。
  - `candidate`: `fun _ => [.single (softmax_kernel_online_v2_index_commutedKernel Y X M N (Config.tile N))]`。
- **候选源码说明（公开入口原文）：** 是：四个循环里交换整数行地址乘法。未提供 GPU 加速计时，不视为 GPU 实测优化。
- **保留的旧 headline：** `specification softmax_source_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** KernelRewrite.execution 在 ProfiledRewrite.engine 下比较完整运行；现有 IOSafety.after_seed 等证明为 BlockState/Stmt 的实数安全，不是 FP.Structural.TraceSafe。需建立四个实际 forRangeInt 循环到当前 rounded backend 的成功、mask 地址界限与原 IO frame 的连接。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 实际 rounded 迁移进展（仍 OPEN）

- [RoundedSourcePair.lean](RoundedSourcePair.lean) 复用 Legacy ReadableSource.candidate_body，证明每个实际 offset assignment 的整数乘法互换、四个真实 signed loops 的完整运行结果与 TraceSafe iff、实际 pid=0 唯一 serialization 下 no_strong_refutation，未用旧默认精度包装。
- 仍缺 actual success 和每个中间状态的 pure+masked access safety/外部 frame；Legacy IOSafety 是 BlockState 实数安全，不能自动充当当前 Structural.TraceSafe。未改变公开窗口或 M,N 条件。无强输出反例，未提供 GPU 加速计时。
