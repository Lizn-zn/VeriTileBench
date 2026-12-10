# 已反证：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP

- **结论：反证。** [FPEquiv.lean](FPEquiv.lean) 中 `refutation inequivalence (R : Rules) : original parameters ≡[R] candidate parameters` 使用 `RoundedKernelPair.refutes` 和 `strong_counterexample` 直接反驳 [未改变的公开题面](../FPEquiv.lean) 的一个合法具体参数实例；`not_universal` 进一步反驳对所有合法参数的等价命题。并非声称每个参数（例如空 grid）均非等价。
- **范围：** 完整 grid，原公开 C/A、C/B 相离条件全部保留。具体见证 M=N=1、K=96（3 个 K32 block），grid 确有且仅有一个 program，候选的每个允许序列化都已证明安全、成功且观察到不同的完整输出。
- **整表数值见证：** `RoundedCounterexampleValues.lean` 使用共享 `nearestExactSingle`（FP32 普通算术准确，其余格式与 MMA、TF32 按最近舍入、ties-to-even）及合法 `ReductionPlan.withSeed` tree；`nearestExactSingle_admitsTable` 证明承认整张表（含 MMA-ADD-ZERO）。A/B 的非零输入都在绝对值 256 以内，标准界 2^15 的 `input_standard`、exact-cell 和 InBounds 均为已证前提。两条实际路径的第一 block 得 32768+1/256、第二 block 的 dot 得 32768；原版 FP32 普通加法保持 65536+1/256，候选的 live seeded MMA 在此处 ties-to-even 到 65536。第三 block 的 dot -65536 消去大值，最终实际 FP16 分别是 1/256 与 0。`mmaTie` 正式证明该舍入，不引入额外规则或自造粗糙舍入。
- **证明路线：** `RoundedOriginalBridge.lean`、`RoundedCandidateBridge.lean` 分别把 Legacy typed dot 和 dotAcc 的实际 source 分解、loop、完整 execution 与 TraceSafe 接到当前真实后端；复用 `OriginalReal.scheduled_grid`、`scheduled_grid` 及实际 IO 安全定理，使用同一 rounding/plans 和合法 exact-cell 输入。`strong_counterexample` 构造完整公开 `Pair.Inequivalent` 的证据，不以旧 native Word 反证取代。
- **公理/范围：** 公开反证、全参数命题反证、关键数值、执行、安全、见证均用 `#axiomsClean`，只允许 propext、Quot.sound、Classical.choice。原历史 [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 完整保留；此为形式化模型反例，不声称 GPU 逐位差异或加速计时。

## 原始迁移记录（历史）

> # 保留：公开 RoundedKernelPair 题目
>
> ## VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP
>
> - **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
> - **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program（并设置 num_programs）；IO 为 A、B 与输出 C；admissible 保留旧定理的 C≠A、C≠B 条件。旧定理关于 TF32/FP32 收缩的数值前提属于规则，不进入 admissible。
> - **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件对空 FP32 准入表给出反例（refutation），并在收缩规则的数值前提下给出条件等价。
> - **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
>
> ## 本轮公开接口/旧证明边界核对
>
> - **当前实际 launch：**
>   - `original`: `fun _ => [.ofInvocations (Whole.kernel p.request) (jobs (Whole.kernel p.request) p)]`。
>   - `candidate`: `fun _ => [.ofInvocations (Whole.contractedKernel p.request) (jobs (Whole.contractedKernel p.request) p)]`。
> - **候选源码说明（公开入口原文）：** The candidate accumulates the dot product into the live accumulator.
> - **保留的旧 headline：** `refutation source_pair_disproved`, `specification source_pair_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
> - **当前未闭合义务：** 旧反证针对历史语义，不直接反驳当前公开 Pair。缺一个同时满足 AdmitsTable（含 MMA-ADD-ZERO）、StandardInputs、公开 admissible/IO、安全成功实际执行的共享舍入见证，且候选每个允许的 serialization 都不能复现该输出。
> - **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
