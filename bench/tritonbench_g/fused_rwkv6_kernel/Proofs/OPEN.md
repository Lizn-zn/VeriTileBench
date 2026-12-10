# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 的 `specification equivalence` 直接证明完整公开问题。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program 并传入运行时 scale（源码不启动时两侧都为空）；IO 与 RealCorrect 相同；admissible 保留旧定理的尺寸为正条件。旧定理里的原生归约计划与 Python 标量绑定属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生归约计划与标量绑定下证明两份完整 grid 程序等价。
- **证明范围：** 原公开完整三轴 grid，全部 forward/reverse、initial/final flags、源 runtime scale、独立 key/value pitch 及零 trip 保持不变；当公开空派发时两侧均不启动。

## 迁移前公开接口/旧证明边界核对（历史）

- **当前实际 launch：**
  - `original`: `fun _ => launch (kernel c) c scale`。
  - `candidate`: `fun _ => launch (earlyUKernel c) c scale`。
- **候选源码说明（公开入口原文）：** The candidate forms the u term early.
- **保留的旧 headline：** `specification u_early_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 已验证的完整迁移

- `RoundedCompatibility.lean` 逐条实际 source statement 证明原版 prefix、循环和 finale 的真实 rounded 执行及 trace safety 与旧 typed resolver 一致。不替换实际 runtime scale、存储转换、FP32 乘加/exp 或 reduction plan。`RoundedBridge.lean` 使用通用 range/append backend congruence 完成每个真实 kernel。
- `RoundedWriteIndependence.lean` 在任意实际 reduction callback 上复用旧 `Source.finalMemory` 的独立输入 recurrence 与 masked scatter 证明：每个实际 write cell 值只依赖初始读取 region 和当前 CTA 的 PID，不需要旧 native reduction graph 或固定树假设。
- `FPEquiv.lean` 复用 `Pair.kernel_run`、`Pair.kernel_safe` 和 `Source.source_memory`；通用 `schedule_writes` 加 `unique_owner` 证明任意两侧独立的全部 CTA 排列均安全、成功、所有 cell 匹配并保持 frame。包括原公开空派发、逆序时间循环、初态/终态可选通路。
- `RoundedWitness.lean` 的 `legal_inputs` 是合法整表舍入的真实完整 1×1×1 grid，seed 和 final 启用，精确 input cells 与标准界均成立。
- 全部新结论`#axiomsClean` 检查。不改公开入口、源码、Legacy、数值规则或实数 correctness。候选未提供 GPU 加速计时，不宣称真实加速。
