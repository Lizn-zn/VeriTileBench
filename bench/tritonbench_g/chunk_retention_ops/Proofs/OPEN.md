# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动 `a` 所选阶段的同一个 program（任意 program id）；IO 与 RealCorrect 相同；admissible 无额外条件（旧定理同样不限定 program id）。旧定理里的原生标量端口、字面量与乘法定律属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 指令与软件乘法定律下证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofJobs a.kernel [PublicIO.launch Exact.back a]]`。
  - `candidate`: `fun _ => [.ofJobs (PairIO.candidateKernel a) [PublicIO.launch Exact.back a]]`。
- **候选源码说明（公开入口原文）：** The candidate multiplies by the scale first in the forward output.
- **保留的旧 headline：** `specification source_candidate_equivalence`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 具体还要核对 ofJobs 丢弃旧 job.backend/arguments 的定义与真实 runtime 绑定；不得省略必要参数。 需在实际 kernel AST 核对运算次序及每个 literal/cast tag；只有完全相同的舍入输入或已准入的局部等式才可用于全域结果。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 实际 rounded 迁移进展（仍 OPEN）

- [RoundedSourcePair.lean](RoundedSourcePair.lean) 利用旧 KernelOutput.source_identity 和 PairIO.candidate_source_identity 复用 sibling 实际 source pair 结果，四个 stage 的真实完整 execution 及 safety iff 均成立；no_strong_refutation 接入原唯一允许 serialization。
- 缺当前实际 backend 的成功、全部 typed block/metadata bounds 与 frame，而非乘法交换规则；旧 native Term/DotPrimitive/observer 不等同于 rounded actual. 仍为原单 program 范围，无强输出反例、未提供 GPU 加速计时。
