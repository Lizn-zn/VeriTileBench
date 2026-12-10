# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionKernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program；IO 为完整的 Q、K、V、bias 与输出张量；admissible 保留旧定理的 Domain、正 query 块与区域分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与 dot 引擎上、空规则集下证明两份完整 grid 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (Source.kernel p) p]`。
  - `candidate`: `fun _ => [launch (Pair.kernel p) p]`。
- **候选源码说明（公开入口原文）：** The candidate loads the query block before the key loop.
- **保留的旧 headline：** `specification query_early_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy / bridge 迁移（仍 OPEN）

- [RoundedConditional.lean](RoundedConditional.lean) 的 `conditional_equivalent` 已证明完整公开 Pair 的 `EquivalentFor (fun r => AdmitsTable r ∧ CastSlots r)`，不是仅单个 program、仅数值输出或固定 grid 顺序。涵盖安全、成功、两侧完整独立序列化、所有 exact tagged output cells 和 frame。
- [RoundedCastSlots.lean](RoundedCastSlots.lean) 的 `CastSlots` 要求 float16/bfloat16 的无标签 cast 参数与 fp32 tagged cast 参数产生同一舍入结果。实际入口 query 转换及 tail 使用一类 slot，loop probability 转换使用另一类 slot；Legacy 单一 cast port 的适配仍需要上述条件。不能把它当作规则表的普适结论或改公开题面。可能的后续路线是以分阶段 cast port 重新给出单独 query/carry 的 recurrence。
- [RoundedOutputGrid.lean](RoundedOutputGrid.lean) 的 `no_strong_refutation` 直接利用实际同序 kernel 执行一致，排除强反证（不是无条件等价定理）。[RoundedWitness.lean](RoundedWitness.lean) 给出整表合法输入见证和 slot 条件的非空真见证。所有结论均有公理审计；保留 OPEN，不计入 public equivalence。
