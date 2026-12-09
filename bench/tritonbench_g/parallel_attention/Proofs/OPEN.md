# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ParallelAttentionKernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。前向：完整 grid 的所有 program 作为一次 launch，以任意顺序执行。反向：沿用旧模型的阶段划分，每个 program 先执行 query 阶段再执行 key/value 阶段，各阶段作为按顺序执行的 launch（阶段源码已固定该 program 的 tile 下标）。IO 为所选方向的输入张量与输出；无额外 admissible 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生编译器各阶段代数下证明前向、反向两对程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `originalForward`: `fun _ => [.ofJobs (forwardKernel (forwardConfig shape scale)) (forwardJobs shape scale)]`。
  - `candidateForward`: `fun _ => [.ofJobs (Fused.forward (forwardConfig shape scale)) (forwardJobs shape scale)]`。
  - `originalBackward`: `fun _ => KernelLaunch.each (backwardStages shape scale (IOData.queryJob Exact.back ⟨fun _ _ _ _ _ _ _ _ _ => default⟩ shape scale))`。
  - `candidateBackward`: `fun _ => KernelLaunch.each (backwardStages shape scale (Fused.queryJob Exact.back ⟨fun _ _ _ _ _ _ _ _ _ => default⟩ shape scale))`。
- **候选源码说明（公开入口原文）：** The forward candidate fuses the score computation. / The backward candidate fuses the score computation of the query stage.
- **保留的旧 headline：** `specification fused_score_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 具体还要核对 ofJobs 丢弃旧 job.backend/arguments 的定义与真实 runtime 绑定；不得省略必要参数。 需在实际 kernel AST 核对运算次序及每个 literal/cast tag；只有完全相同的舍入输入或已准入的局部等式才可用于全域结果。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
