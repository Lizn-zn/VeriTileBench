# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkGlaFwd.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。旧文件只有五个裸 kernel 对（inter/intra/split/merge/output，各自任意区域与参数，无 IO）。新题目按公开 producer/consumer IO 写成整条 host 流水线：producer 在 K≤256 时为 inter→intra，否则 inter→split→merge，consumer 为 output；每个 grid 一次 launch（ordinary grid 写不相交），按阶段串行；五条题目各只替换一个阶段的 kernel（对应旧五条定理）。旧 IO 中 host 对 attention 与大 K scratch 的清零写成输入通道加 admissible 全零条件。intra 题在 K>256、split/merge 题在 K≤256 时两侧相同。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件含 inter_equiv、intra_equiv、split_equiv、merge_equiv、output_equiv 五条 kernel 级定理（GuardedFragment，空假设表），证明各候选与原 kernel 等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `originalInter`: `fun _ => launches .producer c scale none`。
  - `candidateInter`: `fun _ => launches .producer c scale (some .inter)`。
  - `originalIntra`: `fun _ => launches .producer c scale none`。
  - `candidateIntra`: `fun _ => launches .producer c scale (some .intra)`。
  - `originalSplit`: `fun _ => launches .producer c scale none`。
  - `candidateSplit`: `fun _ => launches .producer c scale (some .split)`。
  - `originalMerge`: `fun _ => launches .producer c scale none`。
  - `candidateMerge`: `fun _ => launches .producer c scale (some .merge)`。
  - `originalOutput`: `fun _ => launches .consumer c scale none`。
  - `candidateOutput`: `fun _ => launches .consumer c scale (some .output)`。
- **候选源码说明（公开入口原文）：** The candidate computes the inter-block dot product first. / The candidate applies the scale first in the diagonal block. / The candidate applies the scale first in the split diagonal block. / The candidate loads the partial blocks first when merging. / The candidate sums the output terms left first.
- **保留的旧 headline：** `specification inter_equiv`, `specification intra_equiv`, `specification split_equiv`, `specification merge_equiv`, `specification output_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
