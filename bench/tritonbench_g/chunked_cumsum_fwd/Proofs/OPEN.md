# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkedCumsumFwd.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 (batch, chunk, head) grid 上以任意顺序启动所有 program，并传入运行时 dt_min、dt_max；IO 为 dt、rate、可选 bias 输入与两个输出；admissible 保留旧定理的 Sizes（各尺寸 < 2^63）条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 模型与前缀计划下、空规则集中证明两份完整 grid 等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (kernel c hasBias useSoftplus) (jobs c hasBias useSoftplus lower upper)]`。
  - `candidate`: `fun _ => [.ofInvocations (PairSource.candidateKernel c hasBias useSoftplus) (jobs c hasBias useSoftplus lower upper)]`。
- **候选源码说明（公开入口原文）：** The candidate applies the scale first.
- **保留的旧 headline：** `specification chunked_cumsum_scaleFirst_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

核对 `PairSource.original_body/candidate_body`、`Kernel.sourceRun`、`Kernel.grid_correct`：两源仅交换 dA 的乘法操作数，旧完整 grid 的成功/安全与 frame 可以作为迁移路线。但 `Primitives.scan_support` 仅接受旧 `PrefixPlan`（每个 prefix 输入刚好使用一次，`SumTree` 无 padding zero 叶，另有 native fused 节点），实际 Rounded 的 `scanValues` 使用 `Plans.scans` 的 `FP.Equational.ReductionPlan`，允许任意显式 zero padding，如合法 `withSeed`。不能直接把两个 scan 计划或旧 native FMA 解释等同；还需处理旧 `engine = withDefaultPrecision .fp32` 与实际 source 的 literal/precision slot。已在新增 `RoundedSourcePair.lean` 中直接证明当前真实 rounded 后端的乘法交换 `rounded_mul_comm`，并用原源码分解证明 `kernel_congr`（所有可能初态的完整 Option 执行相等、TraceSafe 等价；两侧使用同一真实 M，不走替代 native backend）。这不证明成功执行、独立序列化写回一致或公开外部 frame。尝试将旧 `Primitives.scan_support` 改用实际 scan callback 的执行/读回辅助证明，尚未完成；因此公开题保持 OPEN。
