# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整源 grid 上以任意顺序启动所有 program；IO 为 Q/K/V/cos/sin/上下文长度/块表输入与原地 Q、间接 K/V cache 输出；admissible 保留旧定理的配置合法性与元数据域条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 指令与任意其余代数下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (Source.decoding_fused_rotary_embedding_kernel (Source.parameters c.shape)) c]`。
  - `candidate`: `fun _ => [launch (Source.decoding_fused_rotary_embedding_kernel_sharedKernel (Source.parameters c.shape)) c]`。
- **候选源码说明（公开入口原文）：** The candidate shares the head-group offset.
- **保留的旧 headline：** `specification kernel_equivalent`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

核对 Source.execution / execution_memory、RawProgram.invocation_memory、RawGrid.schedule_memory。旧 Source.algebra 将 FP32 load/cast 改为 identity；实际需要重放所有 Q/K 与 coefficient 的 cast/load、V 的 load，并把 rawValues/rotationWrites/vWrites 连接到当前 typed cell；然后利用 programWrites ownership 证明任意 grid 的完整 raw memory。原 Config.Valid 足以继续尝试，不宣称不可证。
