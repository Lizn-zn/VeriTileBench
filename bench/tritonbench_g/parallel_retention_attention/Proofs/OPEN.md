# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ParallelRetentionAttention.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：tile 为自由参数，两侧只启动该 tile 的一个 program（与旧 IO 一致）；IO 为该 program 的输入窗口与输出分片；admissible 保留旧定理的形状契约与 program 域条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意 FP32 标量与 dot 树下证明前向、反向两对单 program 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `originalForward`: `fun _ => KernelLaunch.each [PublicIO.forwardInvocation Ext s tile]`。
  - `candidateForward`: `fun _ => KernelLaunch.each [Fused.forwardInvocation (α := Ext) s tile]`。
  - `originalBackward`: `fun _ => KernelLaunch.each [PublicIO.backwardInvocation Ext s tile]`。
  - `candidateBackward`: `fun _ => KernelLaunch.each [Fused.backwardInvocation (α := Ext) s tile]`。
- **候选源码说明（公开入口原文）：** The forward candidate fuses two assignments. / The backward candidate fuses the paired assignments.
- **保留的旧 headline：** `specification forward_fused_equiv`, `specification backward_fused_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 KernelLaunch.each 保留逐次 launch 顺序；须逐项验证 programOf 生成的真实 invocation（特别是 arguments、setPids、numPids）与旧 schedule 的对应。 需在实际 kernel AST 核对运算次序及每个 literal/cast tag；只有完全相同的舍入输入或已准入的局部等式才可用于全域结果。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
