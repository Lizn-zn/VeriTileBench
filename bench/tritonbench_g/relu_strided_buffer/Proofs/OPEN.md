# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ReluStridedBuffer.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program（并设置 num_programs）；IO 为长度 n 的带符号步长 FP32 输入与输出视图；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意参数与初始内存（含空范围与两个分支）证明两份 FP32 源码在每个内存格上一致。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (sourceOf Bool.false x y n) (jobs Bool.false x y n)]`。
  - `candidate`: `fun _ => [.ofInvocations (sourceOf Bool.true x y n) (jobs Bool.true x y n)]`。
- **候选源码说明（公开入口原文）：** The candidate folds the unused integer tile count.
- **保留的旧 headline：** `specification relu_strided_buffer_folded_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

旧模型与现行公开 signed View 的完整任意 stride 仍有距离。公开 admissible=True，output stride=0 时不同 CTA 可写同一地址，且输入输出可能重叠。必须证明这些合法序列化的实际兼容写入或给出满足强 comparator 的反例。固定同序的旧严格证明不是独立顺序证明。
