# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.QuantizeKvCopy.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 (token, head) grid 上以任意顺序启动所有 program；IO 为 K 分组与目标元数据，以及按解码槽位写入的 int8 编码与 scale；admissible 保留旧定理的 groups≤block、目标互异条件，以及元数据等于 dest 的输入域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生指令与归约树模型、空规则集下证明两份完整程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (kernel p) (jobs p n)]`。
  - `candidate`: `fun _ => [.ofInvocations (KernelSyntax._fwd_kernel_destindex_copy_quantize_kv_candidateKernel p.groups p.block p.heads) (jobs p n)]`。
- **候选源码说明（公开入口原文）：** The candidate forms the output addresses before the quantization pipeline.
- **保留的旧 headline：** `specification address_early_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

逐层检查旧 NativeInstructions/ReductionTree 与公开 rounded backend，旧量化码转换总化，真实转换还需证明范围与舍入后的 scale 非零；还需从 Metadata 与目标注入推出原始/候选独立 grid 的安全、完整输出及 frame。未登记强反证。

## 本轮实际 Lean 迁移证据

- [RoundedReplay.lean](RoundedReplay.lean) 对实际两份 source 的量化流水线展开真实 rounded FP32 load、abs/max、div、scale cast、where、signed8 partial conversion 和 typed store。 `same_execution`、`same_safety` 无条件证明仅提前计算两个地址的候选对同一状态的执行及访问安全一致（含转换失败）；`source_none` 证明若某个转换不在定义域中实际 source 执行为 none。
- `source_result` 在显式 `Defined` 条件下证明成功执行和完整 memory 写回，`source_safe` 证明实际访问安全。与旧 `Kernel.backend` 不同，这里没有将 fp32Load/cast 简化成恒等或将未定义 signed8 转换总化；源掩码、尺度转换精度与原目标地址完整保留。
- [RoundedConditionalGrid.lean](RoundedConditionalGrid.lean) 中的 `equivalence_of_defined` 在额外 `ConversionDomain p n dest` 下证明完整公开题：复用 Legacy 的 `PublicIO.initial_eq/input_reads`、行/分组地址归属和 injectivity、masked scatter 的读回与 frame；通用 `serialization_mapped` 恢复两个独立序列化，`schedule_writes` 组合实际成功写回与保持不变量，`schedule_congruence` 传递候选的真实执行及安全。唯一未闭合数值义务为整表承认舍入、标准输入、合法 metadata 下每个实际 quotient（包括 masked-store lane）均能截断成 [-128,127] 的 signed8 值。
- `same_schedule`、`no_strong_refutation` 证明候选能够选同样的合法 token/head 顺序复现任一成功原版执行，不存在当前库要求的强反证。条件结果不作为无条件公开声明；不改 admissible，也无新增数值假设。关键结果均附 `#axiomsClean`，保留完整 grid 范围，未提供 GPU 加速计时。
