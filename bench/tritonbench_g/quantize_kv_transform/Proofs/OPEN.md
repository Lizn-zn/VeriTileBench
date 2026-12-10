# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.QuantizeKvTransform.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧对每个 token 启动一个 program，以任意顺序（旧的 token 置换由 launch 语义吸收）；IO 为输入行与目标元数据，以及散射到目标位置的 int8 编码与 FP32 scale；admissible 保留旧定理的 width>0、heads≤height、columns≤width 条件与目标非负互异的输入域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 算术模型与空规则集下，对任意完整 token 置换证明两份程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (_fwd_kernel_destindex_copy_quantize_kvKernel p) (IO.schedule Exact.back p (List.range count))]`。
  - `candidate`: `fun _ => [.ofInvocations (KernelSource._fwd_kernel_destindex_copy_quantize_kv_candidateKernel p) (IO.schedule Exact.back p (List.range count))]`。
- **候选源码说明（公开入口原文）：** The candidate forms the output pointers before the quantization.
- **保留的旧 headline：** `specification address_early_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

旧 Arithmetic/Word backend 的缩放和整数码转换不是当前 actual rounded operator。还需证明非零除数/数值转换定义域及目标地址写入相容（公开 Destinations 不直接提供所有写回非干扰）；只迁移整数地址 CSE 不能证明成功执行。

## 本轮实际 Lean 迁移证据

- 复用旧 `KernelExecution.execution`、`Pair.kernel_run`、`Pair.kernel_safe`、`KernelGridResult` 与 `PublicIO.safe`。旧后端的 signed8 转换是总函数，当前 rounded 后端的真实 typed conversion 是 partial，不能无条件替换。
- [RoundedConnection.lean](RoundedConnection.lean) 的 `Defined` 是逐 tile（包括 masked-store 的 lane）的真实 FP32 quotient 是否能转为 signed8；`source_run`、`candidate_run`、`source_safe`、`candidate_safe` 直接展开两份实际源码，证明在此条件下可复用旧执行和安全性，并非假设执行成功。
- [RoundedConditionalGrid.lean](RoundedConditionalGrid.lean) 的 `equivalence_of_defined` 已证明完整公开 Pair 在额外 `ConversionDomain p count` 条件下的等价：用通用 `serialization_mapped` 恢复两侧各自任意 token 排列，逐次真实执行、复用旧输入保持和目标地址唯一性、输出代码及 scale 的完整覆盖读回、公开 IO frame。没有修改公开 admissible；唯一未闭合的数值义务是每个整表舍入、标准输入、公开合法 metadata 上的每个实际 quotient 有限且截断落在 [-128,127]。不能用 `quantize_copy_kv` 的 FP16 scale 下溢见证来替代本题的 FP32 scale。
- [RoundedConversionFailure.lean](RoundedConversionFailure.lean) 证明若某 lane 的实际转换未定义，两份实际源码的执行均为 none。由此前后的情况以及 `Pair.kernel_run`，`same_execution`、`same_schedule`、`no_strong_refutation` 证明：任意成功原版序列化均可被候选选取同样 token 顺序重现，因此没有本库定义的整表强反证。不把同失败或条件等价计为公开无条件声明。
- 条件结果、真实执行/安全连接、失败连接与无强反证均附 `#axiomsClean`；保留原完整 grid 范围和未提供 GPU 加速计时的说明，不宣称 GPU 结果。
