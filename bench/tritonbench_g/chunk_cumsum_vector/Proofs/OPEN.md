# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP

- **结论：等价。** 新公开 `specification equivalence`，保留原题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`p` 为自由参数，两侧只启动该 program（沿用旧 native IO 的 program id）；IO 为旧 native IO 的输入/输出窗口（按调用 dtype）；admissible 为旧定理的输出布局条件与配置属于 `configurations`。旧定理的有限进位数值域属于规则，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意浮点代数、dot 后端与带模型的有限域，在输出布局与配置条件下证明单 program 的执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 迁移前的接口核对（历史记录）

- **当前实际 launch：**
  - `original`: `fun _ => [launch (Kernels.chunk_global_cumsum_vector_kernel h c) p]`。
  - `candidate`: `fun _ => [launch (Kernels.chunk_global_cumsum_vector_kernel_sum_leftKernel h c) p]`。
- **候选源码说明（公开入口原文）：** The candidate swaps the FP32 carry-add operands.
- **保留的旧 headline：** `specification memory_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开使用 task-specific launch 构造，需查看该定义中的 program 列表、实际 pid/runtime 绑定及顺序；如果含多个 program，分别验证所有独立序列化，不能仅因 launch 列表为 singleton 就使用单 program 桥。 需在实际 kernel AST 核对运算次序及每个 literal/cast tag；只有完全相同的舍入输入或已准入的局部等式才可用于全域结果。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 当前证明与验收范围

- `Proofs/FPEquiv.lean`：`equivalence` 经 `RoundedKernelPair.of_equivalent` 接入实际唯一序列化；不是把 Legacy 自定义 dot 引擎当成舍入后端。
- `RoundedPrimitives` 和 `RoundedStep` 按当前 AST 解释 masked raw load、actual precision cast、FP32 dot 的原选项、三角常量、两侧 carry add 与实际 output store。交换加数以包括非有限值的 `Ext.add` 对称性证明，不新增有限 carry 假设或数值规则。保留原 dot/scan plan 与每个舍入 slot。
- `RoundedInit` / `RoundedAccess` / `RoundedLoop` 复用 Legacy 几何及实际源码分解，归纳实际 rangeInt 循环，利用公开 OutputLayout、configuration 与 InBounds 证明所有访问、安全、写回与外部 frame。
- `legal_inputs` 给出一个真实非空合法 feature/row program，整表准入并满足 StandardInputs；公开结论和见证通过 `#axiomsClean`。仍只比较原公开的一个 feature tile program，不是完整 grid；未提供 GPU 加速计时。
