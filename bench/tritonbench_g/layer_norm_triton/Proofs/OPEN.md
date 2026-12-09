# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LayerNormTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。与旧三条定理一一对应：Stage 选择前向单行、分组反向单组、最终反向单列块之一，每个都是一次 launch 一个 program；IO 窗口逐字复制旧 IO（分组反向比较整个 DX 张量）；admissible 为旧前向 0<N∧N≤B 与旧分组反向 0<G。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件含 forward_equiv、grouped_equiv、final_equiv 三条定理，对任意 Model 语义证明各自程序的完整观测等价，不使用浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => match stage with | .forward stride N B row eps => single (TypedSource.forward "X" "Y" "W" "Bias" "Mean" "Rstd" stride N B eps) row | .grouped stride M N G B group => single (TypedSource.groupedBackwardKernel "DX" "DY" "DW" "DB" "X" "W" "Mean" "Rstd" stride M N G B) group | .final M N BM BN pid => single (TypedSource.finalBackwardKernel "DW" "DB" "FINAL_DW" "FINAL_DB" M N BM BN) pid`。
  - `candidate`: `fun _ => match stage with | .forward stride N B row eps => single (TypedSource.forwardCandidateKernel "X" "Y" "W" "Bias" "Mean" "Rstd" stride N B eps) row | .grouped stride M N G B group => single (TypedSource.groupedBackwardCandidateKernel "DX" "DY" "DW" "DB" "X" "W" "Mean" "Rstd" stride M N G B) group | .final M N BM BN pid => single (TypedSource.finalBackwardCandidateKernel "DW" "DB" "FINAL_DW" "FINAL_DB" M N BM BN) pid`。
- **候选源码说明（公开入口原文）：** The candidate unrolls the forward loop once, and reorders the lifetimes of the two backward stages.
- **保留的旧 headline：** `specification forward_equiv`, `specification grouped_equiv`, `specification final_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
