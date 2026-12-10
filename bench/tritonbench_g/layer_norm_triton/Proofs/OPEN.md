# 已证：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LayerNormTriton.RoundedFP

- **结论：等价。** 已在本题 Proofs/FPEquiv.lean 声明公开 `specification equivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。与旧三条定理一一对应：Stage 选择前向单行、分组反向单组、最终反向单列块之一，每个都是一次 launch 一个 program；IO 窗口逐字复制旧 IO（分组反向比较整个 DX 张量）；admissible 为旧前向 0<N∧N≤B 与旧分组反向 0<G。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件含 forward_equiv、grouped_equiv、final_equiv 三条定理，对任意 Model 语义证明各自程序的完整观测等价，不使用浮点改写。
- **原迁移缺口（已闭合）：** 原要求是在每个承认规则表的舍入下给出安全执行、输出一致和完整 frame；见下文新证明。

## 原迁移计划与公开接口（历史，现已完成）

- **当前实际 launch：**
  - `original`: `fun _ => match stage with | .forward stride N B row eps => single (TypedSource.forward "X" "Y" "W" "Bias" "Mean" "Rstd" stride N B eps) row | .grouped stride M N G B group => single (TypedSource.groupedBackwardKernel "DX" "DY" "DW" "DB" "X" "W" "Mean" "Rstd" stride M N G B) group | .final M N BM BN pid => single (TypedSource.finalBackwardKernel "DW" "DB" "FINAL_DW" "FINAL_DB" M N BM BN) pid`。
  - `candidate`: `fun _ => match stage with | .forward stride N B row eps => single (TypedSource.forwardCandidateKernel "X" "Y" "W" "Bias" "Mean" "Rstd" stride N B eps) row | .grouped stride M N G B group => single (TypedSource.groupedBackwardCandidateKernel "DX" "DY" "DW" "DB" "X" "W" "Mean" "Rstd" stride M N G B) group | .final M N BM BN pid => single (TypedSource.finalBackwardCandidateKernel "DW" "DB" "FINAL_DW" "FINAL_DB" M N BM BN) pid`。
- **候选源码说明（公开入口原文）：** The candidate unrolls the forward loop once, and reorders the lifetimes of the two backward stages.
- **保留的旧 headline：** `specification forward_equiv`, `specification grouped_equiv`, `specification final_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **迁移前义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **迁移前验收状态（历史）：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 公开结论：三个阶段全部等价

- **`specification equivalence (stage : Stage) (R : Rules)`**：按公开 Stage 对前向单行、分组反向单组和最终反向单列块分别证明，不新增条件。
- [FPEquiv.lean](FPEquiv.lean) 的 `engine_eq` 用定义相等把 Legacy `SourceModel.engine` 的 typed sum callback 实例化为真实 `RoundedKernelPair.backend r plans`；不是替换归约计划。复用 `ForwardEquivalenceIO.equivalent`、`BackwardPairIO.Final.equivalent`、`GroupedIOResult.implements` 与 `PairGrouped.exact/safe_iff`。分组反向结果读取窗口恰为公开写窗口，读界由公开 InBounds 导出；并直接比较同一个完整最终状态的 raw cell，而非只比较 typed read 默认值。
- 通过单程序 serialization 引理、InputCells.toInputBinding 及原 IO 前提，证明实际两边安全、成功、全部公开输出一致和完整 exterior frame；`legal_inputs` 提供准入整张表的非空合法输入见证。公开 theorem 及阶段结果均附 `#axiomsClean`。
- 范围仍是上述每个选定阶段的单 program，不宣称完整 host grid，也未提供 GPU 加速计时。
