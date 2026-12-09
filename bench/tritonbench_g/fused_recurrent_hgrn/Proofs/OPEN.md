# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedRecurrentHgrn.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧先以任意顺序启动完整正向 grid，再启动完整反向 grid；IO 与 RealCorrect 相同；admissible 保留旧定理的块大小为正条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意加乘运算证明两份两阶段完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => phases (fused_recurrent_hgrn_fwd_kernel T D BDF U S) (fused_recurrent_hgrn_bwd_kernel T D BDB U V) BH D BDF BDB`。
  - `candidate`: `fun _ => phases (fused_recurrent_hgrn_fwd_kernel_candidateKernel T D BDF U S) (fused_recurrent_hgrn_bwd_kernel T D BDB U V) BH D BDF BDB`。
- **候选源码说明（公开入口原文）：** The candidate folds the forward stride product; the backward pass is unchanged.
- **保留的旧 headline：** `specification stride_folded_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
