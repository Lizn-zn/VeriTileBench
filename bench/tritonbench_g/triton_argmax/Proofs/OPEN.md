# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。全局 argmax：先以任意顺序启动第一阶段全部 program（带主机标量 M/program_base），再启动第二阶段；按维 argmax：以任意顺序启动全部 program。IO 分别为输入行、已初始化索引窗口、两块 scratch 与选中索引，或输入张量与各行索引。admissible 保留旧定理的块大小、grid 覆盖、索引初始化与非空归约轴条件；旧定理里描述原生归约树的 `GlobalPrograms` 数据参数属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 字代数与给定归约树下证明两对程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `originalGlobal`: `fun _ => stages (JITBinding.first g.binding g.config g.index64) (JITBinding.second g.binding g.config) g.config`。
  - `candidateGlobal`: `fun _ => stages (JITProgramPair.candidateFirst g.binding g.config g.index64) (JITBinding.second g.binding g.config) g.config`。
  - `originalDimension`: `fun _ => [dimensionLaunch (JITSource.argmax_kernel_repairedKernel BoundSource.X BoundSource.O 128 128 index64) c]`。
  - `candidateDimension`: `fun _ => [dimensionLaunch (JITCandidate.argmax_kernel_shiftedKernel BoundSource.X BoundSource.O 128 128 index64) c]`。
- **候选源码说明（公开入口原文）：** The candidate's first stage uses BLOCK_SIZE=1024 shift strength reduction. / The candidate uses shift strength reduction on the 128-row tiles.
- **保留的旧 headline：** `specification global_equiv`, `specification dimension_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
