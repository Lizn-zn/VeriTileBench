# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.EmbeddingTritonKernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个 program `pid`（64 个 token、完整的 64 次迭代）；IO 与 RealCorrect 相同；admissible 保留 RealCorrect 的输出布局与有符号 id 条件。旧陈述只比较单个 kernel 的整块内存，这里落到公开 IO 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份源码在整块内存上等价，不假设任何浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.at (embedding_kernel_repairedKernel .int32 p) pid]`。
  - `candidate`: `fun _ => [.at (embedding_kernel_index_commutedKernel .int32 p) pid]`。
- **候选源码说明（公开入口原文）：** The candidate commutes the integer index product.
- **保留的旧 headline：** `specification embedding_index_commuted_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
- **具体已有引理及剩余义务：** `Rewrite.execution_eq` 对任意 Structural.Algebra 已直接证明两份源的 whole-state equality；`IOImplements.implements` 给出安全/成功/值/frame，但其实际 invocation 使用 `Execution.backend rest zero`，将 fp32Load 替换为 id 并把 literal 替换成常量 zero。当前舍入 backend 不能直接用该替换语义，需要证明实际 load/zero 路径下循环 invariant 和 output frame，或给出合法的模型连接。
