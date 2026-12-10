# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsnormFusedLlama.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 `rows` 个行 program（沿用旧 native IO 的 program id、numPids、清空寄存器与运行时 `eps` 参数）；IO 为旧 native IO 的输入、权重与输出窗口；admissible 为旧定理的列数范围与区域分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意归约拓扑与 epsilon 字，在列数范围与区域分离条件下证明完整行调度的 native 执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (NativeIO.source Bool.false X Y W columns 16384) (NativeIO.schedule Exact.back Bool.false X Y W rows columns 16384 eps rows)]`。
  - `candidate`: `fun _ => [.ofInvocations (NativeIO.source Bool.true X Y W columns 16384) (NativeIO.schedule Exact.back Bool.true X Y W rows columns 16384 eps rows)]`。
- **候选源码说明（公开入口原文）：** The candidate commutes an integer pointer product.
- **保留的旧 headline：** `specification rmsnorm_kernel_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
