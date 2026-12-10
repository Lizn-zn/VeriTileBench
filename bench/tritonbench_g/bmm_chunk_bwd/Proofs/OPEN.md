# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.BmmChunkBwd.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 program（沿用公开 IO 的 program id、numPids 与清空寄存器）；IO 为现有 Algorithm IO 的三个输入与输出窗口（经 `ofAlgorithmAt` 转换，窗口已覆盖整个 grid），Dout/A 按 FP32、residual 与输出按调用 dtype 存储；无输入条件。公开 IO 的 zeroUndef 约定在 rounded-real launch 语义中没有对应项。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下对任意调用与九种 tuning 证明两份完整源码 program 对任意浮点代数等价（含执行失败）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (Kernels.fp32Source h (tuning choice)) h (tuning choice)]`。
  - `candidate`: `fun _ => [launch (Kernels.indexCommuted h (tuning choice)) h (tuning choice)]`。
- **候选源码说明（公开入口原文）：** The candidate commutes the integer head-index product.
- **保留的旧 headline：** `specification bmm_chunk_bwd_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
