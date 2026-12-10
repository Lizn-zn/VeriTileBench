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


## 具体源码/公开输入标签缺口（已证明）

- `RoundedBindingGap.same_source` 接上 Legacy 的完整整数 head-index 交换，在实际 `Algebra Ext` 下证明两侧执行与 TraceSafe 相同，涵盖失败/任意 metadata（未假定 `.fp32` 默认 precision）。`no_strong_refutation` 用相同真实 launch program 排列和共享 `schedule_congruence`，证明候选能复现原版的同序结果，因此没有强反证。
- 尝试用旧实数完整 grid/读写结果迁移时发现：`IO.FP.io` 对 Dout、A 选择 `.fp32` exact-cell 标签；`input_channel_dtype` 和 `public_input_reads_default` 形式化证明前两个输入通道的实际 `.real` 读取会丢失公开绑定 payload。
- `contraction_loads` 直接从两侧真实 kernel 的 contraction loop 定位两条 `ComputeOp.load .fp32`，`actual_load_uses_real_cells` 展开实际 backend 调用为 `.load .real` 后 `M.fp32Load`。因此旧模型有意义的读值与当前公开 IO 精确标签不一致，不是缺一个数值交换规则。这个现象不适用于任意 dtype 的 residual；未对 residual 标签作相同断言。
- 按要求保留公开题面和源代码，等待题面维护者统一 Dout/A 的 source 读取标签与公开输入绑定；另外保留原有 `zeroUndef`、完整物理布局、任意独立排列下的写回分离/安全义务。未把默认值执行登记成有效 FP32 输入证明。六条新增引理通过 `#axiomsClean`。
- 保持九种 tuning、完整三轴 grid；未提供 GPU 加速计时。
