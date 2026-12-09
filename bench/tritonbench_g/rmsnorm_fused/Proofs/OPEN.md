# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsnormFused.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧对每一行启动一个 program，以任意顺序（清空寄存器并设置 num_programs），并传入运行时 eps；IO 为 X 行与权重、以及 Y 行；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下对任意区域与尺寸证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (rms_norm_fwd_fusedKernel "X" "Y" "W" shape.width shape.block) (jobs shape eps)]`。
  - `candidate`: `fun _ => [.ofInvocations (rms_norm_fwd_fused_index_commutedKernel "X" "Y" "W" shape.width shape.block) (jobs shape eps)]`。
- **候选源码说明（公开入口原文）：** The candidate writes `N*row` instead of `row*N` in the output pointer.
- **保留的旧 headline：** `specification source_equivalence`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本轮实际证明尝试

已在 `Proofs/ConditionalEquivalence.lean` 证明 `conditional_equivalence (shape) (eps) (R) (valid : shape.Valid) : equivalenceProblem shape eps R`，直接使用原公开题面。候选完整源执行等式 `candidate_run` 不需要形状条件；使用 `KernelInterface.complete_typed` 及真实 TraceSafe/IO 连接完成公开的独立序列化等价时，旧 `Runtime.source_complete` 与 `Runtime.source_trace_safe` 仅覆盖 0 < width ≤ block 的单 tile 情形，且沿用了旧 `Shape.Valid`（另含 block ≤ 16384 与地址大小条件）。这些是当前条件证明的充分条件，不声称全部必需。公开 admissible 仍为 True；N > B 需要跨多个循环迭代的成功、安全及行读回/外部 frame 证明，N=0 或 B=0 也须分别处理，故保持 OPEN。条件结论通过 `#axiomsClean`，不计入无条件等价；无 GPU 实测。
