# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedActivation.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整一维 grid（⌈N/B⌉ 个 program）上以任意顺序启动；IO 为整张 input、按 W 循环读取的 bias 与 x，input 原地写回；admissible 无额外条件。旧定理的加法改写域属于数值规则，不进入陈述；旧陈述只比较单个 kernel 的整块内存，这里扩展为完整 grid。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在外层加法交换规则下证明两份源码在整块内存上等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.grid (candidateKernel (parameters N B) W (1/2) a) ((N + B - 1) / B)]`。
  - `candidate`: `fun _ => [.grid (fused_add_mul_activation_commuted_kernel "x" "bias" "input" W N B (1/2) a) ((N + B - 1) / B)]`。
- **候选源码说明（公开入口原文）：** The candidate commutes the outer addition.
- **保留的旧 headline：** `specification fused_activation_commuted_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 实际迁移发现的公开 frame 冲突

`PublicFrameObstruction.lean` 的 `public_frame_obstruction` 给出 `M=N=B=1`、`W=1`、关闭 activation、`input=x=0`、`bias=1` 的合法标准界输入及 `Exact`（整张规则表准入）执行见证。公开 IO 把 `input` 声明为输出，而两个源码都 store 到 `x`；该原版执行把 `x[0]` 写成 1，因此违反公开 `Frame`。旧版完整 kernel 执行证明可复用，但不足以满足这个公开 IO。此处保留 OPEN，不改变任一公开声明，也不把 frame 冲突冒充观察输出不等的反例。`#axiomsClean public_frame_obstruction` 检查辅助结论。
