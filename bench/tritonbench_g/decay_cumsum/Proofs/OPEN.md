# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.DecayCumsum.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动所选阶段（forward/prepare/backward）与相位（主块/尾块）的同一个 program `prog`；IO 与 RealCorrect 相同；admissible 要求相位属于该调用。旧陈述只比较单个 kernel 的整块内存，这里与 RealCorrect 一样落到具体 program 与公开 IO 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份源码在整块内存上等价，不假设任何浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofJobs (Kernels.source kind h p scale) [DecayIO.launch Exact.back kind h p prog scale]]`。
  - `candidate`: `fun _ => [.ofJobs (Kernels.indexCommuted kind h p scale) [DecayIO.launch Exact.back kind h p prog scale]]`。
- **候选源码说明（公开入口原文）：** The candidate commutes the signed mask-index product.
- **保留的旧 headline：** `specification decay_cumsum_source_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 具体还要核对 ofJobs 丢弃旧 job.backend/arguments 的定义与真实 runtime 绑定；不得省略必要参数。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

旧 FPTile.complete / DecayIO.source_run 使用 ProfiledRewrite.engine 默认精度后端。公开实际 backend 的未标记 literal、cast 与 typed plan 必须逐步核对，不能简单以默认精度 wrapper 作执行模型。当前仍缺整个有序循环的成功、frame 和当前 IO 连接。
