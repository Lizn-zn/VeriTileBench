# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Repair.Kernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整所选 grid 上以任意顺序启动所有 program（并设置 num_programs）；IO 为 A、B 与输出 C；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在 FP32 指令模型与空规则集下，对覆盖完整 grid 的任意 program 置换证明两份源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (FPValue.source g.request.parameters .single) (jobs (FPValue.source g.request.parameters .single) g)]`。
  - `candidate`: `fun _ => [.ofInvocations (sourceKernel g.request) (jobs (sourceKernel g.request) g)]`。
- **候选源码说明（公开入口原文）：** The candidate commutes the integer product counting programs per group.
- **保留的旧 headline：** `specification matmul_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

旧 Interface.implements / candidate_grid_order_correct 需要 C 与 A/B 的区域分离；公开 admissible=True。旧源码固定同序比较没有覆盖任意别名和独立 CTA 顺序。还缺在实际分离或相容读写下的 dot adapter 连接。不能给公开题暗加 C≠A/B；未得到整表强反例。
