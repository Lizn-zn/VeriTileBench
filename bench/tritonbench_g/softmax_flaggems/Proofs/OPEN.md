# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。backward 选择前向或反向（前向用 P 作输入区域 X）；两侧在完整 grid 上以任意顺序启动所有 program；IO 与 Interface.layout 相同；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件在空规则集下分别证明前向与反向（含 inner/noninner、单/多 tile 分支）的单 program 源码与其地址候选等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (sourceOf backward Bool.false P G Y d c) (jobs backward P G Y d c)]`。
  - `candidate`: `fun _ => [.ofInvocations (sourceOf backward Bool.true P G Y d c) (jobs backward P G Y d c)]`。
- **候选源码说明（公开入口原文）：** The candidate changes only signed integer address multiplication.
- **保留的旧 headline：** `specification source_forward`, `specification source_backward`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

旧 FPGrid.forward_complete 需要 d.N>0、c.B>0 等形状前提；公开 admissible=True 且 LaunchConfig 任意。必须覆盖公开零尺寸/无效配置和别名情况下的实际 TraceSafe、成功执行、frame 及独立序列化；旧固定来源完成性不能直接充当证明。
