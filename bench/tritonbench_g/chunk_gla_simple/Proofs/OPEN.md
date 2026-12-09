# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 program（沿用旧 native IO 的 program id 与 numPids）；`scale` 为源码常量参数（旧定理使用固定的 ABI 标签）；IO 为旧 native IO 的五个平铺输入与 FP32 输出；admissible 为旧定理的 0 < BT。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在 0 < BT 下对任意符号输入证明完整 grid 的 native 执行等价（scale 为固定 ABI 标签，native 标量下降作为输出观察）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (kernel c scale) c]`。
  - `candidate`: `fun _ => [launch (rowReusedKernel c scale) c]`。
- **候选源码说明（公开入口原文）：** The candidate reuses the generated lane vector for row addresses.
- **保留的旧 headline：** `specification whole_kernel_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
