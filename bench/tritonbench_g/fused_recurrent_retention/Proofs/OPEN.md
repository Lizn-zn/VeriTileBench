# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedRecurrentRetention.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整前向或反向三轴 grid：一次 launch 启动全部 program，带运行时 scale 参数（旧 job 的 scale 是算术模型对 DK 的取值，这里作为 Ext 参数任意）与寄存器清空；IO 逐字复制旧窗口与按 mode/seed/final 的掩码；admissible 为旧定理的 s.Admitted。旧定理中的 PlanBinding（归约计划）属于规则，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意算术模型、归约计划绑定、可选通道与任意输入标签，在 s.Admitted 下证明完整前向/反向 grid 等价，只改变自然数键掩码比较的方向。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => launches (Quoted.kernel mode s (KernelInterface.buffers s incoming finalGradient) seed final) s scale`。
  - `candidate`: `fun _ => launches (Pair.kernel Bool.true mode (KernelInterface.layout s incoming finalGradient) seed final) s scale`。
- **候选源码说明（公开入口原文）：** The candidate writes the key-mask comparison with its operands swapped.
- **保留的旧 headline：** `specification compare_right_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
