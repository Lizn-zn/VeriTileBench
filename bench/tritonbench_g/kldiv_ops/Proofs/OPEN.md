# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.KldivOps.Kernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。前向与反向各自在完整行 grid（p.rows 个 program）上以任意顺序启动；epsilon 为运行时 FP32 标量参数；admissible 保留旧定理的 block>0 与输出区域分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数下证明前向、反向两对完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `originalForward`: `fun _ => [.grid (KernelDSL.forward p flag red) p.rows [⟨"eps", .real, [], fun _ => eps⟩]]`。
  - `candidateForward`: `fun _ => [.grid (KernelDSL.forwardCandidate p flag red) p.rows [⟨"eps", .real, [], fun _ => eps⟩]]`。
  - `originalBackward`: `fun _ => [.grid (KernelDSL.backward p flag) p.rows]`。
  - `candidateBackward`: `fun _ => [.grid (KernelDSL.backwardCandidate p flag) p.rows]`。
- **候选源码说明（公开入口原文）：** The forward candidate commutes the signed output-row pointer product. / The backward candidate commutes the signed output-row pointer product.
- **保留的旧 headline：** `specification forward_pair`, `specification backward_pair`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
