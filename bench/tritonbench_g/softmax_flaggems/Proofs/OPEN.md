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

## 实际合法零轴安全缺口（形式化，仍 OPEN）

`RoundedZeroExtent.lean` 的 `zero_inner_extent` 给出公开允许的 `M=1,N=1,K=0, B=C=1, one=true, warps=4`，分别对前向和后向。输入/输出 IO 预期 `M*N*K=0` 个存储位置，故 `admissible=True`、`StandardInputs`、`InBounds`（真实容量均为 0）及 exact cell 绑定同时成立，并以 `nearestExactSingle_admitsTable` 登记整表舍入；但当前 host launch 选择 inner kernel，唯一 program 的第一个 active load 尝试访问 offset 0。直接对两边实际源码的选中分支前缀、安全语义和公开 serialization 证明 **全部允许序列均不安全**；`zero_extent_not_pair_equivalent` 证明这一输入足以否定完整 Pair.Equivalent（注意不是成功运行且输出不同的强反证）。前后向、原版和候选都包含，源码、公开命题和旧定理不动。

因此不能以旧单-program ProfiledRewrite 的执行等式或任意数值模型推得当前无条件强等价。至少需要维护者确认公开 `0<K` 及 host 配置约束（旧 `GridSafety.forward_source_safe`、`backward_source_safe` 已要求正 K），然后尚需完整独立顺序及所有真实 typed arithmetic/IO 的桥接。两边此见证都不满足 TraceSafe，不符合 `Pair.Inequivalent`；没有将它伪装成 `refutation inequivalence`。本模块两条定理通过 `#axiomsClean`，无新增数值规则或 GPU 实测。
