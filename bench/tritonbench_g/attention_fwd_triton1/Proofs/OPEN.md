# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP

- **结论：等价。** `specification equivalence` 覆盖整个公开 head grid。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid（每个 head 一个 program）上以任意顺序启动；IO 为 Q、K、V 与 O（可选 H）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意符号代数上、空规则集下证明两份完整 grid 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。旧证明对所有代数成立，可尝试经 RoundedStrictBridge 的严格形式迁移（需推广到多 program launch）。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [⟨Program.kernel c scale storeFlag ifcond, (KernelIO.schedule Ext c scale storeFlag ifcond).map programOf⟩]`。
  - `candidate`: `fun _ => [⟨Pair.kernel c scale storeFlag ifcond, (Pair.schedule Ext c scale storeFlag ifcond).map programOf⟩]`。
- **候选源码说明（公开入口原文）：** The candidate shifts the chunk loop as in the existing pair.
- **保留的旧 headline：** `specification grid_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 本轮完成

- 逐句复用 Legacy 的 `Program.quoted`、`SharedLoop.kernel_run`、`SharedLoop.output/history`、`KernelIO.SourceSafety.kernel_safe` 和 `Pair.kernel_run/kernel_safe`。
- [RoundedTermInterpretation.lean](RoundedTermInterpretation.lean) 用真正的 rounded backend 解释保留的源 term（原 Legacy observer 不适用）；实际 tagged literal、FP32 load、cast、独立 add、dot options 以及任意共享 dot plan 全部保留。[RoundedKernel.lean](RoundedKernel.lean) 证明这一解释与实际完整代码执行和 TraceSafe 交换。
- [RoundedPublicGrid.lean](RoundedPublicGrid.lean) 用 `serialization_mapped` / `schedule_writes` 重建两个独立全 grid 顺序；head 唯一 writer、只读 Q/K/V 及实际 O/可选 H 写回的全 frame，包含空 grid/最后不足 32 行的块、两个 flag 的所有分支。
- [RoundedWitness.lean](RoundedWitness.lean) 提供非空合法输入、完整规则表准入与标准输入域。公开题面、源码、Legacy 和规则表均不变，无新增条件。保留原每 head 一 program、每 program 整个 chunk 循环的完整 grid scope，未提供 GPU 性能计时。
