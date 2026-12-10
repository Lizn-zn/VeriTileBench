# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ApplyPenalty.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。每个 program id 单独成题（pid 任意），IO 为该 program 的 gather/scatter 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在 Rewrite.Program 模型上、给定 DIV-MUL-RCP 规则下证明两份源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。候选把除法改为乘倒数，需要规则表中的 DIV-MUL-RCP 及其操作数守卫。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.at (Rewrite.originalSource stride B) pid]`。
  - `candidate`: `fun _ => [.at (Rewrite.reciprocalSource stride B) pid]`。
- **候选源码说明（公开入口原文）：** The candidate multiplies by the reciprocal of the repetition penalty.
- **保留的旧 headline：** `specification apply_penalty_reciprocal_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 除法→乘倒数需要在实际 precision/tag、两个舍入路径和已计算的除数/倒数上实例化 DIV-MUL-RCP（含 finite/nonzero 等实际守卫）；StandardInputs 仅约束观测输入，尚未证明每个中间值满足该条件，也尚未连接实际安全/输出/frame。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 实际 rounded 迁移进展（仍 OPEN）

- [RoundedConditionalMemory.lean](RoundedConditionalMemory.lean) 的 conditional_memory 在实际 rounded backend 给出两完整 source 成功执行及完整 memory 相同；仅对真实活跃且正比较的 Logit 应用 DIV-MUL-RCP，并要求 Logit 与实际 repetition 操作数有限/属于规则 grid、rep 非零。其它分支保持原乘法；没有新增数值规则。
- 欠缺的是该实际位点 guard 的公开推导：初始 StandardInputs 仅有幅度限制，实际 fp32Load 的 .fp32 grid 与规则 guards 的 .real grid 不可直接互换，且 rep=0 未排除。源码有输入 gather、signed-sum-clamped output scatter 等实际地址，现有条件定理未给出完整公开 IO 安全/frame。不是公开结论；未找到整表强反例，未提供 GPU 加速计时。
