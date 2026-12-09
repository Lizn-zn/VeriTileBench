# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MaxReduction.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：stage 选择第一阶段、第二阶段或按维度归约；两侧只启动 pid (p, k) 的一个 program（与旧定理及 RealCorrect 的单 program 范围一致）；IO 与 PublicIO.stageIO / dimensionIO 相同；admissible 保留旧定理的块宽为正条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件在任意归约 engine 与空规则集下分别证明三对单 program 源码等价（第二阶段为掩码取补变体）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => KernelLaunch.each [launch Bool.false stage inp ov oi M N K BM BN p k]`。
  - `candidate`: `fun _ => KernelLaunch.each [launch Bool.true stage inp ov oi M N K BM BN p k]`。
- **候选源码说明（公开入口原文）：** The candidate commutes the integer index product (stage 2: complements the mask).
- **保留的旧 headline：** `specification stage1_index_equiv`, `specification stage2_mask_equiv`, `specification dimension_index_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 KernelLaunch.each 保留逐次 launch 顺序；须逐项验证 programOf 生成的真实 invocation（特别是 arguments、setPids、numPids）与旧 schedule 的对应。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
