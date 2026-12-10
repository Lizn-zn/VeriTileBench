# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.KvCacheFilling.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动所选填充 job 的同一个 program `pid`；IO 与 RealCorrect 相同；admissible 保留旧定理的请求域条件，并要求 job 属于该请求。旧定理里的原生算术与归约属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 算术与给定归约下证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch Bool.false r pid]`。
  - `candidate`: `fun _ => [launch Bool.true r pid]`。
- **候选源码说明（公开入口原文）：** The candidate commutes the integer address product.
- **保留的旧 headline：** `specification kernel_native`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

复核 `Interface.source_safe` / `SharedExecution.executed`。旧安全首先使用 `Interface.inputDomain r j vals` 把 src/dst 两个实际元数据单元等同 sourceRow/destinationRow；公开 admissible 只要求 Domain r 和 j∈jobs r，未约束这两个通道等于 j。读写和 frame 按 j 登记，旧安全无法直接迁移。另 INT4/INT8 的 QuantProfile.algebra 给 byte conversion 全函数，实际 rounded conversion 的定义域仍需证明。保留，不假设元数据等式或总转换。

## 实际 rounded 迁移进展（仍 OPEN）

- [RoundedFrameGap.lean](RoundedFrameGap.lean) 复用 Legacy CopyExecution.execute / result_read，形式化实际 policy=copy 两侧成功并将 keyCache[1] 写为 1。请求、job 均合法，src=0、dst=1 是公开允许的输入，IO 的选定 job 则是 dst row=0；整表 exact 舍入、StandardInputs、InBounds 和 exact InputCells 全部成立。两侧实际写到声明 output 以外，违反 frame；public_frame_failure 证明该完整 Pair 并非 Equivalent。
- 旧 Interface.inputDomain 强制输入 src/dst 等于该 job 的 sourceRow/destinationRow，公开 admissible 只有 Domain 和 job membership，没有该联系。因此不能直接迁移旧正确性。它不是用户要求的强输出分离 refutation（两侧在此见证实际相同）；保留 OPEN，待维护者决定公开元数据绑定。不改公开题面，不声称 GPU 结果。
