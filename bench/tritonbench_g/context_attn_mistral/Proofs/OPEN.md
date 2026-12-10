# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ContextAttnMistralKernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 program（旧定理的任意 job 顺序由 launch 语义吸收）；IO 为公开 Algorithm IO（五个输入区域按 `capacity` 整段读取，输出按宿主元数据收集），经 `ofAlgorithmAt` 转换，Q/K/V 按 FP32、元数据按有符号整数存储；admissible 为旧定理的两项区域分离与 start/length 元数据一致条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意 FP 后端运算与任意 job 顺序，在两项区域分离与元数据条件下证明 native 数组 IO 上的执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (KernelSource.original c.layout c.regions (Host.scale c.layout.D)) c]`。
  - `candidate`: `fun _ => [launch (KernelSource.candidate c.layout c.regions (Host.scale c.layout.D)) c]`。
- **候选源码说明（公开入口原文）：** The candidate reuses the block start offset.
- **保留的旧 headline：** `specification block_start_reused_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

Legacy 的 arbitrary-job equivalence 是两侧使用同一 jobs 列表，并且仅 x.start/x.sequence 与 out 的分离。独立序列化仍须实际 attention 输出对 Q/K/V 与 out 的别名稳定性及每个写回所有权；不能由同序 PairEquivalence.equivalent 自动获得。
