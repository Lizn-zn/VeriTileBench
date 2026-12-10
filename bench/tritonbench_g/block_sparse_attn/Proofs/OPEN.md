# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.BlockSparseAttn.KernelOnly.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整三轴 grid 上以任意顺序启动所有 program，并传入运行时 softmax_scale；IO 为 CSR 行/列表、其选中的 Q/K/V 块与输出块；admissible 保留旧定理的启动几何与 CSR 元数据条件。原版是 Kernels.lean 中的源码本身，不再使用旧证明里的原生表达式降级版本。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生副本代数下，对表达式降级后的源码与候选证明完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (source p) p batches]`。
  - `candidate`: `fun _ => [launch (quotientRemainder p) p batches]`。
- **候选源码说明（公开入口原文）：** The candidate computes the head index by quotient and remainder.
- **保留的旧 headline：** `specification quotient_remainder_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 实际源迁移与公理审计

已在 `RoundedOrdering.lean` 复用 `PairConnection.source_pair` 连接实际普通 source 与 quotient-remainder candidate：两侧在同一个任意 rounded backend 下逐 CTA 执行（含失败）完全相同，TraceSafe 双向保持，`no_strong_refutation` 排除了 requiring every candidate serialization 都成功且不同的整表反证。未证明原题。具体阻碍：Legacy `grid_results` 与 `native_implements` 的载体是 `Replicas Word`，`Arithmetic.model.cast` 完全忽略 precision/source/target，`reduceLine` 仅选择 n=16 的四副本 owner tree，其他长度直接返回 broadcast zero；MMA 是固定 K8 seeded chain，公开实际源则先独立 dot 再 add，使用任意计划和原始 cast。另 `PublicIO.invocation` 的旧标量绑定是 `a.argument p.scale` 的副本而公开传入 `.fin p.scale`。以上前两条模型事实及标量绑定已编译审计。需在 actual Ext backend 下证明全部 CSR visits 的 load locality、实际 partial executor 成功、精确输出及 frame，然后可复用原 grid geometry 连接两侧独立排列。没有添加条件或改动题面。

未提供 GPU 加速计时。
