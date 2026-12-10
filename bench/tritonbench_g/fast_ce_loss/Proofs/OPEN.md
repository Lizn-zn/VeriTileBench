# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FastCeLoss.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。三对 kernel（整行正向、分块正向、反向）各自启动同一个 program；IO 与 RealCorrect 相同；admissible 无额外条件，与旧定理一致。旧陈述只比较单个 kernel 的整块内存，这里落到公开 IO 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明三对源码在整块内存上等价，不假设任何浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `originalForward`: `fun _ => [.ofJobs (forward p) [PublicIO.forwardInvocation Exact.back p row 0 Bool.false]]`。
  - `candidateForward`: `fun _ => [.ofJobs (SourceEquivalence.forwardProgram Bool.true p).kernel [PublicIO.forwardInvocation Exact.back p row 0 Bool.false]]`。
  - `originalChunked`: `fun _ => [.ofJobs (chunked p) [PublicIO.forwardInvocation Exact.back p row chunk Bool.true]]`。
  - `candidateChunked`: `fun _ => [.ofJobs (SourceEquivalence.chunkedProgram Bool.true p).kernel [PublicIO.forwardInvocation Exact.back p row chunk Bool.true]]`。
  - `originalBackward`: `fun _ => [.ofJobs (backward p) [PublicIO.backwardInvocation Exact.back p row chunk]]`。
  - `candidateBackward`: `fun _ => [.ofJobs (SourceEquivalence.backwardProgram Bool.true p).kernel [PublicIO.backwardInvocation Exact.back p row chunk]]`。
- **候选源码说明（公开入口原文）：** The whole-row forward candidate commutes the integer index product. / The chunked forward candidate commutes the integer index product. / The backward candidate commutes the integer index product.
- **保留的旧 headline：** `specification forward_kernel`, `specification chunked_kernel`, `specification backward_kernel`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 具体还要核对 ofJobs 丢弃旧 job.backend/arguments 的定义与真实 runtime 绑定；不得省略必要参数。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
