# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP

- **结论：等价（FP16、BF16 全部子题）。** 两个公开声明均已闭合。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。fp16 与 bf16 存储各一对（equivalenceProblemFp16 / equivalenceProblemBf16）；两侧在完整 grid 上以任意顺序启动所有 program；admissible 保留旧定理的 Guard 与区域分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理（fp16 与 BF16 两个命名空间）在原生表达式模型上、空规则集下证明两份完整 grid 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 迁移前的接口核对（历史记录）

- **当前实际 launch：**
  - `originalFp16`: `fun _ => [launch (Source.source p) p]`。
  - `candidateFp16`: `fun _ => [launch (Source.queryEarly p) p]`。
  - `originalBf16`: `fun _ => [launch (BF16.Source.source p) p]`。
  - `candidateBf16`: `fun _ => [launch (BF16.Source.queryEarly p) p]`。
- **候选源码说明（公开入口原文）：** The candidate loads the query block before the key loop (fp16 storage). / The candidate loads the query block before the key loop (bf16 storage).
- **保留的旧 headline：** `specification query_early_equiv`, `specification query_early_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 当前证明：独立任意完整 grid

- `Proofs/FPEquiv.lean`：`equivalenceFp16`、`equivalenceBf16` 直接针对两份未改动的公开 original/candidate。复用 Legacy 的 `RawKernel.complete`、`Interface.schedule_safe`（含 BF16 版本）、`jobs_run` 和原有 query-early 源配对。
- `RoundedPrimitives` 以真实 rounded typed dot 选项/计划构造旧 Primitives，证明该源所用的实际 dot 总定义且返回同一类型结果。`RoundedTotalize` / `RoundedConnection` 比较实际 backend 与旧专用 backend；两者只在一般 dotTyped 的失败后备上可能不同，已逐条检查本源前置、动态 key loop、后置中的实际访问与表达式。动态 pointer offsets 的执行、访问安全单独证明；代码投影均与未改动源定义有精确等式。
- `RoundedGrid.completeFp16` / `completeBf16` 使用 `serialization_mapped`、`schedule_congruence`，复用 Legacy 的输出所有权及全 grid 原始状态公式；左、右各自任取合法序列化，含空 grid、末块及 query 提早载入。不假设两个顺序相同。利用原公开 Guard、区域分离、InBounds 证明安全、执行成功、完整输出与 exterior frame；没有新增数值规则或合同。
- `RoundedWitness.legal_inputs`：B=H=N=1、D=16、blockM=blockN=16 的非空配置，在两种存储上满足公开输入域、标准界、完整规则表及存储边界。所有公开结论和关键辅助均有 `#axiomsClean`。
- 原完整两个精度 grid 范围保留，17 个旧格式任务未动，不提供 GPU 加速计时。
