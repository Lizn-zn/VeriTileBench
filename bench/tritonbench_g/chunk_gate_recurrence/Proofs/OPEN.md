# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkGateRecurrence.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个合法 program `p`（含完整时间循环、反向 DG 与最终 DL 输出）；IO 与 RealCorrect 相同；admissible 保留旧定理的非空时间轴条件。旧定理里的原生指令与归约计划属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 指令与给定 DG 归约计划下证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofJobs (source kind c s seed) [IO.launch Exact.back kind c s seed p]]`。
  - `candidate`: `fun _ => [.ofJobs (ProgramPair.candidateSource kind c s seed) [IO.launch Exact.back kind c s seed p]]`。
- **候选源码说明（公开入口原文）：** The candidate adds the product on the left.
- **保留的旧 headline：** `specification chunk_gate_recurrence_sumLeft_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 具体还要核对 ofJobs 丢弃旧 job.backend/arguments 的定义与真实 runtime 绑定；不得省略必要参数。 需在实际 kernel AST 核对运算次序及每个 literal/cast tag；只有完全相同的舍入输入或已准入的局部等式才可用于全域结果。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 实际舍入迁移的部分证明（仍 OPEN）

- `RoundedSourcePair.lean`：将 Legacy 的实际 before/body/after 分解复用到真实 rounded 解释器，直接证明 `Ext.add` 交换（含非有限值）下的 split mul/add update、forward/backward 动态范围循环和反向 tail 的完整执行与 TraceSafe 等同；未把旧 native 的左/右 FMA contraction 当作当前 source 的数值假设。
- `RoundedSameOrder.no_strong_refutation` 将上述真实完整执行等同性接到公开 `.ofJobs` 唯一序列化，故不能提供强反证。仍缺旧 `PublicIO.implements` 的 native/默认精度后端实例化：实际 FP32 reduction tree（包含 padding）、load/cast 的槽和整个循环输出/frame 以及 IO 安全性。保留原 c.N>0 条件而不新增条件。
- 上述辅助定理有 `#axiomsClean`，没有修改原题或新增数值规则，没有 GPU 加速计时；仍不注册公开 headline。
