# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整三轴 grid（gx × gy × batch）上以任意顺序启动所有 program；IO 为扁平化 A、B 输入与 O 输出；无额外 admissible 条件（旧定理的顺序参数由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意标量 FMA 代数与任意合法 program 顺序下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun xs => [.ofJobs (Source.kernel (Source.parameters s c)) ((sourceIO s c).schedule xs)]`。
  - `candidate`: `fun xs => [.ofJobs (Source.quotientRemainder (Source.parameters s c)) ((sourceIO s c).schedule xs)]`。
- **候选源码说明（公开入口原文）：** The candidate computes the group quotient once and reuses it for the remainder.
- **保留的旧 headline：** `specification quotient_remainder_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 具体还要核对 ofJobs 丢弃旧 job.backend/arguments 的定义与真实 runtime 绑定；不得省略必要参数。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

核对 `PairConnection.source_pair`、`PairIO.equivalent` 和 `Ownership.any_program_order`；整数 CSE 与 CTA ownership 可复用。旧 `Execution.localStep` 特意把实际 accumulator += dot 解释成 live FMA，`SourceGraph.engine` 也生成这种图；当前 rounded backend 的 typed dot 与后续 add 必须按实际 AST 重放，不能直接以旧 contraction 图作执行见证。缺实际逐 CTA 数值结果与 raw-cell frame 连接。
