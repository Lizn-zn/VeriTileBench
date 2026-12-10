# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整二维 grid 上以任意顺序启动所有 program；IO 为完整输入与输出；admissible 保留旧定理的输入区域分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意源图表达式代数与归约 profile 上、空规则集下证明两份完整 grid 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (VeriTile.Bench.Repairs.BatchedVecmatMult.source p) p]`。
  - `candidate`: `fun _ => [launch (VeriTile.Bench.Repairs.BatchedVecmatMult.blockFirst p) p]`。
- **候选源码说明（公开入口原文）：** The candidate adds the block product first.
- **保留的旧 headline：** `specification block_first_strict`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 需在实际 kernel AST 核对运算次序及每个 literal/cast tag；只有完全相同的舍入输入或已准入的局部等式才可用于全域结果。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

逐层核对了 `LegacyFPEquiv.block_first_strict` → `PairIO.equivalent` / `PairComplete.complete_correct`。后者执行的是 SourceGraph.Expr 构造器后端，最终观察含显式 product/carry contraction；公开后端不接受该图 carrier，也不自动等同 FMA contraction。必须证明实际未替换的 typed load、字面量、归约及加法轮入，再连接独立 grid（交换 block product 与 carry 的地方还需当前规则适用）。尚未完成这种对应，没有整表强反例。
