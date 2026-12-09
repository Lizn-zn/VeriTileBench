# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MatmulPersistentTritonScalarCast.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 persistent grid（p.problem.grid 个 program）上以任意顺序启动；IO 为 A、B 输入与 C 输出（源码选定的 FP16/FP8 存储）；admissible 保留旧定理的 SMS>0 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意标量算术下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.grid (Core.source p) p.problem.grid]`。
  - `candidate`: `fun _ => [.grid (Pair.candidate p) p.problem.grid]`。
- **候选源码说明（公开入口原文）：** The candidate reorders the scalar casts of the persistent tile loop.
- **保留的旧 headline：** `specification source_pair_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

核对旧 PairIO 的 schedule 固定顺序与源码 C 写回。公开只有 SMS>0，C stride cm/cn 未被限制为 injective；不同 CTA 可能写同一物理位置。缺两侧独立顺序下兼容重叠写入及输入保持的证明，或强 comparator 反例（仅挑两个不同顺序得到不同结果不满足要求）。
