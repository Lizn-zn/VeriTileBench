# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkGlaFwd.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。旧文件只有五个裸 kernel 对（inter/intra/split/merge/output，各自任意区域与参数，无 IO）。新题目按公开 producer/consumer IO 写成整条 host 流水线：producer 在 K≤256 时为 inter→intra，否则 inter→split→merge，consumer 为 output；每个 grid 一次 launch（ordinary grid 写不相交），按阶段串行；五条题目各只替换一个阶段的 kernel（对应旧五条定理）。旧 IO 中 host 对 attention 与大 K scratch 的清零写成输入通道加 admissible 全零条件。intra 题在 K>256、split/merge 题在 K≤256 时两侧相同。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件含 inter_equiv、intra_equiv、split_equiv、merge_equiv、output_equiv 五条 kernel 级定理（GuardedFragment，空假设表），证明各候选与原 kernel 等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
