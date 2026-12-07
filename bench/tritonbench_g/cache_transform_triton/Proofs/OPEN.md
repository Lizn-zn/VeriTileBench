# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.CacheTransform.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在 blocks p.count 个 program 上以任意顺序启动；IO 为行元数据、字节缓存与输出字节；admissible 保留旧定理的 start=0、block=256、grid 上限与元数据/字节域条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数、exactCells 输入模式下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
