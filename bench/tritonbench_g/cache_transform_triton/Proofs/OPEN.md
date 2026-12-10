# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.CacheTransform.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在 blocks p.count 个 program 上以任意顺序启动；IO 为行元数据、字节缓存与输出字节；admissible 保留旧定理的 start=0、block=256、grid 上限与元数据/字节域条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数、exactCells 输入模式下证明两份完整 grid 程序等价。
- **证明路线：** 复用旧 tile_success、tile_readback、tile_frame、access_safe_of_input，按任意真实 pid 排列证明完整 byte gather；包含 count=0 的空 grid，保留原起点、block=256、gridLimit 和 byte/metadata 合同。PairIO.schedule_run 与 schedule_safe 转移到实际候选。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs`；没有 GPU 加速计时。
