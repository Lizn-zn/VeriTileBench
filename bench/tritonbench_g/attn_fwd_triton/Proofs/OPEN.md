# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttnFwdTritonTileChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧启动全部 program（沿用旧 native IO 的 program id 与 numPids）；IO 为旧 native IO 的五个输入与 BF16 输出窗口；admissible 为旧定理的 stage=3、输出布局单射与读写分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在 stage=3、NonOverlapping、Separated 下证明完整 grid 的 native 图执行等价（TF32/FP16 dot、BF16 存储）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
