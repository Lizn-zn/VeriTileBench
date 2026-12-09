# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 program（沿用旧 native IO 的 program id 与 numPids）；`scale` 为源码常量参数（旧定理使用固定的 ABI 标签）；IO 为旧 native IO 的五个平铺输入与 FP32 输出；admissible 为旧定理的 0 < BT。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在 0 < BT 下对任意符号输入证明完整 grid 的 native 执行等价（scale 为固定 ABI 标签，native 标量下降作为输出观察）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
