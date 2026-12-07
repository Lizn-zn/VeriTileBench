# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ParallelRetentionAttention.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：tile 为自由参数，两侧只启动该 tile 的一个 program（与旧 IO 一致）；IO 为该 program 的输入窗口与输出分片；admissible 保留旧定理的形状契约与 program 域条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意 FP32 标量与 dot 树下证明前向、反向两对单 program 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
