# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RopeEmbedding.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：(row, group) 为自由参数，两侧只启动该 program；IO 与 RealCorrect 复用的 fast_rope_embedding Interface.memory 相同（原地 Q 行与 cos/sin 窗口）；admissible 与 fast_rope_embedding 相同：launch 条件与连续步长。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下对任意参数与前向/反向证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
