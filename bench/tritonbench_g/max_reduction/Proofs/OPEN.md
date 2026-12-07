# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MaxReduction.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：stage 选择第一阶段、第二阶段或按维度归约；两侧只启动 pid (p, k) 的一个 program（与旧定理及 RealCorrect 的单 program 范围一致）；IO 与 PublicIO.stageIO / dimensionIO 相同；admissible 保留旧定理的块宽为正条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件在任意归约 engine 与空规则集下分别证明三对单 program 源码等价（第二阶段为掩码取补变体）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
