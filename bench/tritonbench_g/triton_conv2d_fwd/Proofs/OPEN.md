# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.Conv2d.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整三轴 grid（含冗余的分组特征 program）上以任意顺序启动所有 program；IO 为输入、权重与输出张量（按实际步长）；admissible 保留旧定理的形状合法性条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意数值运算与任意标志下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
