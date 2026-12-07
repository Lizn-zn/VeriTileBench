# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkRetention.Whole001.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个合法 program（program id `p`、grid 大小 `grid`），覆盖所选的四个阶段之一；IO 与 RealCorrect 相同；admissible 保留旧定理的合法性条件。旧定理里的原生标量端口、字面量与乘法定律属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 指令与软件乘法定律下证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
