# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program；IO 为 key、weight、value 与可选初始状态，输出 history、修正后的 value 与可选最终状态；admissible 保留旧定理的形状条件（旧定理的 CTA 排列 Perm 假设由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 字指令下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
