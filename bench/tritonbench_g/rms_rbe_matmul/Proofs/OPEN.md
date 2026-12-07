# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整矩形 grid 上以任意顺序启动所有 program；IO 与 PublicIO.io 相同；admissible 保留旧定理的输入域（fp8 时权重为有符号字节）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生归约与点积模型、空规则集下，对两种 fp8 选择证明两份完整 grid 等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
