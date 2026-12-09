# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SwigluFwd.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：(row, tile) 为自由参数，两侧只启动该 program（与 RealCorrect 的单 program 范围一致）；IO 为该 program 的掩码 X、Y tile 与输出 tile；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下对任意区域、步长与尺寸证明两份单 program FP32 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
