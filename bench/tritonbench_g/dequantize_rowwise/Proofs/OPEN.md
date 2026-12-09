# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.DequantizeRowwise.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`pid` 为自由参数，两侧只启动该 program（axis 0）；IO 为现有单 kernel IO 中该 program 的窗口（经 `toU`、`ukernelWindows` 与 `ofAlgorithmAt` 转换），INT8 输入按整数、scale 按 FP32、输出按 FP16 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下证明两份完整源码对任意状态成功并逐单元一致。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
