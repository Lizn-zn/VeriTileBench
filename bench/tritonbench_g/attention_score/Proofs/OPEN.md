# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionScoreTileChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 job（沿用 Real IO 的 program id；空派发时不启动）；IO 为现有 Algorithm IO 的四个平铺输入与输出（经 `ofAlgorithmAt` 转换，窗口不依赖 program id），浮点通道按 FP32 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意数值规则集 R，在源码局部域（实际到达的 FP32 qk 与 scale 乘法位点）下证明单个 kernel 对任意状态等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
