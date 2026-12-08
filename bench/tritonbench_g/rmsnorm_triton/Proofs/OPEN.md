# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsnormTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 (batch, row) program；区域名取公开 IO 的 "x"/"weights"/"out"，步长、宽度与 eps 取自几何 `g`，块大小 `B` 为一般参数；IO 为现有整 grid IO（经 `ukernelWindows` 与 `ofAlgorithmAt` 转换，窗口不依赖 program id），按 FP32 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下对任意区域、步长、宽度、块大小与 eps 证明两份完整源码对任意状态等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
