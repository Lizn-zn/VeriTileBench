# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`program` 为自由参数，两侧只启动该 program；IO 为现有 Algorithm IO 中该 program 的窗口（经 `ofAlgorithmAt` 转换），浮点通道按调用的输入/输出 dtype 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下对任意调用与配置证明两份单 program 源码对任意状态等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
