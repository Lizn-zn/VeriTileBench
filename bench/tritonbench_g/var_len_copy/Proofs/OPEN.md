# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.VarLenCopy.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`pid` 为自由参数，两侧只启动该 program（axis 0）；IO 为现有单 kernel IO 中该 program 的窗口（经 `ukernelWindows` 与 `ofAlgorithmAt` 转换；元数据在 `pid` 处读取），源与目标按 FP32、元数据按有符号整数存储；admissible 为公开 IO 的元数据域（长度与非空时的起点与段 `a` 一致）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下证明两份完整源码对任意状态成功并逐单元一致。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
