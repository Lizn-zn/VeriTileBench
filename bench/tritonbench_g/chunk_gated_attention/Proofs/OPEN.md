# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 kernel 选择（`Stage`）：inner 与 cumulative 两个旧定理合为一个题目；每侧按宿主的全部 launch plan 依次启动，每个 plan 在 axis 0 上启动全部 lane；IO 为现有 Algorithm IO 的平铺窗口（经 `ofAlgorithmAt` 转换，区域名取源码的字面角色），按 FP32 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理分两条：inner 在任意数值规则集 R 下对任意 plan base 证明单 kernel 对任意状态等价；prefix 在空假设表下对任意 plan base 证明单 kernel 等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
