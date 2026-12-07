# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个 program `pid`，覆盖两种存储模式、全部激活/bias/保存输出分支与完整的降序 K 循环；IO 为该 program 的输入、权重、可选 bias 瓦片及输出与可选保存瓦片；admissible 保留旧定理的块大小、规范步长与输出分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数与 dot 后端证明两份单 program 调用等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
