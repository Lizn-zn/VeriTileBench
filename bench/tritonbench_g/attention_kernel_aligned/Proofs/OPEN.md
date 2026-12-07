# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。fp16 与 bf16 存储各一对（equivalenceProblemFp16 / equivalenceProblemBf16）；两侧在完整 grid 上以任意顺序启动所有 program；admissible 保留旧定理的 Guard 与区域分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理（fp16 与 BF16 两个命名空间）在原生表达式模型上、空规则集下证明两份完整 grid 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
