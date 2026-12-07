# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TokenSoftmaxLlama.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。work 为主机给出的 program 列表（与 RealCorrect 相同），两侧在一次 launch 中以任意顺序启动这些 program（清空寄存器）；IO 与 TokenSoftmaxBloom.SoftmaxIO.io（与 PublicIO.realIO 共用） 相同；admissible 取 RealCorrect IO 已有的 Unique（元数据非负且活动输出格互异），使 program 顺序无关。旧定理是单 program 源码等价，无条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下证明两份完整单 program FP32 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
