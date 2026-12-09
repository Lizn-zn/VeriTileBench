# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LayerNormTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。与旧三条定理一一对应：Stage 选择前向单行、分组反向单组、最终反向单列块之一，每个都是一次 launch 一个 program；IO 窗口逐字复制旧 IO（分组反向比较整个 DX 张量）；admissible 为旧前向 0<N∧N≤B 与旧分组反向 0<G。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件含 forward_equiv、grouped_equiv、final_equiv 三条定理，对任意 Model 语义证明各自程序的完整观测等价，不使用浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
