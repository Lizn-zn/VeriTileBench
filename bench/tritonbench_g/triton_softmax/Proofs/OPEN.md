# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TritonSoftmax.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：p 为自由参数，两侧只启动第 p 行的一个 program（设置 num_programs，与旧 IO 一致）；IO 与旧 nativeIO 的通道、窗口与掩码相同；admissible 保留旧定理的形状一致、输出视图单射、0<B、cols≤B 与 p<rows 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在固定四 warp 原生图模型与空规则集下证明两份单行完整 FP32 调用等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
