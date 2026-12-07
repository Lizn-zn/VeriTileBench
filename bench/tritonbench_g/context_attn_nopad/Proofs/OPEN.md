# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ContextAttnNopad.KernelOnly.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在所选 grid 上以任意顺序启动所有 program（设置 num_programs）；IO 与 IOData.io 的通道、窗口与掩码相同；admissible 保留旧定理的输出与元数据区域分离条件，以及元数据等于调用的 start/length 的输入域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意 FP 后端运算与空规则集下证明两份完整所选 grid 等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
