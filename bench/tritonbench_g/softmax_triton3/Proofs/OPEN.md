# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：p 为自由参数，两侧只启动第 p 行的一个 program（清空寄存器，与旧 IO 一致）；IO 为该行的掩码输入、可选 mask 行与输出；admissible 保留旧定理的 0<B<2^32 条件。旧定理的 DIV-MUL-RCP 数值关系属于规则，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在 DIV-MUL-RCP 数值规则下证明两份单 program 源码条件等价（非无条件 IEEE 位相等）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
