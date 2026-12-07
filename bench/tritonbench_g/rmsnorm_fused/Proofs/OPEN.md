# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsnormFused.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧对每一行启动一个 program，以任意顺序（清空寄存器并设置 num_programs），并传入运行时 eps；IO 为 X 行与权重、以及 Y 行；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下对任意区域与尺寸证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
