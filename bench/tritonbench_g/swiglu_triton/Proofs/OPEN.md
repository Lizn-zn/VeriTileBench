# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SwigluTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：backward 选择前向或反向，row 为自由参数，两侧只启动第 row 行的一个 program（与 RealCorrect 一致）；IO 与 PublicIO.io 相同；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件在空规则集下分别证明前向与反向的单 program 源码与其索引交换版本等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
