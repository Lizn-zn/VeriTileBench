# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SwigluTriton.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：backward 选择前向或反向，row 为自由参数，两侧只启动第 row 行的一个 program（与 RealCorrect 一致）；IO 与 PublicIO.io 相同；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件在空规则集下分别证明前向与反向的单 program 源码与其索引交换版本等价。
- **证明路线：** of_one_program 对两种 backward 值保持原 row 以及完整 source 的精度和顺序；用 PublicIO.implements 得到原版安全成功及 frame、在当前 Structural backend 直接验证候选 signed index commutation 的相同运行和 trace safe。

- **验证范围：** `#axiomsClean equivalence` 及合法输入见证均通过标准公理审计；未新增规则和公开假设。没有 GPU 加速计时。
