# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedLayernormTriton.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整行 grid 上以任意顺序启动所有 program；IO 与 RealCorrect 相同：X 行、权重与偏置，输出 Y 行及每行均值与倒数标准差；admissible 无额外条件（调用参数本身带 D>0 与区域分离）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份完整 grid 程序在原生字观测下等价，不使用实验浮点规则。
- **证明路线：** 证明实际后端的 Ext.eq 适配器不改变 backend，复用 ReadableWhole.whole_grid 在任意完整行排列上的三通道结果与 frame，分别用 PairIO.schedule_eq/schedule_safe 接两侧实际源执行（包括原 Welford 树、hoisted loads 及 BF16 输出）。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs`；无 GPU 加速计时。
