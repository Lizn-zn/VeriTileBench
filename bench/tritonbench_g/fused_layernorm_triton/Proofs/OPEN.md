# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedLayernormTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整行 grid 上以任意顺序启动所有 program；IO 与 RealCorrect 相同：X 行、权重与偏置，输出 Y 行及每行均值与倒数标准差；admissible 无额外条件（调用参数本身带 D>0 与区域分离）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份完整 grid 程序在原生字观测下等价，不使用实验浮点规则。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
