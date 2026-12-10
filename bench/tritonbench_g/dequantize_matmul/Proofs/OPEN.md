# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.DequantizeMatmul.RoundedFP

- **结论：证明完整二维 grid 等价。** `RoundedFP.equivalence` 直接证明现有公开题面。
- **证明路线：** 不把 Legacy 的 native Word 模型当作 rounded-real；复用其下方已对任意 Algebra 成立的 `KernelGrid.run_finalState/final_point`、`PublicIO.schedule_safe/schedule_eq` 及 `KernelWhole.same_run`。通过 `serialization_mapped` 恢复两侧独立的 pid 排列，利用 `KernelGrid.covered` 和完整 frame 证明每个顺序均由同一个初始输入读回决定。整数 N-mask 乘积交换不改任何 FP 运算。
- **范围及公理：** 现有正 block、输入输出分离、signed byte 域和完整 K×N IO 不变。保留空尺寸、实际 int8 输入与 FP32 scale/output；`legal_inputs` 给出非空合法标准输入及整表准入舍入。等价和见证均用 `#axiomsClean`。无新增数值规则，未提供 GPU 加速计时。

- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program；IO 与 RealCorrect 相同：有符号 int8 权重与 FP32 缩放，输出反量化权重；admissible 保留旧定理的块大小、区域分离与有符号字节输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 字乘法下证明两份完整 grid 程序等价。
