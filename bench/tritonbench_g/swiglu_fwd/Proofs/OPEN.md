# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SwigluFwd.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 的 equivalence 直接证明全部原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：(row, tile) 为自由参数，两侧只启动该 program（与 RealCorrect 的单 program 范围一致）；IO 为该 program 的掩码 X、Y tile 与输出 tile；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下对任意区域、步长与尺寸证明两份单 program FP32 源码等价。
- **证明路线：** of_one_program 保留公开 row/tile、所有 strides 和实际输入布局；复用 KernelProof.run、SourceSafety 并在任意代数下证明整型乘法交换前缀执行相等，包含所有掩码、写回与 frame。

- **验证范围：** 所有公开结论及各合法输入见证均有 `#axiomsClean` 审计；没有新增规则或假设，也没有 GPU 加速计时。
