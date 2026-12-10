# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MeanReduction.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program（旧的 tiles 置换由 launch 语义吸收）；IO 为压缩输入矩阵与每行均值；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意逐 program FP32 原语族与空规则集下，对完整 grid 的任意置换证明两份程序等价。
- **证明路线：** 使用 `serialization_mapped` 恢复两侧独立 pid 排列，分别实例化 Legacy 的 `MeanIO.native_implements` 到实际同一个 arbitrary rounded backend（family 为常量函数）；保留实际 setPids、归约计划、所有 mask、N=0，以及完整 active 输出、frame。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs` 为标准公理子集；无新规则或公开假设。没有 GPU 加速计时。
