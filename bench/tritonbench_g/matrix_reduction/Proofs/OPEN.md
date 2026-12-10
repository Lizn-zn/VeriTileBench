# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.TritonBenchG.MatrixReduction.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 中 `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧各启动唯一的 program（pid 0）；IO 为输入矩阵与行最大值输出（源码选定的 FP16/FP32 存储）；admissible 保留旧定理的 N>0 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与任一存储类型下证明两份单 program 程序等价。
- **证明路线：** 公开 .grid ... 1 的唯一 serialization 经 axis0 0 等式连接 ProgramPair.equivalent；保留 FP16/FP32 storage、所有输入/输出及 N>0。完整单 tile，不另扩展 grid。

- **验证范围：** `#axiomsClean equivalence` 和 `legal_inputs` 采用标准公理子集；没有新增数值规则或公开假设。没有 GPU 加速计时。
