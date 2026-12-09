# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.KldivCompute.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program；IO 与 RealCorrect 相同：x、y 向量与逐元素输出；admissible 无额外条件，与旧定理一致。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份源码在掩码 IO 上等价，不假设任何浮点改写。
- **证明路线：** 将 Legacy 的 `EquivalenceProof.execution_eq` 与 `Program.complete_correct` 接到 `PointwisePrograms.complete_schedule` 的任意排列版本；候选 TraceSafe 直接展开实际源码。保留 clearRegisters/numPids 和可能输入、输出别名；B=0 时真实 grid 为空，两侧保持初始 memory，不增加正块宽条件。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs` 为标准公理子集；无新规则或公开假设。没有 GPU 加速计时。
