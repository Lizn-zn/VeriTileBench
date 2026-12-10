# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsNormTriton.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧对每一行启动一个 program，以任意顺序，并传入运行时 eps；IO 为 X 行与权重、以及 Y 行；admissible 保留旧定理的 X≠Y、W≠Y 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 模型与归约族下、空规则集中，对任意完整行置换证明两份完整 grid 等价。
- **证明路线：** 迁移 Legacy 的 ActualRow / ActualGrid：将旧默认精度引擎替换为真实量化后端，直接证明实际的源 kernel/候选行执行、读回、TraceSafe 及 frame，完整 grid 在任意独立排列下均写回同一初始输入的行结果。原有 Layout 覆盖条件及 X/W 与 Y 分离、实际 eps 和全部 dtype 保留。

- **验证范围：** `#axiomsClean equivalence`、`#axiomsClean legal_inputs`；没有 GPU 加速计时。
