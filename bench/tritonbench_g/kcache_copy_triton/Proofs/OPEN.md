# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.KcacheCopyTriton.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 中 `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个 program（program id 为 `ids`）；IO 与 RealCorrect 相同；admissible 无额外条件，与旧定理一致（旧定理不需要目标单射）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两份单 program 源码等价。
- **证明路线：** of_one_program 保留原任意 ids，从 exact-cell input binding 推出旧 decoded binding，直接用 CopyIO.equivalent M；不假设 destination injective，不改 FP32 load。仅当前选定 program。

- **验证范围：** `#axiomsClean equivalence` 和 `legal_inputs` 采用标准公理子集；没有新增数值规则或公开假设。没有 GPU 加速计时。
