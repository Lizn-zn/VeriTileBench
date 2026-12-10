# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.L2NormTriton1.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 中 `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整行 grid 上以任意顺序启动所有 program，并传入运行时 eps；IO 与 RealCorrect 相同；admissible 无额外条件，与旧定理一致。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两份完整行 grid 程序等价。
- **证明路线：** of_strict_launches 对两侧独立任意 row-grid serialization 证明；从 actual LaunchProgram.arguments 恢复每行的 eps runtime binding；复用 Tile.sourceRun/readback/frame、候选执行相等及两侧 TraceSafe，逐行归纳保持 X 的原始内存。如果 B<N，未写的公开输出列两侧保持初始 cell；没有新增 N≤B。完整 grid，不只同一顺序或单 program。

- **验证范围：** `#axiomsClean equivalence` 和 `legal_inputs` 采用标准公理子集；没有新增数值规则或公开假设。没有 GPU 加速计时。
