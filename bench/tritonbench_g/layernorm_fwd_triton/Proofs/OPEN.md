# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LayernormFwdTriton.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 (sequence, head) grid 上以任意顺序启动所有 program，并传入运行时 eps；IO 与 RealCorrect 相同；admissible 保留旧定理的输出地址单射条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两份完整 grid 程序等价。
- **证明路线：** 利用新的 injective serialization helper（空 Fin 轴也成立），按两侧独立完整 strided row grid 复用 KernelGrid.rows_complete；PairIO.schedule_transport 接到候选实际执行并保持 memory/undef，双方单独 TraceSafe。保留实际 eps、所有输入 stride 及原输出地址单射。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs`；无 GPU 加速计时。
