# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.L2NormBwd.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整行 grid 上以任意顺序启动所有 program，并传入运行时 eps；IO 与 RealCorrect 相同：X、DY 行与 DX 行；admissible 保留旧定理的单块与输出唯一条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两份完整行 grid 程序等价。
- **证明路线：** of_strict_launches 对完整 strided row grid 两侧独立允许的 serialization；使用原公开 cover 与 OutputUnique 保证输出分离，证明任意列表顺序中的每行读取同一初始 X/DY 及写回 DX，复用 Tile.sourceRun、readback、frame 与 ProgramPair.invocation_safe_iff，eps runtime 绑定保持不变。

- **验证范围：** `#axiomsClean equivalence` 及合法输入见证均通过标准公理审计；未新增规则和公开假设。没有 GPU 加速计时。
