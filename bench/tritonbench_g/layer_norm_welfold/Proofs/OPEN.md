# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LayerNormWelfold.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整行 grid 上以任意顺序启动所有 program；IO 与 RealCorrect 相同；admissible 保留旧定理的区域分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两份完整行 grid 程序等价。
- **证明路线：** 使用当前真实 Ext.eq（不用旧常量 false equality adapter），证明 withEquality 在实际后端上等于 backend 本身；两侧任意独立行排列由 Legacy Readable.whole_grid 与 source_safe 得到完整三输出、全 frame，并用 memory_unique。保留已有树、block 及区域分离范围。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs`；没有 GPU 加速计时。
