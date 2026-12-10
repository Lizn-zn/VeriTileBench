# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MulExponentCompensator.Contiguous.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid（⌈n/B⌉ 个 program）上以任意顺序启动；IO 为 n 个 FP32 源值与 n 个输出；admissible 保留旧定理的 B>0 条件（旧定理的顺序参数由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 代数下证明两份完整 grid 程序等价。
- **证明路线：** 复用 `ScheduledSource.complete`、`Commuted.run_schedule` 及两侧 schedule safety；先证明任意当前 rounded backend 的 `flipMul` 等于自身（包括无穷及 NaN），再迁移实际完整 grid 与独立排列，保留可能的原地缩放及旧正块宽前提。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs` 为标准公理子集；无新规则或公开假设。没有 GPU 加速计时。
